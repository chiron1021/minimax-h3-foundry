# 01. MiniMax-H3 架构深度拆解与 PC 端算力/显存需求测算

> 本文聚焦 **MiniMax-H3（商业版称 Hailuo 3.0 / 海螺 3.0）** 的代码级核验架构（基于 `diffusers 0.43.0` 与 ModelScope 官方/镜像仓库实测）、参数分布、双模态序列几何、显存瓶颈与 PC 端全硬件档位算力测算。
> 相关延伸文档：[04. PC 端部署核心范式](./04_large_video_model_pc_deployment_lessons.md) · [06. 5×4090 vs H100 双算力计划](./06_dual_compute_plan_4090_vs_h100.md) · [工程可行性与算力审计报告](./research/subagent_b_feasibility.md)

---

## 1. MiniMax-H3 基础档案、代码接口与仓库分发核验

| 属性 | 代码核验与生态实测规格 |
|---|---|
| **官方发布时间** | API / 平台发布：`2026-07-31`；开源权重发布：`2026-08-02 ~ 08-03` |
| **Diffusers 0.43.0 核心类** | `MiniMaxH3Transformer3DModel`、`MiniMaxH3ModularPipeline`（`MiniMaxH3LoopDenoiser`）、`AutoencoderKLMiniMaxH3`、`AutoencoderKLMiniMaxH3Audio`、`MiniMaxH3Scheduler` |
| **ModelScope / 国内镜像布局** | **`MiniMax/MiniMax-H3`**：约 **~430 GB** 冗余全量布局（含完整未剪枝 DiT、文本编码器与双 VAE 分片）<br>**`Comfy-Org/MiniMax-H3`（ModelScope 已同步）**：单文件精简/量化分拆（`pruned_bf16` **40.23 GB**、`pruned_int8_convrot` **20.97 GB**、`pruned_fp8_scaled` **20.96 GB**、`pruned_w6a8` **15.98 GB**、`qwen3vl_32b_nvfp4_awq` **15.69 GB**、`qwen3vl_32b_int8_convrot` **27.14 GB**）<br>**`unsloth/MiniMax-H3-GGUF`**：`Q2_K`–`Q8_0`（如 `fl2va_pruned-Q4_K.gguf` **11.42 GB**）<br>**`Qwen/Qwen3-VL-4B-Instruct` & `8B-Instruct`**：轻量替代编码器底座（ModelScope 直连） |
| **开源协议** | **MiniMax H3 Community License**（非 MIT/Apache 2.0；允许满足特定营收门槛与归因要求下的商业使用，含特定运营/地域合规约束） |
| **本地开源部分** | 核心 Omni-DiT 权重（`FL2VA`、`Ref2VA`）、`Qwen3-VL-32B` 截断编码器接口、Visual VAE、Audio VAE |
| **云端保留部分（未开源）** | 前端语义编排与上下文解析器 **`H3-Context-IR`**、以及 2K 超分再生模块 **`H3-Regenerate-2K`** |
| **原生生成规格** | **分辨率**：原生最高 `768p`（如 `1280×704`、`1344×768`），云端/外接超分可达 2K（`2560×1440`）<br>**帧率与对齐时长**：`24 FPS`，支持 `4–15 秒`；视频帧数受 **`17k+5`** 对齐规则约束（`align_num_frames(n, 17, 5)`，如 `5s=120f` 对齐至 **`124f`** = `5.167 s`）<br>**原生音频**：单次前向同步生成 **32 kHz 原生立体声**（双声道独立编码/解码） |

---

## 2. 全链路模型架构、序列几何与参数账本

MiniMax-H3 摒弃了传统「先文生无声视频 → 再外挂音效/配音模型」的割裂管线，采用**单流全模态 Diffusion Transformer（Omni-DiT）**统一打包文本、参考、视频与音频 Token，并通过 **`MiniMaxH3LoopDenoiser` 单遍引导蒸馏（Guidance-Distilled，无 CFG 负提示、单步仅 1 次 NFE）** 完成去噪：

```text
[多模态输入: Prompt / 首尾帧 / 最多9图+3视频+3音频参考]
        │
        ├─► Text/Vision Conditioner: Qwen3-VL-32B (须保留 num_hidden_layers >= 51，取预归一化 hidden_states[50])
        ├─► Visual VAE Encoder (AutoencoderKLMiniMaxH3: 16× 空间[含 Patch 有效 32×] × 4× 时间, f16t4d24)
        └─► Audio VAE Encoder  (AutoencoderKLMiniMaxH3Audio: 32 kHz 立体声双声道, 40 Hz 潜空间)
                │
                ▼  Token Packing (token_tags ∈ {0:vid, 1:txt, 2:aud}) + MM-RoPE
        ┌──────────────────────────────────────────────────────────────────────┐
        │   MiniMaxH3Transformer3DModel (50 层共享非因果全注意力 DiT Blocks)     │
        │   • Modality-Specific AdaLN 路由（占原版 33.1B DiT ~39.3% / 13.01B）  │
        │   • Dual-Flow Schedule 共享权重：Video shift_v=12.0 vs Audio shift_a=3.0 │
        └──────────────────────────────────────────────────────────────────────┘
                │
        ┌───────┴────────────────┐
        ▼                        ▼
   Visual VAE Dec           Audio VAE Dec
   (36L 非因果 ViT3D,        (0.564 GiB FP32 BigVGAN SnakeBeta,
    4.85 GiB FP16 /          FP16 易发生 65,504 溢出与相位退化，
    256×256 默认 Tiled)      必须强制锁定 FP32)
```

### 2.1 代码核验契约与三大隐蔽陷阱

1. **`Qwen3-VL-32B` 截断层数契约（`num_hidden_layers >= 51`，而非 `50`）**
   - `diffusers 0.43.0` 的 `encoders.py:63-70` 明确校验并读取第 `50` 层输出的预归一化隐状态 `hidden_states[50]`（对应索引 `0..50` 共 **51 层**，即第 0 层 Embedding 之后经历 51 个 Transformer Layer 的第 50 层特征），**并非保留 50 层**；若错误截断为 `50` 层会直接触发越界或语义特征退化。第 51–63 层及 LM Head 可安全丢弃。
2. **`17k+5` 帧对齐与音画长度防漂移契约（消除 `167 ms` 失步）**
   - Visual VAE 与打包逻辑通过 `align_num_frames(n, 17, 5)` 将输入帧数对齐至 `17k + 5`：例如 `5s @ 24fps` 的 `120` 帧会被对齐为 **`124` 帧**（即 `5.167 s`，对应 **`37` 个视频潜帧**）。
   - Audio VAE 潜帧数必须**在视频帧对齐之后**按 `audio_latent_num_frames(124, 24, 40) = 207` 计算（每声道 `207` 帧，立体声双声道独立打包为 `207 × 2 = 414` 个音频 Token）。若按名义时长 `5 × 40 = 200` 硬编码，会引入 **`(124/24 - 5.0) = 167 ms` 的永久音画漂移**。
3. **共享权重内的 `Dual-Flow` 异构调度与模态极度失衡**
   - 50 层 DiT 对所有 `token_tags ∈ {0=video, 1=text, 2=audio}` 使用**完全相同的 Attention/FFN 线性权重**（仅通过 `adaln_proj.linear` 注入模态时间步调制），但 **Video 使用 `shift_v = 12.0`、Audio 使用 `shift_a = 3.0`**！
   - 在 `768p 5s` 序列（`N ≈ 33,100`）中，视频占 `32,560`（**98.4%**），音频仅占 `414`（**1.25%**），文本约 `126–256`（**0.4%–0.8%**）。任何模态盲目的统一量化、缓存或稀疏裁剪，都会被 98.4% 的高噪声视频激活主导，从而摧毁 1.25% 的声学同步线索。

### 2.2 核心模块精确参数与实测体积账本

| 模块 | 参数量 | 实测权重体积（BF16/FP16/量化） | 关键结构特征与兼容性约束 |
|---|---:|---:|---|
| **H3-Omni-DiT（`FL2VA` / `Ref2VA`）** | **33.1B**（剪枝后 **20.1B**） | 原始 BF16：**66.28 GB**<br>Comfy `pruned_bf16`：**40.23 GB**<br>Comfy `pruned_int8_convrot`：**20.97 GB**<br>Comfy `pruned_fp8_scaled`：**20.96 GB**<br>Comfy `pruned_w6a8`：**15.98 GB**<br>Unsloth `pruned-Q4_K.gguf`：**11.42 GB** | 50 层共享 DiT（`hidden_size=5376`、`inner_dim=56×128=7168`、`ffn_dim=14336`，**100% 整除 `32` 与 `128`**）；`adaln_proj.linear`（`2688→96768`）占 **13.01B（39.3%）**；`num_attention_heads=56`（`=2^3×7`，整除 CP 度 `{2,4,7,8}`，**不整除 `5`**） |
| **文本/多模态编码器（`Qwen3-VL-32B`）** | ~32B（完整）<br>**~25.5B**（51 层） | 51L BF16：**~51 GB**<br>Comfy `int8_convrot`：**27.14 GB**<br>Comfy `nvfp4_awq`：**15.69 GB**<br>`Qwen3-VL-8B/4B + MC-ARA`：**3.8–5.2 GB** (Q4) | 必须保留 `>=51` 层以获取 `hidden_states[50]`；`Comfy-Org` `32b_int8_convrot`（27.14 GB）单卡 24GB 4090 会 OOM，需用 `nvfp4_awq`（15.69 GB）或 4B/8B 替换 |
| **Visual VAE（`AutoencoderKLMiniMaxH3`）** | **~2.4B** | **4.85 GiB（FP16）/ 9.70 GiB（FP32）** | **36 层非因果 ViT3D** 重型解码器（非轻量 1–2 GB CNN），默认开启 **`256×256` 空间分块（Spatial Tiling）**；无 `from_single_file`，需走目录分片加载 |
| **Audio VAE（`AutoencoderKLMiniMaxH3Audio`）** | ~0.14B | **0.564 GiB（FP32）** | 基于 BigVGAN **`SnakeBeta`**（`exp(alpha)` / `exp(beta)` 在 FP16 下易溢出 `65,504` 并损失相位精度），**必须强制保持 FP32** |

### 2.3 双格式 AdaLN 与 QKV 内存布局差异（Diffusers vs. Comfy-Org）

在统一加载器与混合精度管线中，必须处理官方 Diffusers 与社区 Comfy-Org 检查点之间的两大结构分裂：

| 维度 | `diffusers 0.43.0` 原生格式（`MiniMax/MiniMax-H3`） | `Comfy-Org/MiniMax-H3` 单文件格式 | 工程兼容对策 |
|---|---|---|---|
| **AdaLN 时间步编码** | 保留连续 **FP32 `time_embedder`** + 50 层 `adaln_proj.linear`（或采用 `AdaLN-MSVD` 低秩投影） | 删除 `time_embedder` 与 `adaln_proj.linear`，替换为离散查找表 **`adaln_t_table`**（`diffusers` `single_file_utils.py:4327` 会显式报错拒绝） | `checkpoint_io.py` 桥接器支持按连续/插值网格重映射 `adaln_t_table`；做连续时间蒸馏（`rCM`/`AdaLN-MSVD`）需基于 Tier B+ `time_embedder` |
| **量化元数据** | 标准 BF16 分片 / `bitsandbytes` / `PEFT` | 内嵌 **`.comfy_quant`** 元数据（`int8_convrot`、`fp8_scaled`、`w6a8`、`nvfp4_awq`），依赖 `cu130` `comfy-kitchen` | 本地 `cu124` 环境无 `comfy-kitchen`，须由 Triton/PyTorch 原生内核解析 `.comfy_quant` |
| **QKV 投影布局** | **交错布局（`interleaved` QKV）** | **堆叠布局（`stacked` QKV）** | 加载单文件权重进入 `MiniMaxH3Transformer3DModel` 时执行零拷贝/轻量重排校验 |

---

## 3. 显存定量测算与精确计算量推导（纠正 `40 NFEs` 历史估算误差）

### 3.1 分阶段峰值显存与 16 GB 极限精算

$$\text{VRAM}_{\text{peak}} = \max\Big(\text{VRAM}_{\text{Stage1: TextEnc}},\; \text{VRAM}_{\text{Stage2: DiT + Activations + Attn}},\; \text{VRAM}_{\text{Stage3: 4.85 GiB ViT3D + 0.564 GiB AudioVAE}}\Big)$$

> **⚠️ 16 GB PC 端 `W4A8` 精算修正（来自工程可行性审计）**：若直接按 `Q4_1 (g=32, 5.0 bpw)` 保留 10% `INT8` 敏感层 + `0.62 GB` AdaLN，实际权重达 `11.31 + 2.00 + 0.62 + 0.15 = 14.08 GB (13.11 GiB)`，叠加 `768p 5s` 激活（`~2.6 GiB`）会突破 `15.6 GiB` 上限导致 OOM；**因此 16 GB 常驻方案必须采用 `g=128` / `Q4_K`（`~4.5 bpw`）+ `<=5%` INT8 保护**，将权重压至 **`11.94 GB (11.12 GiB)`**（加激活与 CUDA 缓冲共 **`~14.3 GiB <= 15.6 GiB`**），或配合异步 `BlockSwap` 流式换页。

### 3.2 单步（1 NFE）与 20 NFEs 单遍引导蒸馏精确 FLOPs 公式

`MiniMaxH3LoopDenoiser` 在推理期**不执行 CFG 双分支（无负提示、无 Guider），默认 20 步仅对应 `20 NFEs`（非早期按 CFG 误算的 `40 NFEs`）**。
基于 `MiniMaxH3Transformer3DModel`（`20.1B` Token 线性计算参数，50 层 `hidden=5376`、`inner_dim=56×128=7168`、`ffn=14336`）：

$$\text{FLOPs}_{\text{1-NFE}}(N) = 2 \times 20.1\text{B} \times N + 50 \times 4 \times 7168 \times N^2 = 40.2 \times 10^9\, N + 1.4336 \times 10^6\, N^2$$

代入经 **`align_num_frames(n, 17, 5)`** 与 **`audio_latent_num_frames`** 对齐后的精确序列长度：

| 评测基准规格 | 对齐后序列长度 $N$ 拆解 | 1 NFE 精确分解（GEMM + Attn） | 1 NFE 总算力 | **20 NFEs（单遍引导蒸馏）总算力** |
|---|---|---|---|---:|
| **`480p 5s`** (`864×480`, `124f`) | `37 × 405 = 14,985` 视频 + `414` 音频 + `~201` 文本 = **`N ≈ 15,600`** | `0.627 P` GEMM + `0.349 P` Attn (`35.7%`) | **`0.976 PFLOPs`** | **`19.52 PFLOPs`** |
| **`768p 5s`** (`1280×704`, `124f`) | `37 × 880 = 32,560` 视频 + `414` 音频 + `~126–256` 文本 = **`N ≈ 33,100`** | `1.331 P` GEMM + `1.571 P` Attn (**`54.1%`**) | **`2.902 PFLOPs`** | **`58.04 PFLOPs`** *(纠正旧版 90.0 P / 40 NFEs 误差)* |
| **`768p 15s`** (`1280×704`, `362f` 对齐) | `~107 × 880 = 94,160` 视频 + `~1,206` 音频 + `~200` 文本 = **`N ≈ 95,566`** | `3.842 P` GEMM + `13.093 P` Attn (**`77.3%`**) | **`16.935 PFLOPs`** | **`338.7 PFLOPs`** |

- **显卡标称算力换算公式**（按视频 DiT 实测 $\text{MFU} \approx 40\%$，PCIe 卸载场景跌至 $10\%\text{–}20\%$）：
  $$\text{所需显卡标称 Dense 算力 (TFLOPS / TOPS)} = \frac{\text{单条视频有效总计算量 (TFLOPs)}}{\text{目标耗时 (s)} \times \text{MFU}}$$

### 3.3 从原始无压缩（L0）到极限压缩（L7）算力需求阶梯表（基于 `20 NFEs / 58.04 PFLOPs` 修正）

> **统一口径**：所有算力均为 NVIDIA **稠密（Dense，非 2:4 Sparse）Tensor Core 标称算力**；除 L7 降分至 `480p` 外，L0–L6 默认均按 **`768p 5s @ 24fps (124f, N ≈ 33,100)`** 计算。

| 压缩档位 | 渐进压缩与加速组合 | 实测权重体积与峰值 VRAM 门槛 | 单条 5s 有效计算量 | 所需显卡标称 Dense 算力<br>（`≤3 min` / `≤1 min` 目标） | 显存带宽 / 系统 RAM 需求 | 对应代表显卡（标称 Dense 算力）与参考耗时 |
|---|---|---|---|---|---|---|
| **L0 原始全量** | `33.1B BF16` DiT (`66.28 GB`) + 51L `Qwen3-VL-32B BF16` (`~51 GB`) + **20 NFEs 单遍** | DiT `66.28 GB` + 文本 `51 GB` + VAE `5.4 GiB`<br>零卸载 **`~130 GB`**（卸载 `≥80 GB`） | **`58.04 PFLOPs`**<br>*(BF16)* | `≤3 min`：**`≥806 TFLOPS`** (BF16)<br>`≤1 min`：**`≥2,418 TFLOPS`** (BF16) | `≥2,000–3,350 GB/s`<br>RAM `≥128 GB` | `H100 SXM`（989 BF16 / 80G，~2.2–2.8 min）<br>`4–5× RTX 4090` 并行（总 660–826 BF16） |
| **L1 无损结构剪枝** | **AdaLN 剪枝**（`Comfy` `pruned_bf16` **`40.23 GB`**）+ 51L `32B` 截断 + 20 NFEs | DiT **`40.23 GB`** + 文本 `15.69 GB` (`nvfp4`) 或 `27.14 GB` (`int8`)<br>阶段卸载 **`≥48 GB`**（或 `1+4` 4090） | **`58.04 PFLOPs`**<br>*(BF16，剪枝省显存不减算力)* | `≤3 min`：**`≥806 TFLOPS`** (BF16)<br>可用底线（~8 min）：`≥302 TFLOPS` | `≥960–2,000 GB/s`<br>RAM `≥96 GB` | `H100 80GB`（~2.2–2.8 min）<br>**`1+4 RTX 4090` Ulysses CP**（10.06 GB/GPU，~1.8–2.4 min）<br>`RTX 6000 Ada (48G)`（~7–9 min） |
| **L2 8-bit 旋转量化** | L1 + `pruned_int8_convrot` (**`20.97 GB`**) / `pruned_fp8_scaled` (**`20.96 GB`**) + `nvfp4_awq` 32B (**`15.69 GB`**) + 20 NFEs | DiT **`20.96–20.97 GB`** + 文本 `15.69 GB`（阶段卸载）<br>单卡门槛 **`24 GB VRAM`** | **`58.04 POPS`**<br>*(GEMM 26.62P INT8/FP8 + Attn 31.42P BF16)* | `≤3 min`：**`≥806 TOPS`** (混合)<br>实用档（4–6 min）：**`≥330 TOPS`** | `≥900–1,008 GB/s`<br>RAM `≥64 GB` | **`RTX 4090 (24G)`**（330.3 FP8 / 165.2 BF16，~4.5–6 min）<br>`RTX 3090 (24G)`（284 INT8 / 142 FP16，~6–9 min）<br>`RTX 5090 (32G)`（419–838 FP8，~2–3 min） |
| **L3 + 注意力核与缓存** | L2 + **SageAttention2/3** + **VEDA / AP-VEDA-Sage（视频稀疏+音频稠密）** + **EasyCache / Dual-Spectrum**（20 NFEs） | 单卡 **`24 GB VRAM`**<br>（`20.97 GB` DiT 驻留，Cache 残差置 Pinned RAM） | **`~20–29 POPS`**<br>*(INT8/FP8 + 稀疏/缓存降 50–65%)* | `≤3 min`：**`≥320–400 TOPS`** (FP8/INT8)<br>`≤1 min`：**`≥960 TOPS`** | `≥1,000 GB/s`<br>RAM `≥64 GB` | **`RTX 4090 (24G)`**（330.3 FP8，768p **~2–3 min**）<br>**`RTX 5090 (32G)`**（838 FP8 / 1,676 FP4，768p **~60–90 s**；480p 低至 **~30 s**） |
| **L4 4-bit + 轻量文本** | L1 + **`W4A8` (`g128` 11.94 GB)** / `pruned_w6a8` (**`15.98 GB`**) / `NVFP4` + **`Qwen3-VL-4B/8B MC-ARA` (`3.8–5.2 GB`)** + SageAttn + VEDA/Cache | DiT **`11.94 GB` (`11.12 GiB`)** + 文本 **`3.8–5.2 GB`**<br>单卡门槛 **`16 GB VRAM`** | **`~22–29 POPS`**<br>*(W4A8 或原生 FP4)* | Ada（W4A8，3–4.5 min）：**`≥195–330 TOPS`**<br>Blackwell（FP4，1.5–2 min）：**`≥450–650 TOPS`** | `≥700–900 GB/s`<br>RAM `≥32–64 GB` | **`RTX 5070 Ti (16G)`**（703 FP4 / 175.8–351.5 FP8，~2.5–4 min）<br>`RTX 4080 / 4080S (16G)`（195 FP8，~3.5–5.5 min） |
| **L5 + 少步蒸馏 Turbo** | L3/L4 + **Turbo LoRA（`8-NFE` / `4-NFE`）** + `AP-VEDA-Sage` *(4 步硬禁 Cache)* | **`16 GB`**（W4A8/NVFP4）或<br>**`24 GB`**（INT8 高画质） | **8-NFE：`23.22 POPS`** *(核稀疏后 ~12–15 P)*<br>**4-NFE：`11.61 POPS`** *(核稀疏后 ~6–7.5 P)* | 8 步 `≤2 min`：**`≥260–320 TOPS`**<br>4 步 `≤1 min`：**`≥250–310 TOPS`** | `≥700–1,008 GB/s`<br>RAM `≥32–64 GB` | **`RTX 4090 (24G)`**（330.3 FP8，768p **8 步 ~70–95 s / 4 步 ~40–55 s**）<br>**`RTX 5070 Ti (16G)`**（~55–85 s）<br>**`RTX 5090 (32G)`**（1,676 FP4，**~18–35 s**） |
| **L6 极限少步 + 无解码/剪层** | **`pi-H3`（2–4 步 + Visual DWD 免 ViT3D 解码）** 或 **`FastH3`（50→42 层 + NVFP4）** + 4B 文本 + SageAttn *(注意：DWD 在 768p 仍需大语料感知/GAN 训练防伪影)* | **`12–16 GB VRAM`**<br>（消除 Stage 3 `4.85 GiB` ViT3D 权重与激活尖峰） | 768p：**`~4.5–7.5 POPS`**<br>480p：**`~1.5–2.5 POPS`**<br>*(较 L0 缩减 **8×–13×**)* | 768p `≤1 min`：**`≥180–310 TOPS`**<br>480p `≤1 min`：**`≥65–105 TOPS`** | `≥500–896 GB/s`<br>RAM `≥32 GB` | **`RTX 5070 Ti (16G)`**（实测 5s 压至 **`46–48 s`**）<br>`RTX 4080 (16G)`（~50–75 s） |
| **L7 超低显存极限兜底** | **`unsloth Q4_K.gguf` (`11.42 GB`) / `Q3_K` / NF4** + **Dynamic VRAM / BlockSwap** + 4B 文本 + 降分 **`480p`** + 3–4 步 | **`8–12 GB VRAM`**<br>*(瓶颈转为 PCIe 4.0 x16 ~25 GB/s 带宽)* | 480p 3–4 步：**`~2.9–3.9 POPS`**<br>*(20 步标准为 19.52 PFLOPs)* | 最低标称：**`≥80–150 TOPS`**<br>*(因 PCIe 换页，MFU 跌至 10%–20%)* | 显存 `≥288–504 GB/s`<br>**RAM 强制 `64–128 GB`** | `RTX 4070 (12G)` / `RTX 4060 Ti (8–16G)` / `RTX 3070 (8G)`（480p 5s：3–4 步 **~2–5 min**；20 步 **6–20 min**） |

---

## 4. PC 端全档位显卡（算力）需求与实测耗时矩阵

| 硬件档位 | 代表设备 | 显存 / 统一内存 | 最低系统内存 (RAM) | 推荐部署配方 | 稳定分辨率与时长 | 5 秒视频参考生成耗时 | 实用性评级 |
|---|---|---:|---:|---|---|---|---|
| **Tier 0：入门消费级** | RTX 3070 / 4060 / 4070 | 8–12 GB | **64–128 GB**（底线 32 GB） | `unsloth Q3_K/Q4_K`（11.42 GB）或 NF4 + ComfyUI Dynamic VRAM 块级卸载 + 4B 文本 + Turbo/TaoMate | `480p–540p`（`864×480`），5s | **6–20 min**（20 步）<br>**2–5 min**（3–4 步加速） | 仅限尝鲜/离线渲染，PCIe 带宽瓶颈严重 |
| **Tier 1：主流中高端** | **RTX 5070 Ti** / RTX 4080 / 4070 Ti Super / 5060 Ti 16G | **16 GB** | **32–64 GB** | `MA-W4A8`（`g128` 11.94 GB）/ `NVFP4` + **`4B/8B MC-ARA`**（3.8–5.2 GB）+ SageAttn + Tiled ViT3D VAE + Turbo/pi-H3 | `480p–768p`，5s | **2.5–4.5 min**（8 步 / 20 步+缓存）<br>**46–48 s**（4B 编码器 + SageAttn + pi-H3） | **个人 PC 入门可用甜点档**，须防 Stage 2/3 OOM |
| **Tier 2：发烧级甜点** | **RTX 4090** / RTX 3090 | **24 GB** | **64 GB+** | `pruned_int8_convrot`（**20.97 GB**）/ `pruned_fp8_scaled`（**20.96 GB**）常驻 + 阶段卸载 `32B nvfp4`（15.69 GB）+ `AP-VEDA-Sage` + `Dual-Spectrum` / Turbo LoRA | **原生 `768p`**（`1280×704`），5–10s | **2.5–5 min**（20 步全画质）<br>**40–95 s**（4–8 步 Turbo + 核加速） | **消费级单卡画质/速度最佳平衡点** |
| **Tier 3：消费级旗舰** | **RTX 5090** | **32 GB** | **64–128 GB** | Blackwell 原生 **NVFP4 / FP8** + **SageAttention3 (FP4)** + Spectrum / EasyCache + FastH3 | **原生 `768p`**，5–15s | **~75 s**（0.4MP 基线）→ **~50 s**（+SageAttn）→ **~40 s**（+Spectrum）→ **~30 s**（+EasyCache） | **单卡消费级绝对王者**，接近交互级体验 |
| **Tier 4：统一内存 Mac** | Mac Studio（M3/M4 Max / Ultra） | **64–192 GB+** 统一内存 | 同左 | ComfyUI `--gpu-only` / MPS 或 MLX 管线 | `480p–720p`，5s | **4.5–7.7 min（270–460+ s）** | **大显存优势明显但算力/带宽受限** |
| **Tier 5：多卡本地工作站** | **本机：5× RTX 4090** | **120 GB**（5×24 GB） | **1.0 TiB**（可用 ~649 GiB） | **模式 A（`1+4` 零卸载教师）**：`GPU 0` 驻留编码器 + 双 VAE，`GPU 1–4` 跑 4 路 Ulysses 序列并行（`pruned_bf16` 每卡 `10.06 GB`，优先开 **FP8 All-to-All**）；<br>**模式 B（单卡模拟）**：`free_mib >= 16384` 门控模拟 16 GB 消费级方案 | **原生 `768p` 无损 `pruned_bf16` / `INT8`**，5–15s | **`1+4` BF16 20 步：~1.8–2.4× 加速（FP8 All-to-All 可达 ~2.5–3.0×）** | **科研与工程双全平台**：既可跑 BF16 教师基线，又可做 16GB/24GB 严格对照实验 |

---

## 5. 针对本机（5× RTX 4090 + 1 TiB RAM）的硬件画像、拓扑约束与适配策略

经实测探查（`2026-12-22`），本机硬件与环境约束如下：
- **GPU 与驱动环境**：`5× NVIDIA GeForce RTX 4090`（每卡 `24,564 MiB` = `23.99 GiB`，Ada Lovelace `sm_89`，支持 FP8/INT8 Tensor Core，**不支持 Blackwell 原生 NVFP4 硬件指令**）；Driver `595.112.07`（CUDA 13.2），宿主机 `/usr/local/cuda/bin/nvcc` 为 **`12.1`**，实验 Conda 环境内（`/home/chikaitian/envs/minimax-h3`）使用 **`torch 2.6.0+cu124` + `triton 3.2.0`**。
- **PCIe / NUMA 互联拓扑实测（`nvidia-smi topo -m`）**：
  - `GPU 0 ↔ GPU 1` = **`PIX`**（NUMA 0 同桥直连）；`GPU 2 ↔ GPU 0/1` = **`NODE`**（NUMA 0 同 Socket）；
  - `GPU 3 ↔ GPU 4` = **`PIX`**（NUMA 1 同桥直连）；
  - **`GPU 0/1/2 ↔ GPU 3/4` = `SYS`**（跨双路 Xeon 6230R SMP QPI/UPI 通道，实测 NCCL All-to-All 有效带宽仅 **`~10–14 GB/s`**，远低于单卡 `25 GB/s` PCIe 4.0 峰值！）。
  - **直接拓扑启示**：
    1. 在 `1+4` Ulysses 序列并行（`GPU 1..4`）中，`768p 5s` 若走 BF16 All-to-All 需跨 `SYS` 交换 **`71.6 GB/rank/NFE`**（提速仅 `~1.8–2.4×`）；开启 **FP8 (`e4m3fn`) All-to-All** 可将通信量腰斩至 `35.8 GB/rank/NFE`（提速升至 **`~2.5–3.0×`**）；
    2. 当部分卡被宿主机其他任务占用时，优先自动降级为 **`1+2` 同 NUMA `PIX` 组合**（例如 `GPU 0` + `(GPU 3, 4)` 跑 `MA-INT8` 双路 CP，通信走 `~22 GB/s` `PIX` 通道）。
- **共享宿主机显存争用与 `free_mib >= 16384` 安全门控**：
  - 宿主机存在外部后台进程隐式占用显存（如实测中 `GPU 0–3` 空闲仅 `~11.0 GiB`、`GPU 4` 仅 `~15.6 GiB`）。因此，**模拟 16 GB PC 红线严禁盲目调用 `torch.cuda.set_per_process_memory_fraction(0.65)`**（总容量 65% 在已占卡上仍会导致真实 CUDA OOM），必须先经 `gpu_pool.py` 双重轮询确认 **`free_mib >= 16384`**（约 `16.0 GiB` 真实可用空闲显存）后再绑定显存上限。
- **CPU / RAM / 存储池**：`2× Intel Xeon Gold 6230R`（104 线程）、`1.0 TiB` RAM、`/home/chikaitian` 剩余 `2.1 TiB`（严格遵守所有权重与缓存置于 `/home/chikaitian/` 下，绝不写入 `/root` 或 `/tmp`）。
