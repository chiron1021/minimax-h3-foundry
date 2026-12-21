# 01. MiniMax-H3 架构深度拆解与 PC 端算力/显存需求测算

> 本文聚焦 **MiniMax-H3（商业版称 Hailuo 3.0 / 海螺 3.0）** 的开源权重架构、参数分布、显存瓶颈与 PC 端全硬件档位（8 GB 消费卡至多卡 RTX 4090 工作站、Apple Silicon 统一内存）的算力测算与实测延迟参考。

---

## 1. MiniMax-H3 基础档案与开源边界

| 属性 | 规格说明 |
|---|---|
| **官方发布时间** | API / 平台发布：`2026-07-31`；开源权重发布：`2026-08-02 ~ 08-03` |
| **官方仓库** | Hugging Face：`MiniMaxAI/MiniMax-H3`、`MiniMaxAI/MiniMax-H3-Image`；国内镜像（ModelScope）：`Comfy-Org/MiniMax-H3`、`DiffSynth-Studio` 等 |
| **开源协议** | **MiniMax H3 Community License**（非 MIT/Apache 2.0；允许满足特定营收门槛与归因要求下的商业使用，含特定运营/地域合规约束） |
| **本地开源部分** | 核心 Omni-DiT 权重（`FL2VA`、`Ref2VA`）、截断版文本/视觉编码器接口（基于 Qwen3-VL-32B）、Visual VAE、Audio VAE |
| **云端保留部分（未开源）** | 前端语义编排与上下文解析器 **`H3-Context-IR`**、以及 2K 超分再生模块 **`H3-Regenerate-2K`** |
| **原生生成规格** | **分辨率**：原生最高 `768p`（如 `1280×704`、`1344×768`），云端/外接超分可达 2K（`2560×1440`）<br>**帧率与时长**：`24 FPS`，支持 `4–15 秒`（整秒指定）<br>**原生音频**：同步单次前向生成 **32 kHz 立体声**（对话、音效、环境底噪，无需后置 Foley/对口型管线） |

---

## 2. 全链路模型架构与参数账本（为什么总计高达 ~69.2B？）

MiniMax-H3 摒弃了传统「先文生无声视频 → 再外挂音效/配音模型」的割裂管线，采用**单流全模态 Diffusion Transformer（Omni-DiT）**统一处理文本、图像、视频与音频条件流：

```text
[多模态输入: Prompt / 首尾帧 / 最多9图+3视频+3音频参考]
        │
        ├─► Text/Vision Conditioner: Qwen3-VL-32B (仅前 50 层 hidden_states[50]，丢弃 51–63 层与 LM Head)
        ├─► Visual VAE Encoder (16× 空间压缩[含 Patch 有效 32×] × 4× 时间压缩)
        └─► Audio VAE Encoder  (32 kHz 立体声双通道独立编码后合并)
                │
                ▼  Token Packing + MM-RoPE (多模态旋转位置编码)
        ┌──────────────────────────────────────────────────────────┐
        │   H3-Omni-Transformer (50 层共享非因果全注意力 DiT Blocks) │
        │   • Modality-Specific AdaLN 路由（占原版 DiT ~40% 参数！） │
        │   • Dual-Flow Matching 同步调度视频潜变量 + 立体声音频潜变量│
        └──────────────────────────────────────────────────────────┘
                │
        ┌───────┴───────┐
        ▼               ▼
   Visual VAE Dec   Audio VAE Dec (需 FP32 防底噪/削波)
   (768p @ 24fps)   (32 kHz Stereo WAV)
```

### 2.1 核心模块参数与原始权重体积拆解

| 模块 | 原始参数量 | BF16 / FP16 原始体积 | 关键结构特征与可压缩性 |
|---|---:|---:|---|
| **H3-Omni-DiT（`FL2VA` 或 `Ref2VA`）** | **33.1B** | **~66.2 GB** | 50 层共享 DiT，全非因果 3D+Audio 自注意力；其中每层 `adaln_proj.linear`（维度高达 `2688 → 96768`）合计占 **~13B 参数（~40%）**，可通过 **AdaLN 低秩剪枝** 几乎无损压降至 **~20B** |
| **文本/多模态编码器（Qwen3-VL-32B）** | **~32B**（完整）<br>**~25B**（截断至第 50 层） | **~64 GB**（完整）<br>**~50 GB**（截断 BF16） | H3 仅消费 `hidden_states[50]`（未归一化），第 51–63 层及 LM Head 对推理完全无效，可直接裁剪；进一步可做 INT8/AWQ 量化（`15–27 GB`）或用社区 **Qwen3-VL-4B/8B + Conditioning Adapter** 替代（最低仅 **`~4.5 GB`**） |
| **Visual VAE（3D Video VAE）** | ~0.5B–1B 级 | ~1–2 GB（FP16） | 空间 `16×` / 时间 `4×` 压缩；权重虽小，但**解码 768p 10–15s 视频时的中间特征图极易引发 VRAM 尖峰**，必须开启时空分块解码（Tiled VAE） |
| **Audio VAE（Stereo Audio VAE）** | <0.5B | ~0.5–1 GB（FP32） | 负责 32 kHz 立体声重建；**对低比特量化极度敏感**，社区实测强制建议保持 `FP32`（`minimax_h3_audio_vae_fp32.safetensors`） |
| **整套可执行管线总计** | **~69.2B**（全量） | **~132 GB+**（未剪枝 BF16） | **单卡消费级 PC 绝不可能同时驻留原版全量权重**；部署的核心在于「结构剪枝 + 阶段分离 + 低比特量化」 |

### 2.2 `FL2VA` 与 `Ref2VA` 双权重结构洞察

MiniMax-H3 官方将主 DiT 按任务拆为两个独立检查点（共享同一套文本编码器与双 VAE）：
- **`FL2VA`（First/Last-Frame-to-Audio-Video）**：面向文生音视频（T2VA）、首帧图生音视频、首尾帧插值与续写，画质与纹理更纯净稳定。
- **`Ref2VA`（Reference-to-Audio-Video）**：支持最多 **9 张参考图 + 3 段参考视频 + 3 段参考音频**的强一致性主体/风格/音色可控生成。
- **关键部署启示**：社区结构分析表明，`FL2VA` 与 `Ref2VA` 的权重差异**几乎全部集中在逐层的 AdaLN 投影权重上**；这意味着在多任务本地部署（或 `vLLM-Omni` 服务）中，可共享主干权重与编码器，甚至使用社区混合（Hybrid）权重兼得 `FL2VA` 的画质与 `Ref2VA` 的多参考控制能力。

---

## 3. 显存需求定量测算：从 132 GB 压缩到消费级显卡

在 PC 端部署视频模型时，决定能否运行（是否 OOM）的不是「模型总参数 × 2 字节」，而是**分阶段峰值显存（Stage-Peak VRAM）**：
$$\text{VRAM}_{\text{peak}} = \max\Big(\text{VRAM}_{\text{Stage1: TextEnc}},\; \text{VRAM}_{\text{Stage2: DiT + Activations + KV/Attn}},\; \text{VRAM}_{\text{Stage3: Visual/Audio VAE Decode}}\Big)$$

### 3.1 各量化/剪枝档位下核心组件显存占用

| 组件与压缩形态 | 近似权重显存 | 质量损失评估 | 适用硬件档位 |
|---|---:|---|---|
| DiT 原始 BF16（33.1B） | ~66.2 GB | 0%（无损基线） | 多卡 / H100 80GB / B200 |
| DiT **AdaLN-pruned BF16**（~20B） | ~40.0 GB | 几乎 0%（数学等价低秩投影） | 48–80 GB 单卡 / 多卡 4090 |
| DiT **AdaLN-pruned INT8-ConvRot / FP8** | **~20.5–21.5 GB** | **<1%**（ConvRot 旋转抑制离群值） | **24 GB（RTX 3090/4090）/ 32 GB（RTX 5090）** |
| DiT **AdaLN-pruned W4A8 / INT4-ConvRot / NVFP4 / NF4** | **~11.5–13.0 GB** | 轻微–中等（NVFP4 在 Blackwell 最优） | **16 GB（RTX 5070 Ti/4080）/ 12 GB（配合卸载）** |
| DiT **GGUF Q3_K / Q4_K（Unsloth）** | **~9–13 GB** | 中等（适合配合 Dynamic VRAM 动态切块） | **8–16 GB 消费卡** |
| 文本编码器 Qwen3-VL-32B 截断 INT8/AWQ | ~15.7–27.0 GB | 极小 | 24–32 GB 阶段卸载 / 64 GB+ 系统内存 |
| 文本编码器 **Qwen3-VL-4B/8B + Adapter（ClipProj/ARA）** | **~4.5–8.5 GB** | 极小（保留多语言与复杂指令理解） | **8–16 GB PC 端强烈推荐** |
| Visual VAE (FP16) + Audio VAE (FP32) | ~2.0–3.0 GB（权重）<br>+ 2–6 GB（Tiled 解码激活） | 无损 | 全档位（必须启用 Tiled Decode） |

### 3.2 分辨率与时长对 Stage 2 激活/注意力显存与算力的二次方冲击

由于 MiniMax-H3 采用**全非因果 3D+Audio 自注意力**，Token 长度 $N = N_{\text{text}} + N_{\text{ref}} + N_{\text{video}} + N_{\text{audio}}$，注意力计算量呈 $O(N^2)$ 增长：
- **以 Visual VAE 有效压缩比 $32\times$ 空间、$4\times$ 时间估算**：
  - `864×480 @ 5s (120f)`：$T' \approx 30,\; H' \approx 15,\; W' \approx 27 \Rightarrow N_{\text{video}} \approx 12,150$ tokens；
  - `1280×704 (768p 级) @ 5s (120f)`：$T' \approx 30,\; H' \approx 22,\; W' \approx 40 \Rightarrow N_{\text{video}} \approx 26,400$ tokens（计算量约为 480p 的 **~4.7×**）；
  - `1280×704 @ 15s (360f)`：$N_{\text{video}} \approx 79,200$ tokens（注意力 FLOPs 较 5s 暴涨 **~9×**）；
  - 若开启 `Ref2VA` 输入多张参考图或参考视频，$N_{\text{ref}}$ 会进一步推高显存与单步延迟。
- **关键推论**：使用 FlashAttention-2/3 或 **SageAttention / VEDA** 可将注意力显存复杂度压至 $O(N)$（仅需额外 **2–5 GB 激活缓冲**），但计算时间仍受 $O(N^2)$ 支配，因此**步数蒸馏（20 步 → 4–8 步）与稀疏注意力（VEDA/SLA）**是 PC 端控时的绝对命脉。

---

## 3.3 精确计算量推导与「从原始到极限压缩」全档位算力需求总表（L0 → L7）

基于官方 `MiniMaxH3Transformer3DModel` 架构配置（`hidden_size=5376`、`num_layers=50`、`num_attention_heads=56`、`attention_head_dim=128` 即 $H\cdot d_h=7168$、`ffn_dim=14336`、`num_refiner_layers=2`、`text_dim=5120`）：
- **Token 线性计算参数**：每层 QKV+O（`154.1M`）+ SwiGLU FFN（`231.2M`）= `385.4M`，50 层 + 2 层 Refiner 合计 **`~20.1B`**；
- **AdaLN 投影参数**：每层 `Linear(2688 → 96768)` 约 `260.1M`，50 层合计 **`~13.0B`**（总计 `33.1B`）；但每步仅对时间步标量向量算一次（`~0.026 TFLOPs`），是典型的**「纯占显存、几乎不耗算力」**结构；
- **单步前向（1 NFE）精确 FLOPs**（`FLOPs = 2 × 20.1B × N + 50 × 4 × 7168 × N²`）：
  - **基准 A：`768p`（`1280×704`, 5s @ 24fps, $N \approx 28,000$）**：GEMM `1.126 PFLOPs` + Attention `1.124 PFLOPs` = **`2.25 PFLOPs / NFE`**（GEMM 与注意力恰好 50/50）；标准 20 步 CFG（`40 NFEs`）= **`90.0 PFLOPs`**；
  - **基准 B：`480p`（`864×480`, 5s @ 24fps, $N \approx 13,500$）**：GEMM `0.543 PFLOPs` + Attention `0.261 PFLOPs` = **`0.80 PFLOPs / NFE`**；标准 20 步 CFG（`40 NFEs`）= **`32.2 PFLOPs`**。
- **显卡标称算力换算公式**（按视频 DiT 实测平均算力利用率 $\text{MFU} \approx 40\%$，PCIe 卸载场景跌至 $10\%\text{–}20\%$）：
  $$\text{所需显卡标称 Dense 算力 (TFLOPS / TOPS)} = \frac{\text{单条视频有效总计算量 (TFLOPs)}}{\text{目标耗时 (s)} \times \text{MFU}}$$

### 从原始无压缩（L0）到极限消费级压缩（L7）算力需求阶梯表

> **统一口径**：所有算力均为 NVIDIA **稠密（Dense，非 2:4 Sparse）Tensor Core 标称算力**；除 L7 降分至 `480p` 外，L0–L6 默认均按 **`768p 5s @ 24fps`** 计算。

| 压缩档位 | 渐进压缩与加速组合 | 权重体积与峰值 VRAM 门槛 | 单条 5s 视频有效计算量 | 所需显卡标称 Dense 算力<br>（`≤3 min` / `≤1 min` 目标） | 显存带宽 / 系统 RAM 需求 | 对应代表显卡（标称 Dense 算力）与参考耗时 |
|---|---|---|---:|---|---|---|
| **L0 原始全量** | `33.1B BF16` DiT + 完整 `Qwen3-VL-32B BF16` + 20 步 CFG (`40 NFEs`) | DiT `66.2 GB` + 文本 `64 GB`<br>零卸载 **`~140 GB`**（卸载 `≥80 GB`） | **`90.0 PFLOPs`**<br>*(BF16)* | `≤3 min`：**`≥1,250 TFLOPS`** (BF16)<br>`≤1 min`：**`≥3,750 TFLOPS`** (BF16) | `≥2,000–3,350 GB/s`<br>RAM `≥128 GB` | `2× H100 SXM`（单卡 989 BF16 / 80G，~2–3 min）<br>`4–5× RTX 4090` 并行（总 660–826 BF16，~4–6 min） |
| **L1 无损结构剪枝** | **AdaLN 低秩剪枝**（`33.1B→20.1B BF16`）+ **Qwen3-VL 50 层截断**（`25B BF16`）+ 20 步 CFG | DiT `40.2 GB` + 文本 `50 GB`<br>阶段卸载 **`≥48 GB VRAM`** | **`90.0 PFLOPs`**<br>*(BF16，剪枝省显存不减算力)* | `≤3 min`：**`≥1,250 TFLOPS`** (BF16)<br>可用底线（~12 min）：`≥310 TFLOPS` | `≥960–2,000 GB/s`<br>RAM `≥96 GB` | `H100 80GB`（989 BF16，~3.5–4 min）<br>`A100 80GB`（312 BF16，~11–13 min）<br>`RTX 6000 Ada (48G)`（~10–12 min） |
| **L2 8-bit 旋转量化** | L1 + **`INT8-ConvRot` / `FP8`** DiT + 截断文本 `INT8/AWQ`（阶段卸载）+ 20 步 CFG | DiT **`20.5–21.5 GB`** + 文本 `15.7–27 GB`<br>单卡门槛 **`24 GB VRAM`** | **`90.0 POPS`**<br>*(GEMM INT8/FP8 45P + Attn BF16 45P)* | `≤3 min`：**`≥1,000 TOPS`** (INT8/FP8)<br>实用档（6–8 min）：**`≥330 TOPS`** | `≥900–1,008 GB/s`<br>RAM `≥64 GB` | **`RTX 4090 (24G)`**（330.3 FP8 / 165.2 BF16，~6–8 min）<br>`RTX 3090 (24G)`（284 INT8 / 142 FP16，~9–12 min）<br>`RTX 5090 (32G)`（419–838 FP8，~3–4 min） |
| **L3 + 注意力核与缓存** | L2 + **SageAttention2/3**（低比特注意力）+ **VEDA 稀疏（-25%）** + **EasyCache / MagCache** | 单卡 **`24 GB VRAM`**<br>（DiT ~21 GB 全程驻留） | **`~32–45 POPS`**<br>*(INT8/FP8/FP4，较 L0 降 50–65%)* | `≤3 min`：**`≥450–600 TOPS`** (FP8/INT8)<br>`≤1 min`：**`≥1,350 TOPS`** (FP8/FP4) | `≥1,000 GB/s`<br>RAM `≥64 GB` | **`RTX 4090 (24G)`**（330.3 FP8，768p **~3–4.5 min**）<br>**`RTX 5090 (32G)`**（838 FP8 / 1,676 FP4，768p **~1.5–2 min**；480p 低至 **~30–40 s**） |
| **L4 4-bit + 轻量文本** | L1 + **`W4A8 / INT4-ConvRot / NVFP4`** DiT + **Qwen3-VL-4B Adapter** + SageAttn + VEDA/Cache | DiT **`11.6–13 GB`** + 文本 **`4.5 GB`**<br>单卡门槛 **`16 GB VRAM`** | **`~38–45 POPS`**<br>*(W4A8 或原生 FP4)* | Ada（W4A8，4–6 min）：**`≥195–330 TOPS`** (FP8)<br>Blackwell（FP4，2–3 min）：**`≥500–700 TOPS`** (FP4) | `≥700–900 GB/s`<br>RAM `≥32–64 GB` | **`RTX 5070 Ti (16G)`**（703 FP4 / 175.8–351.5 FP8，~3–5 min）<br>`RTX 4080 / 4080S (16G)`（195 FP8，~5–7 min） |
| **L5 + 少步蒸馏 Turbo** | L3/L4 + **Turbo LoRA（4 步 / 8 步，无 CFG）** + SageAttn2/3 + VEDA *(4 步不叠 Cache)* | **`16 GB`**（W4A8/NVFP4）或<br>**`24 GB`**（INT8 高画质） | **8 步：`~15.5 POPS`**<br>**4 步：`~7.8 POPS`**<br>*(较 L0 直降 **6×–11.5×**)* | 8 步 `≤2 min`：**`≥320 TOPS`**<br>**4 步 `≤1 min`：`≥325 TOPS`**<br>4 步 `≤2 min`：**`≥160 TOPS`** | `≥700–1,008 GB/s`<br>RAM `≥32–64 GB` | **`RTX 4090 (24G)`**（330.3 FP8，768p **4 步 ~45–60 s / 8 步 ~85–110 s**）<br>**`RTX 5070 Ti (16G)`**（703 FP4，~60–90 s）<br>**`RTX 5090 (32G)`**（1,676 FP4，**~20–40 s**） |
| **L6 极限少步 + 无解码/剪层** | **`pi-H3`（2–4 步 + DWD 免 VAE 解码）** 或 **`FastH3`（50→42 层 + NVFP4）** + 4B 文本 + SageAttn | **`12–16 GB VRAM`**<br>（DiT ~10–12 GB，消除 Stage 3 解码尖峰） | 768p：**`~3.8–6.5 POPS`**<br>480p：**`~1.4–2.8 POPS`**<br>*(较 L0 缩减 **15×–25×+**)* | 768p `≤1 min`：**`≥160–270 TOPS`** (FP8/FP4)<br>480p `≤1 min`：**`≥60–115 TOPS`** (FP8/FP4) | `≥500–896 GB/s`<br>RAM `≥32 GB` | **`RTX 5070 Ti (16G)`**（实测 5s 压至 **`46–48 s`**）<br>`RTX 4070 Ti Super / 4080 (16G)`（~50–80 s）<br>`RTX 5060 Ti (16G)`（~70–100 s） |
| **L7 超低显存极限兜底** | **`GGUF Q3_K/Q4_K` / NF4** + **Dynamic VRAM 块级 CPU 卸载** + 4B 文本 + 降分 **`480p`** + 3–4 步 | **`8–12 GB VRAM`**<br>*(瓶颈转为 PCIe 4.0 x16 ~25 GB/s 带宽)* | 480p 3–4 步：**`~2.4–3.2 POPS`**<br>*(20 步标准为 32.2 POPS)* | 最低标称：**`≥80–150 TOPS`** (FP8/INT8)<br>*(因 PCIe 换页，MFU 跌至 10%–20%)* | 显存 `≥288–504 GB/s`<br>**RAM 强制 `64–128 GB`** | `RTX 4070 (12G, 116 FP8)` / `RTX 4060 Ti (8–16G, 88 FP8)` / `RTX 3070 (8G)`（480p 5s：3–4 步 **~2–5 min**；20 步 **6–25 min**） |

> **关键算力规律洞察**：
> 1. **L0 → L1（AdaLN 剪枝）**：显存直降 `~40%`（66 GB → 40 GB），但计算量不变（`90 PFLOPs`）；
> 2. **L1 → L2 → L4（精度量化 BF16 → INT8/FP8 → NVFP4）**：单条计算量数字不变，但显卡**对应精度 Tensor Core 算力翻倍乃至 4–8 倍**（例如 RTX 5090 从 BF16 `209.5` → FP8 `419–838` → FP4 `1,676 TFLOPS`；RTX 4090 从 BF16 `165.2` → FP8 `330.3 TFLOPS`）；
> 3. **L3 / L5 / L6（核稀疏 + 缓存 + 少步蒸馏）**：才是真正把 **`90 PFLOPs` 总计算量硬砍一个数量级（降至 `~4–15 POPS`）** 的核心杠杆；
> 4. **L7（8–12 GB 消费卡）**：算力本身其实够跑 480p 少步，真正卡脖子的是**显存装不下导致的 PCIe 反复换页**（MFU 暴跌）。

---

## 4. PC 端全档位显卡（算力）需求与实测耗时矩阵

综合社区实测报告（ComfyUI、DiffSynth-Studio、FastH3、pi-H3、Mac Studio 统一内存等），整理出 PC 端 6 个硬件档位的真实部署表现：

| 硬件档位 | 代表设备 | 显存 / 统一内存 | 最低系统内存 (RAM) | 推荐部署配方 | 稳定分辨率与时长 | 5 秒视频参考生成耗时 | 实用性评级 |
|---|---|---:|---:|---|---|---|---|
| **Tier 0：入门消费级** | RTX 3070 / 4060 / 4070 | 8–12 GB | **64–128 GB**（底线 32 GB） | GGUF Q3/Q4 或 NF4 + ComfyUI Dynamic VRAM 重度 CPU 卸载 + 4B 文本编码器 + Turbo/TaoMate | `480p–540p`（如 `864×480`），5s | **6–25 min**（标准步数）<br>**2–5 min**（3–4 步加速） | 仅限尝鲜/离线渲染，PCIe 带宽瓶颈严重 |
| **Tier 1：主流中高端** | **RTX 5070 Ti** / RTX 4080 / 4070 Ti Super / 5060 Ti 16G | **16 GB** | **32–64 GB** | AdaLN-pruned **W4A8 / INT4-ConvRot / NVFP4**（~12 GB）+ **Qwen3-VL-4B Adapter**（~4.5 GB）+ SageAttention + Turbo/pi-H3 | `480p–720p`，5s | **3–5 min**（常规 4–8 步）<br>**46–48 s**（极致优化：4B 编码器 + SageAttn + pi-H3） | **个人 PC 入门可用甜点档**，需精细防 OOM |
| **Tier 2：发烧级甜点** | **RTX 4090** / RTX 3090 | **24 GB** | **64 GB+** | AdaLN-pruned **INT8-ConvRot / FP8**（~21 GB 常驻）+ 阶段卸载文本编码器 + SageAttention + VEDA/EasyCache + Turbo LoRA | **原生 `768p`**（`1280×704` / `1344×768`），5–10s | **3–7 min**（20 步全画质）<br>**40–90 s**（4–8 步 Turbo + 核加速） | **消费级单卡画质/速度最佳平衡点** |
| **Tier 3：消费级旗舰** | **RTX 5090** | **32 GB** | **64–128 GB** | Blackwell 原生 **NVFP4 / FP8** + **SageAttention3 (FP4)** + Spectrum / EasyCache + FastH3 | **原生 `768p`**，5–15s | **~75 s**（0.4MP 基线）→ **~50 s**（+SageAttn）→ **~40 s**（+Spectrum）→ **~30 s**（+EasyCache） | **单卡消费级绝对王者**，接近交互级体验 |
| **Tier 4：统一内存 Mac** | Mac Studio（M3/M4 Max / Ultra） | **64–192 GB+** 统一内存 | 同左 | ComfyUI `--gpu-only` / MPS 或 MLX 管线（免卸载直装大模型） | `480p–720p`，5s | **4.5–7.7 min（270–460+ s）** | **大显存优势明显但算力/带宽受限**，适合低功耗长任务 |
| **Tier 5：多卡本地工作站** | **本机：5× RTX 4090** / 双卡 5090 | **120 GB**（5×24 GB） | **1.0 TiB**（可用 ~649 GiB） | **模式 A（多卡零卸载基线）**：GPU 0 驻留 Qwen3-VL-32B + 双 VAE，GPU 1–4 跑 4 路序列并行（USP/xDiT）或 vLLM-Omni 推理服务；<br>**模式 B（单卡模拟验证）**：单张 4090 实测 24 GB & 限显存 16 GB 消费级方案 | **原生 `768p` 全精度 BF16 / INT8**，5–15s 全覆盖 | 4 卡并行预期 **~25–60 s**（20 步高画质） / **~10–20 s**（Turbo 蒸馏） | **科研与工程双全平台**：既可做无损教师基线，又可做多卡并发基准测试 |

---

## 5. 针对本机（5× RTX 4090 + 1 TiB RAM）的硬件画像与适配策略

经实测探查，当前实验服务器配置如下：
- **GPU**：`5× NVIDIA GeForce RTX 4090`（每卡 `24,564 MiB`，Ada Lovelace 架构，支持 FP8 / INT8 Tensor Core 与 FlashAttention-2 / SageAttention2，**暂不支持 Blackwell 原生 NVFP4 硬件指令**，但支持软件反量化 NF4 / W4A8 / INT4-ConvRot）；Driver `595.112.07` / `CUDA 13.2`。
- **CPU & 内存**：`2× Intel Xeon Gold 6230R`（104 线程），`1.0 TiB` 系统内存（当前可用 `~649 GiB`，对 CPU Offload 与多进程评测完全无压力）。
- **磁盘空间**：`/home/chikaitian` 挂载池剩余 `2.1 TiB`（足以容纳完整 BF16 教师模型、剪枝 INT8/W4A8/GGUF 权重及大规模 Benchmark 评测视频）。

### 架构与精度选型直接建议（面向 RTX 4090 vs RTX 5070 Ti）
1. **RTX 4090（24 GB，Ada 架构）优先路线**：
   - 首选 **`AdaLN-pruned INT8-ConvRot`** 或 **`FP8-scaled`**（~21 GB），充分发挥 Ada 架构 INT8/FP8 Tensor Core 算力；
   - 注意力内核优先 **`SageAttention2`（INT8 QK + FP8 PV）** + **`VEDA`**；
   - 文本编码器对比 **`Qwen3-VL-32B 截断 INT8/AWQ（阶段卸载）`** vs **`Qwen3-VL-4B/8B + Adapter（低显存驻留）`**。
2. **模拟 16 GB 个人 PC（如 RTX 5070 Ti 16 GB，Blackwell 架构）路线**：
   - 4090 上可用 `torch.cuda.set_per_process_memory_fraction(0.66)` 严格模拟 16 GB 显存红线，验证 **`W4A8 / INT4-ConvRot / GGUF Q4_K + 4B 文本编码器 + Tiled VAE`** 的全链路显存安全性与画质保留率；
   - 若未来迁移至 Blackwell 消费卡（如 RTX 5070 Ti / 5090），可进一步无缝切换至 **`NVFP4` + `SageAttention3 (FP4)`** 释放硬件原生红利。
