# 04. 超大参数视频模型（14B–33B+）PC 端部署核心范式总结与工程路线图

> 本文从 Wan 2.2（27B MoE）、Step-Video-T2V（30B）、LTX-2.x（22B）、HunyuanVideo（13B）与 MiniMax-H3（33.1B DiT + 32B VLM）的 PC 端部署及 **`minimax-h3-foundry` 实机审计**中，提炼出 **6 条系统-算法协同规律**，梳理实测陷阱与硬性门控约束，并给出分阶段实操推进计划。
> 关联技术文档：[05. videomodel/HexaReel 资产迁移分析](./05_videomodel_hexareel_transfer_analysis.md) · [06. 5×4090 vs H100 双算力计划](./06_dual_compute_plan_4090_vs_h100.md) · [创新提案汇总](./research/subagent_a_proposals.md) · [可行性与工程审计](./research/subagent_b_feasibility.md)

---

## 1. 超大视频模型 PC 端落地的六大核心规律（含实机审计修正）

### 规律一：先做「结构零损剪枝」，再做「比特压缩」
在 14B–33B+ 视频模型上，盲目把原版权重压到 INT3/INT4 往往导致物理崩塌与音画失步；部署第一步永远是**消除架构级结构冗余**：
- **MiniMax-H3 的三大结构红利与契约**：
  1. `adaln_proj.linear` 占 33.1B DiT 的 **39.3%（13.01B）**，剪枝/表化后直接瘦身至 **20.1B**（`pruned_bf16 = 40.23 GB`），不损精度且兼容 LoRA；
  2. `Qwen3-VL-32B` 须保留 **`num_hidden_layers >= 51`**（`encoders.py:63-70`，读取预归一化 `hidden_states[50]`，**切勿误裁为 50 层**），进而通过 **4B/8B + `MC-ARA` 适配矩阵** 将编码器显存从 `~51 GB BF16 / 27.14 GB INT8` 压至 **`3.8–5.2 GB`**（压缩 **10×**）；
  3. **`FL2VA` 与 `Ref2VA` 共享主干潜力**：在校验非 AdaLN 主干权重差异率 `< 1%` 后，可通过 `AdaLN-MSVD`（`0.31–0.62 GB`）实现双任务热切换，无需存两份 20.1B 权重。
- **16 GB 显卡的 `W4A8` 精确装机底线**：实测账本表明 `Q4_1 (g=32, 5.0 bpw)` + 10% INT8 保护层总重达 **`14.08 GB (13.11 GiB)`**，在 `768p 5s` 下叠加 `~2.6 GiB` 激活极易冲破 `15.6 GiB` 模拟上限；**必须改用 `g=128` / `Q4_K`（`~4.5 bpw`）+ `<= 5%` INT8 保护（`11.94 GB` = `11.12 GiB`）** 或开启异步 `BlockSwap`。

### 规律二：「分阶段生命周期管理 + 异步块级卸载 + 真实可用显存门控」
69.2B 总参数并不等于需要 140 GB 显存，生成具备严格串行三阶段数据流：
1. **Stage 1（条件编码）**：`Qwen3-VL` 编码完成后立即彻底卸载并 `del + gc.collect() + empty_cache()`（校验残余显存 `< 512 MiB`）；
2. **Stage 2（DiT 迭代去噪，20 NFEs 单遍无 CFG）**：24 GB 卡常驻 `pruned_int8_convrot`（**`20.97 GB`**）；16 GB 卡采用 `MA-W4A8` (`11.94 GB`) 或 `BlockSwap`（pinned 宿主 RAM 以 `~22 GB/s` 预取下一块，`5 GB` 换页仅耗时 `~227 ms/step`）；
3. **Stage 3（36 层 ViT3D Visual VAE + FP32 Audio VAE）**：注意 `AutoencoderKLMiniMaxH3` 是 **`4.85 GiB`（FP16）/ `9.70 GiB`（FP32）的 36 层非因果 ViT3D**（而非轻量 CNN），必须开启 **`256×256` 空间分块 + 时间分块解码**，否则 768p 极易在 Stage 3 爆显存。
- **⚠️ 共享宿主机显存争用防爆铁律（`free_mib >= 16384`）**：本机 `5× RTX 4090` 存在宿主机外部进程隐式占用显存（如 `GPU 0–3` 仅余 `~11.0 GiB` 空闲）。**严禁直接调用 `torch.cuda.set_per_process_memory_fraction(0.65)`**——按物理总显存 65%（`15.6 GiB`）限制时若已有外部任务占用 `13 GiB`，必然导致真实 CUDA OOM！必须由 `gpu_pool.py` 双重轮询确认 **`free_mib >= 16384`** 后才可启动 `pc_16gb_sim`。

### 规律三：遵循「正交维度乘法加速律」并严防「`K_vid, V_vid` 46.68 GB 缓存陷阱」

$$\text{Total Speedup} \approx \underbrace{S_{\text{Prune+Quant}}}_{\text{内存带宽与 Tensor Core}} \times \underbrace{S_{\text{Attn Kernel}}}_{\text{AP-VEDA-Sage}} \times \underbrace{S_{\text{Step Distill}}}_{\text{20 NFEs} \to \text{4–8 NFEs}} \times \underbrace{S_{\text{Cache / Parallel}}}_{\text{Dual-Spectrum / Ulysses CP}}$$

- **⚠️ 严防三大系统/算法陷阱**：
  1. **特征缓存与 `<= 6` 步蒸馏绝对互斥**：在 `4–6` 步轨迹上叠加 `Dual-Spectrum / EasyCache` 会导致轨迹崩塌，必须由代码硬性拦截（`ValueError` when `num_inference_steps <= 6`）；
  2. **`Dual-Spectrum` 音频微步（Audio Micro-Pass）的 `46.68 GB` 缓存陷阱**：绝对**不可跨 50 层缓存所有视频 `K_vid, V_vid`**（`768p 5s` 达 `46.68 GB` BF16 / `23.34 GB` FP8，单卡必 OOM！）。正确做法是在音频单独刷新步中**逐层即时重算 `to_k/to_v(h_vid)` 并立即释放**（瞬态峰值仅 `0.93 GB`，单块代价仅 `~8%`，仍比全块快 `~12×`）；
  3. **20 NFEs 单遍引导蒸馏不变量**：`MiniMaxH3LoopDenoiser` 无 CFG 双分支，所有吞吐测算、缓存步数与轨迹缓存必须以 **`20 NFEs`** 为准，而非误算的 `40 NFEs`。

### 规律四：原生音视频联合模型（T2AV / Ref2VA）的四大保护铁律
对比纯视觉模型，MiniMax-H3 原生多模态特性叠加其物理世界基准仅 **27.40% 音频消歧推理（ADR）** 的短板（`arXiv:2609.18323`），必须遵守：
1. **`Audio VAE` 强制锁定 FP32**：`0.564 GiB` 的 BigVGAN `SnakeBeta` 在 FP16 下会发生 `65,504` 溢出与相位丢失，必须保持 FP32；
2. **`17k+5` 帧对齐后置计算音频长度**：先调用 `align_num_frames(n, 17, 5)`（如 `120f → 124f`），再调用 `audio_latent_num_frames(124, 24, 40) = 207`（双声道共 `414` Token），彻底根除按名义秒数计算导致的 **`167 ms` AV 失步**；
3. **模态保护稀疏与旋转量化**：视频占 `98.4%`、音频仅占 `1.25%` 且两者共享权重却运行不同流速（`shift_v=12.0` vs `shift_a=3.0`）。在 `AP-VEDA-Sage` 中 `[Text, Audio]` 必须 **100% 稠密且高精度（BF16/FP8）**；在量化校准中应按模态分层加权（`0.45 Video / 0.35 Audio / 0.20 Text`）；
4. **`Comfy-Org` vs `diffusers 0.43.0` 统一桥接（Loader Reality）**：
   - `Comfy-Org` 单文件将 `time_embedder` 替换为 `adaln_t_table`（`diffusers` `single_file_utils.py:4327` 会拒绝加载）、使用 `stacked` QKV（Diffusers 为 `interleaved`）、且依赖 `cu130` `comfy-kitchen` 解析 `.comfy_quant`（`int8_convrot` / `fp8_scaled` / `w6a8` / `nvfp4_awq`）；
   - 同时 `AutoencoderKLMiniMaxH3` 与 `Audio` 缺乏 `from_single_file` 接口。因此必须在本地 `torch 2.6.0+cu124` + `triton 3.2.0` 环境下通过统一 `checkpoint_io.py` 桥接两套格式，并提供 Triton 原生反量化/低比特内核回退。

### 规律五：从「2B 手机端 NPU 部署」到「33B+ PC 端 GPU 部署」的范式迁移对照

| 对比维度 | 2B 手机端 NPU（`SANA-Video 2B`） | 33B+ PC 端 GPU（`MiniMax-H3`） | 迁移策略 |
|---|---|---|---|
| **核心瓶颈** | 极小 SRAM + 固定静态图 + `N%32` HMX 对齐 + FP16 `65,504` 溢出 | **16/24 GB VRAM 容量墙** + **$O(N^2)$ 3D+Audio 注意力** + **跨 NUMA `SYS` PCIe 带宽** | 转向动态块调度、Triton `64/128` 模态对齐打包与 FP8 Ulysses CP |
| **离群值量化** | `Q4_1 + FWHT-32`（`+0 MB` 胜过 SVD-r32） | **`INT8-ConvRot` / `MA-W4A8-FWHT32` + `QA-LoRA`** | **直接迁移**：`QA-LoRA` 须作用在 **`FWHT-32` 旋转后的激活 `H_32 x`** 上才可无损合并入零点 `m` |
| **少步蒸馏** | `D-DMD 3/4-NFE` + `8-NFE Polish` 诚实 Pareto | **`H3-OmniTurbo`（4/8-NFE 嵌套 + 有限差分 `rCM` + 对比 AV 代理 `g_av-ca`）** | **直接迁移**：用 AV 对比代理替代缺失的 CFG `g_ca`；用两点差分替代不兼容 FSDP 的 `torch.func.jvp` |
| **评测体系** | `VBench-16` + `FVD` + 配对检验 | **`VBench-2.0` + `VABench` + `HAVABench` + `OpenS2V-Eval` + `ADR (2609.18323)`** | **框架直接复用，新增音频同步、声学消歧与多参考主体门控** |

### 规律六：多卡 PC 工作站（5× RTX 4090）的跨 NUMA `SYS` 拓扑真相与并行铁律
基于本机 `nvidia-smi topo -m` 实测（`GPU0↔1 = PIX`，`GPU2↔0/1 = NODE`，`GPU3↔4 = PIX`，而 **`GPU0/1/2 ↔ GPU3/4 = SYS`** 跨双路 Xeon QPI/UPI 通道，NCCL All-to-All 有效带宽仅 **`~10–14 GB/s`**）：
- **绝对禁用 50 层 PCIe 张量并行（TP）**：细粒度 All-Reduce 会被跨 `SYS` 通信彻底拖垮；
- **首选 `1+4` 异构阶段拆分 + `FP8` Ulysses 序列并行**（注意 `num_attention_heads = 56` 整除 `{2, 4, 7, 8}`，正好匹配 `4` 路 CP）：
  - `GPU 0` 专职 Stage 1（`32B nvfp4_awq` 或 `8B MC-ARA`）与 Stage 3（`4.85 GiB` ViT3D + `0.564 GiB` Audio VAE）；
  - `GPU 1–4` 运行 4 路 Ulysses CP 承载无损 `pruned_bf16`（`10.06 GB/GPU`）：**纯 BF16 All-to-All 每步需交换 `71.6 GB/rank/NFE`（`768p 5s` 实测仅加速 `~1.8–2.4×`）**；切换为 **`FP8` (`e4m3fn`) All-to-All** 后通信量腰斩至 **`35.8 GB/rank/NFE`**，加速比可提升至 **`~2.5–3.0×`**；
- **弹性 `1+2` 同 `PIX` 降级通道**：当宿主机占用 2 张卡时，自动调度 `GPU 0` + `(GPU 3, 4)`（同 NUMA 1 `PIX` 直连，`~22 GB/s`）或 `(GPU 0, 1)` 跑双路 CP（`MA-INT8` `10.5 GB/GPU`），保证无卡死。

---

## 2. 本项目四阶段实操落地路线图（`minimax-h3-foundry`）

> 历史路径迁移说明：本项目已由早期草稿 `minimax-h3-deploy` 正式重构并迁移至 **`/home/chikaitian/project/minimax-h3-foundry`**，Conda 环境统一置于 **`/home/chikaitian/envs/minimax-h3`**，模型与缓存置于 `/home/chikaitian/`（严禁写入 `/root` 或 `/tmp`）。

### Phase 1（M3/M4）：环境、ModelScope 零重复底座与统一 Bridge 闭环
1. 在 `/home/chikaitian/envs/minimax-h3` 配置 `torch 2.6.0+cu124`、`triton 3.2.0`、`diffusers 0.43.0`（含环境内 `cuda-nvcc=12.4` 以便编译注意力内核，辅以纯 Triton 回退）；
2. 通过 `configs/models_manifest.yaml`（ModelScope 优先 + 相对软链零冗余）拉取 Tier 0/B 权重（`Comfy-Org/MiniMax-H3` `pruned_int8_convrot` / `pruned_bf16` + `MiniMax/MiniMax-H3` `vae/` & `audio_vae/`）；
3. 交付 `checkpoint_io.py`（打通 `Comfy-Org` `adaln_t_table` / `.comfy_quant` / `stacked QKV` 与 `Diffusers` 接口，强校验 `num_hidden_layers >= 51` 与 `17k+5 -> 207` AV 长度对齐）及 `gpu_pool.py`（`free_mib >= 16384` 门控与 `1+4` / `1+2 PIX` 弹性调度），记录首个 `20-NFE` 768p 5s 教师基线与 16GB/24GB 基线。

### Phase 2（Round 1–2）：免训练组合拳与官方 Turbo LoRA 评估
1. **Round 1（最高 ROI 免训练加速）**：叠加 `PROP-01`（`MA-INT8-ConvRot` / `MA-W4A8 g128` 模态加权校准 `0.45/0.35/0.20`）+ `PROP-04`（`AP-VEDA-Sage` 视频稀疏+音频稠密、`Dual-Spectrum` 仅限 `20-NFE` 且逐层重算 K/V）+ `PROP-06`（`FP8` Ulysses All-to-All）；
2. **Round 2（零训练成本少步基准）**：评估 `Comfy-Org` 官方 `4-step / 8-step` Turbo LoRA（硬性关闭缓存），在 `VBench-2.0`、`Flow5`、`VABench AV-Sync` 与 `ADR` 上测定诚实 Pareto 前沿。

### Phase 3（Round 3–5）：条件化轻量编码器、QAT 恢复与 Tri-Role 蒸馏
1. **Round 3**：训练 `Qwen3-VL-8B/4B MC-ARA`（`3.8–5.2 GB`），严格通过 `cos >= 0.990` 与 `|ΔADR| <= 1.2 pp` 门控后替换 16GB PC 端 32B 编码器；
2. **Round 4（按需触发）**：若 `MA-W4A8` 未过 16GB 质量门控，在 `5×4090` 上以 `480p 39f` 预计算轨迹运行 `DF-QALoRA`（Gated Block-AP + 冻结 `qweight` FSDP E2E-QP，峰值 `<= 18 GiB/GPU`，`+0.0 MB` 合并开销）；
3. **Round 5（按需触发）**：若官方 Turbo LoRA 损及 `ADR` 或 `Flow5`，运行 `H3-OmniTurbo`（单底座 Tri-Role LoRA `D-DMD` + 有限差分 `rCM` + AV 对比代理 `g_av-ca`）。

### Phase 4：顶会级配对评测与双算力路线交付
- 在 `5×4090`（`Plan 1`）完成全量配对 Wilcoxon + Bootstrap 95% CI 评测并输出面向 16 GB / 24 GB PC 的生产化配置；同时形成面向 `H100/B200` 集群（`Plan 2`：全参 768p 15s 蒸馏、`DiRotQ`/`NVFP4`、`Visual-DWD` 感知/GAN 训练与 `Edge-H3 3B` 跨架构蒸馏）的无缝升级方案。
