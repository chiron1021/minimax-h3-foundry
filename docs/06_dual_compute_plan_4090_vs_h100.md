# 06. 双算力路线规划：本地 `5× RTX 4090`（Plan 1）vs. 云端 `H100/B200` 集群（Plan 2）

> **核心结论前置**：在当前节点严格完成 **Plan 1（本机 `5× RTX 4090`）Rounds R0–R5 全部低成本验证门控前，不建议立即采购或扩容云端 `8×–32× H100` 集群**。实测算力、通信拓扑与显存账本证明：通过 `PROP-01..06` 的系统–算法协同设计，本机 `5× RTX 4090`（边际算力成本 `$0`）已能完整覆盖 **`1+4` 无损 BF16 教师基线**、**`24 GB / 16 GB` 全套训练免调 PTQ 与 `AP-VEDA-Sage` 稀疏加速**、**`8B/4B MC-ARA` 条件编码器蒸馏**，以及 **`480p 39f` 下 `DF-QALoRA` 与 `Tri-Role D-DMD` 训练**。仅当需要跨越「`768p 5–15s` 全参数长视频 QAT/蒸馏」、「`768p` 感知/GAN `Visual-DWD`」、「百万级音视频端到端 VLM 梯度对齐」或「`20.1B → 3B Edge-H3` 跨架构蒸馏」时，才触发向 Plan 2 H100 集群的升级开关。
>
> **配置基准与交叉引用**：Schema 锁定于 [configs/dual_compute_plan.yaml](../configs/dual_compute_plan.yaml) 与 [configs/models_manifest.yaml](../configs/models_manifest.yaml)；架构与技术细节见 [01. 架构与算力测算](./01_minimax_h3_architecture_and_compute.md)、[05. videomodel/HexaReel 迁移分析](./05_videomodel_hexareel_transfer_analysis.md)、[Subagent A 提案](./research/subagent_a_proposals.md) 与 [Subagent B 可行性审计](./research/subagent_b_feasibility.md)。

---

## 1. 双算力底座实证画像与硬件边界

### 1.1 Plan 1（本机 `5× RTX 4090` 工作站）实测拓扑与共享竞争红线

经本机实测探查（`2026-12-22`），Plan 1 并非理想化的「均质 122.8 GB 单池」，而是具有鲜明 **PCIe 4.0 + 跨 NUMA Socket 带宽不对称 + 外部宿主占卡**特征的共享工作站：

| 物理维度 | Plan 1 实测规格（本机） | Plan 2 目标规格（Unconstrained Cluster） | 工程约束含义 |
|---|---|---|---|
| **GPU 阵列** | `5× NVIDIA RTX 4090`（`24,564 MiB = 23.99 GiB`/卡，总计 `119.95 GiB` / `122.8 GB`），Ada `sm_89` | `8×–32× NVIDIA H100 80GB SXM5`（`640–2,560 GB`），Hopper `sm_90`（可选 Blackwell `B200` `NVFP4`） | Plan 1 单卡安全运行红线 **`<= 21.0 GiB/GPU`**（训练）/ **`<= 23.5 GiB`**（推理）；`16 GB` PC 模拟硬红线 **`<= 15.6 GiB`** |
| **稠密张量算力（Dense）** | 单卡 `165.2 TFLOPS` (BF16) / `330.3 TFLOPS` (FP8 FP16-accum) / `660.6 TOPS` (INT8/FP8-accum)<br>5 卡总计 `826 TFLOPS` (BF16) / `1.65 PFLOPS` (FP8) | 单卡 `989 TFLOPS` (BF16) / `1,979 TFLOPS` (FP8)<br>16 卡总计 `15.8 PFLOPS` (BF16) / `31.7 PFLOPS` (FP8)；`B200` 原生支持 `NVFP4` | `RTX 4090` **无原生 `NVFP4` 与 `W4A8` MMA 指令**，`W4A8` 必须经 Triton `INT4→FP8/INT8` 融合反量化命中 FP8/INT8 Tensor Core |
| **显存带宽** | `1,008 GB/s` GDDR6X（单卡） | `3,350 GB/s` HBM3（单卡，`3.32×`） | H100 高 HBM3 带宽与 80 GB 容量直接消除跨卡/Host BlockSwap 瓶颈 |
| **互联拓扑（实测关键）** | `nvidia-smi topo -m`：<br>• `GPU0 ↔ GPU1 = PIX`（NUMA 0）<br>• `GPU2 ↔ GPU0/1 = NODE`（NUMA 0）<br>• `GPU3 ↔ GPU4 = PIX`（NUMA 1）<br>• **`GPU0/1/2 ↔ GPU3/4 = SYS`**（跨 Xeon 6230R QPI/UPI！） | **`NVLink 4.0` 全互联 `900 GB/s`** 双向 + **`InfiniBand NDR 400 Gb/s`** | **Plan 1 最大系统陷阱**：4 路跨 `SYS` 的 NCCL All-to-All 有效带宽仅 **`~10–14 GB/s`**（而非理论 `25 GB/s`），必须启用 **FP8 All-to-All**；同 NUMA 1 的 `GPU3↔GPU4 (PIX)` 可达 `~22 GB/s` |
| **宿主与存储** | `2× Xeon Gold 6230R`（104 线程），**`1.0 TiB` RAM**，`/home/chikaitian` **`2.1 TiB`** 空闲（`/` 仅 `29 GiB`） | 高配主机内存 + 并行 NVMe/Lustre 存储（可存 `100K–1M` 片段） | Plan 1 `1 TiB` Host RAM 足以支持无阻塞 `BlockSwap` 与离线轨迹缓存，但需严守 `GEMINI.md` 路径与磁盘预算 |
| **运行环境与竞争** | `torch 2.6.0+cu124`, `triton 3.2.0`, `diffusers 0.43.0`；宿主无 `cu130`/`sageattention`/`flash_attn`/`comfy-kitchen`；外部宿主任务可能占卡 `9–13.5 GiB` | 原生 `cu126/128+`、`TransformerEngine`、`FlashAttention-3`、`SageAttention3` | Plan 1 `gpu_pool.py` 严禁盲用 `mem_fraction(0.65)`，须强制 **`free_mib >= 16384`** 门控与 `1+4 → 1+2 (PIX) → 1-GPU` 弹性降级 |

### 1.2 架构级基准工作负载（统一口径）

以下全部测算均锚定代码审计后的 MiniMax-H3 真实架构参数（详见 [Subagent A 基准账本](./research/subagent_a_proposals.md)）：
- **引导蒸馏单流前向**：Official `MiniMaxH3LoopDenoiser` 为 **`20 NFEs`**（`cfg=1.0`，非 40 NFEs）；单步精确算力 $\text{FLOPs} = 40.2\times 10^9 N + 1.4336\times 10^6 N^2$。
- **精确对齐序列长度（`align_num_frames(f, 17, 5)`）**：
  - `480p 39f`（QAT/蒸馏训练窗，`864×480`, `12` 视频潜帧 + `65×2` 音频潜帧）：$N \approx 5,190$，`~0.24 PFLOPs / NFE`。
  - `768p 5s`（`124f`, `1280×704`, `37×880 = 32,560` 视频 + `414` 音频 + `~126–256` 文本）：$N \approx 33,100$，**`2.902 PFLOPs / NFE`**（注意力占 `54.1%`），20 NFEs 合计 **`58.04 PFLOPs`**。
  - `768p 15s`（`365f`）：$N \approx 95,566$，注意力占比飙升至 **`77.3%`**，20 NFEs 合计 **`338.7 PFLOPs`**。
- **隐藏重组件约束**：Visual VAE 为 **`4.85 GiB` FP16 36 层非因果 `ViT3D`**（非轻量 CNN）；Audio VAE（`0.564 GiB`）因 BigVGAN `SnakeBeta` 必须锁定 **FP32**；`Qwen3-VL-32B` 截断至少需要 **51 层**（`hidden_states[50]`）；`Comfy-Org` 检查点已裁剪 `time_embedder` 并替换为 `adaln_t_table`（`40.23 GB` BF16）。

---

## 2. 三大核心方向：Plan 1 vs. Plan 2 详细执行方案

### 2.1 方向一：量化与 QAT（PTQ + `DF-QALoRA` vs. 全参数 `W4A4/NVFP4`）

| 子任务 | Plan 1（`5× RTX 4090` + `16 GB` PC 模拟） | Plan 2（`8×–32× H100 80GB SXM` / `B200`） |
|---|---|---|
| **无损/低损 PTQ（24 GB 甜点）** | **`MA-INT8-ConvRot` / `FP8-scaled`**：基于 `Comfy-Org` AdaLN-pruned 基座（`20.1B`）实施模态分层 AWQ+SmoothQuant（`0.45 Vid / 0.35 Aud / 0.20 Txt`，32 条教师轨迹 `~10 s`）与 `FWHT-32` 融合 3-模态激活缩放（单次融合 GEMM）。<br>*注：`AdaLN-MSVD` 仅在拉取 Tier B+ `66.28 GB` 非剪枝权重时启用；否则直接基于 `adaln_t_table`（Hermite 插值）。* | **全量 `33.1B` 与 `DiRotQ` + `Q-DiT`**：在 `512+` 多模态语料上执行 PCA 子空间旋转 **`DiRotQ`** 与 **`Q-DiT` 进化式逐块比特搜索**（`W4/W6/W8` 直接优化 `VBench-2.0 + VABench + ADR`）；在 Blackwell `B200` 上直接部署原生 **`NVFP4`** 与动态 `NVFP4/INT8` 路由。 |
| **极限 PTQ（16 GB PC 模拟）** | **修正版 `MA-W4A8`（`g=128` / `Q4_K` `~4.5 bpw` + `<= 5%` 敏感 `INT8`）**：按 `Subagent B` 显存修正，权重压至 **`11.94 GB`（`11.12 GiB`）**（避免 `Q4_1 g32` `14.08 GB` 在 `768p` 激活下逼近 `15.6 GiB` 边缘）。若 Triton `INT4→FP8` (`_scaled_mm`) 吞吐不理想，则回退 `w6a8`（`15.98 GB`）+ `BlockSwap`。 | **原生 `W4A4` / `NVFP4`（硬件 Tensor Core 直出）**：无需软件反量化，同时享受 `2×` 权重压缩与 `2×–4×` 峰值算力跃升。 |
| **QAT 精度恢复** | **`DF-QALoRA`（Round 4 条件触发，仅当 `MA-W4A8` 未通过 `16 GB` 质量门控）**：<br>1. 离线以 `1+4` BF16 管线生成 `128–256` 条 **`480p 39f`** 教师轨迹（`~15 GB` 磁盘）；<br>2. Stage 1 **`Gated Block-AP` + `FraQAT`**（5 卡并行处理不同块区，`~6.5 GiB/GPU`，双模态门控 `mse_vid` & `mse_aud`）；<br>3. Stage 2 **FSDP `FULL_SHARD` 冻结 `qweight` 模拟 `E2E-QP`**（`<= 17.8–20.5 GiB/GPU`，`wd=0.0`，解耦 LR，双 `min-SNR` 无 `bs=1` 归一化，音频 `TMD`，`QA-LoRA` 作用于 post-`FWHT-32` 激活实现 **`+0.0 MB`** 无损折叠）。 | **全参数 `768p 124f–243f`（5–10s）联合 QAT**：<br>在 `OpenVidHD + VGGSound + 多语种对话` 实拍音视频语料上运行 **活体 BF16 教师 + 全参数 Stage 2 STE**（取消 `QA-LoRA` 低秩约束），并与 **`SLA2-QAT`**（可训练稀疏-线性注意力路由）联合训练 `W4A4/NVFP4`。 |

### 2.2 方向二：少步蒸馏与条件编码器轻量化

| 子任务 | Plan 1（`5× RTX 4090`） | Plan 2（`8×–32× H100 80GB SXM` / `B200`） |
|---|---|---|
| **已有少步模型零成本基线** | **Round 2 必做前置**：直接评测 `Comfy-Org` 官方 **`4-step` 与 `8-step` Turbo LoRA**（`3.91 GB`），在 `VBench-16/2.0`、`Flow5`、`Synchformer` 与 `ADR` 上建立精确 Pareto 基线。 | 同左作对照组。 |
| **定制少步 DiT 蒸馏** | **`H3-OmniTurbo`（Round 5 条件触发）**：采用 **单基座 `Tri-Role`（`LoRA_off / student r=32 / critic r=16`）** 运行于 **`480p 39f`** 离线嵌套 20 步轨迹（`<= 20.4 GiB/GPU`）：<br>• 使用 **2 点有限差分 `rCM`**（规避 `torch.func.jvp` 与 FSDP/FA2 崩溃）；<br>• 引入 **AV 对比代理 `g_av-ca`** 专攻 `ADR` 与唇音同步；<br>• 发布 `{4-NFE, 8-NFE}` 诚实 Pareto。 | **全参数 `768p 5–15s` `pi-Flow v2 + rCM + D-DMD`**：无需离线轨迹预编码，直接在 `100K–1M` 真实 AV 片段上全参数蒸馏 `1–4 NFE`；并可训练 **`Self-Forcing` / `CausVid`** 因果自回归流式模型用于无限时长生成。 |
| **Stage-3 快速像素旁路（`Visual-DWD`）** | **`768p` 生产质量 `NO-GO`**：仅可做 `480p` 架构 PoC（目标 RGB 离线解码以防 `> 26 GiB` OOM）。`16 GB` 与 `24 GB` 生产解码一律使用 **分块 `ViT3D` Visual VAE + `FP32` Audio VAE**。 | **原生 `768p` 感知+LPIPS+GAN `Visual-DWD`**：在多卡 H100 上联合训练 `768p` 像素头消除 `16×16` 块效应与闪烁，彻底 bypass `4.85 GiB` `ViT3D` 解码尖峰。 |
| **Stage-1 条件编码器压缩** | **`8B / 4B MC-ARA`（Round 3）**：抽取 51 层 `Qwen3-VL-32B`（`nvfp4_awq` 单卡或 `int8` 双卡）`hidden_states[50]`（`4K–8K` 多模态提示词），训练 `~45M` SwiGLU 适配器 + 顶 6 层 `r=16` LoRA（动态读取 `config.json` 维度，不写死 `3584`），通过 `3×` 声学/参考图加权达成 **`cos >= 0.990`** 与 **`5.2 / 3.8 GB`** 零交换驻留。 | **端到端 DiT 梯度反传条件蒸馏**：将 DiT 速度预测 MSE 通过 `token_refiner` 直接反传至 `Qwen3-VL-4B/8B`（`100K` 片段）+ **`BitDistill` 亚 4-bit** 压缩（`<= 2.5 GB`）；同时保留 `Qwen3-VL-32B BF16` 全量常驻无损服务。 |
| **端侧学生蒸馏（`Edge-H3`）** | **Plan 1 仅做架构蓝图与 `<10 min` 单卡 FP16 溢出代理脚本**（不训练、不执行 NPU）。 | **Plan 2 独占**：`32×–64× H100` 执行 **`20.1B → 3B` 跨架构渐进蒸馏**（`2-Pass` 线性视频 + 稠密音文桥）+ **`TAE-H3`（`0-Conv3d`）** + 有界声码器。 |

### 2.3 方向三：部署、稀疏注意力与多卡并行

| 子任务 | Plan 1（`5× RTX 4090` + `16 GB` PC 模拟） | Plan 2（`8×–32× H100 80GB SXM`） |
|---|---|---|
| **单卡与长序列稀疏注意力** | **`AP-VEDA-Sage`（Round 1 `GO`）**：<br>• `64/128` 模态对齐打包 `[Text(→64) \| Audio(→64) \| Video(→128)]`；<br>• `[Text\|Audio] × All`（`~2.2%–3.7%` 条目）强制 **100% 稠密 BF16 SDPA**；`Video × Video` 运行 **`75%–85%` `VEDA/Radial` 块稀疏 + `SageAttn2++` / Triton `FP8/BF16` 核**（解决 `sageattention` 未预装与无公开 LSE 接口问题）。<br>**`Dual-Spectrum`（仅 `20-NFE`）**：双速率监测 `δ_vid` / `δ_aud`，历史缓冲（`1.06 GB`）放 pinned Host RAM，Audio Micro-Pass **强制逐层重算 `K_vid, V_vid`（`0.93 GB` 瞬态）**，严禁跨 50 层缓存（避免 `46.68 GB` OOM！）。 | **可训练稀疏路由器 + Hopper/Blackwell 核**：训练 **`VEDA` FP8 块重要性预测器** 与 **`SLA2-QAT`**，将视频稀疏推至 **`88%–92%`**，配合 **`FlashAttention-3`**（H100）或 **`SageAttention3 FP4`**（B200），同时保留音文 100% 稠密豁免。 |
| **多卡并行架构** | **`1+4` 异构阶段拆分 + 模态均衡 Ulysses CP**：<br>• **`GPU 0`**：常驻 `Qwen3-VL-32B`（`nvfp4_awq` `14.6 GiB`）或 `8B MC-ARA`（`5.2 GB`）+ `Visual VAE`（`4.85 GiB`）+ `Audio VAE FP32`（`0.56 GiB`）；<br>• **`GPU 1..4`**：4 路 Ulysses CP（`56/4 = 14 heads/rank`，音文行复制均衡）承载无损 `Pruned BF16`（`10.06 GB/卡`）或 `15s` `MA-INT8`，**强制启用 `FP8 All-to-All`** 减半跨 NUMA `SYS` 通信；<br>• **弹性降级**：外部占卡时自动退回 **`1+2`（同 NUMA 1 `GPU3↔4 PIX` `22 GB/s`，`28 heads/rank`）** 或 `4× DP` 并发评测池。 | **`CP8`（`56/8 = 7 heads/rank`）或 `2D TP2 × CP4`**：依托 `900 GB/s` NVLink 4.0 消除 All-to-All 通信墙，配合 **`vLLM-Omni` / `SGLang-Diffusion`**、`TransformerEngine FP8` 与连续批处理（`JetDiffusion` 调度），全链路（`32B VLM + 33.1B DiT + 双 VAE`）100% 常驻免卸载。 |
| **`16 GB` PC 生命周期保护** | **`lifecycle_16gb.py`**：强制 `free_mib >= 16384` 前置门控，3 阶段严进严出（`allocated < 512 MiB` 交接断言），`10–15s` 启用 **2-Stream 异步 pinned-RAM `BlockSwap`**（`5 GB / ~20` 块耗时 `~227 ms/step` `< 15%` 掩盖率）+ **`256×256` 空间 / `17f` 时序分块 `ViT3D` VAE**。 | 不需要 BlockSwap 或阶段卸载（单卡 80 GB 已完全吞吐）。 |

---

## 3. Plan 1 vs. Plan 2 五维定量对比总表

> **算力与口径说明**：表中时间与 MFU 均基于 `768p 5s`（`124f`, $N \approx 33,100$, `2.902 PFLOPs / NFE`）与 `768p 15s`（`365f`, $N \approx 95,566$, `16.94 PFLOPs / NFE`）实证公式推导，并采纳了 `Subagent B` 对跨 NUMA `SYS` 通信与 `MA-W4A8` 字节数的全部修正。

### 3.1 表 A：单卡显存占用（VRAM / GPU）与驻留能力

| 运行场景 / 角色 | Plan 1a：`16 GB` PC 模拟<br>（`4090` 限 `free_mib >= 16384`, Cap `15.6 GiB`） | Plan 1b：`1× RTX 4090`<br>（`24 GB`, Cap `23.5 GiB`） | Plan 1c：`5× RTX 4090`<br>（`1+4` 异构, 训练 Cap `21.0 GiB`） | Plan 2：`8×–16× H100 80GB`<br>（NVLink 4.0, Cap `78 GiB`） |
|---|---|---|---|---|
| **Stage 1 条件编码器** | `8B MC-ARA Q4`: **`5.2 GB`** + `1.8 GiB` acts = **`~7.0 GiB`**（无交换）<br>*（`32B nvfp4` `17.1 GiB` 需卸载）* | `32B nvfp4_awq`: **`14.6 GiB` + `2.5 GiB` = `17.1 GiB`**（单卡可驻留） | **`GPU 0` 常驻** `32B nvfp4`（`17.1 GiB`）或 `8B MC-ARA`（`5.2 GB` 与 VAE 共驻） | `Qwen3-VL-32B BF16`（`50 GB`）**全程常驻免卸载** |
| **Stage 2 推理 DiT（`768p 5s`）** | `MA-W4A8 g128` (`11.12 GiB`) + `2.6 GiB` acts = **`~14.3 GiB`**（`15s` 开 `BlockSwap` **`<= 15.2 GiB`**） | `MA-INT8-ConvRot`: **`19.5–20.0 GiB`** + `2.6 GiB` acts = **`~22.1–22.6 GiB`**（`Dual-Spectrum` 历史放 Host RAM） | **`GPU 1..4`**：`Pruned BF16` 分片 **`9.37 GiB`** + `~5.5 GiB` acts + `1.2 GiB` NCCL = **`~16.1 GiB/GPU`** | `Unpruned 33.1B BF16`（`66.2 GB`）或 `CP8` 分片（`8.3 GB/卡`）**全程常驻** |
| **Stage 3 双 VAE 解码** | `AudioVAE FP32`（`0.56 GiB`）+ 分块 `ViT3D`（`4.85 + ~2.0 GiB`）= **`~7.4 GiB`** | 同左 **`~7.4 GiB`**（必须先卸载 `INT8` DiT） | **`GPU 0` 专属**（接在 Stage 1 后或与 `8B MC-ARA` 共驻 **`~12.6 GiB`**） | 任意节点/多卡**零卸载常驻**（`+ Visual-DWD` 可选） |
| **QAT / 蒸馏训练峰值** | 不在 `16 GB` 上训练 | Stage 1 `Block-AP`: **`~6.5 GiB`**（单卡可用） | Stage 2 `DF-QALoRA`（`480p 39f`）: **`16.8–17.8 GiB/GPU`**<br>`Tri-Role D-DMD`（`480p 39f`）: **`~16.7–20.4 GiB/GPU`** | 全参数 `768p 5–15s` QAT + 活体教师 + `Visual-DWD` + `Edge-H3 3B` 蒸馏：**`~48–68 GiB/GPU`** |

### 3.2 表 B：计算利用率（MFU %）与有效算力（Effective TFLOPS/TOPS）

| 执行模式 | 硬件与精度 | 理论峰值算力 | 实测/预期 **MFU (%)** | 有效算力 | 主要制约因素 |
|---|---|---:|---:|---:|---|
| **Plan 1：单卡 `16 GB` PC（`BlockSwap` `15s`）** | `1× 4090` (`W4A8`→FP8 + Tiled) | `330.3 TFLOPS` (FP8-FP16) | **`24% – 34%`**<br>*(无 BlockSwap `34–40%`)* | `80 – 125 TOPS` | Triton `INT4→FP8` 寄存器压力 + PCIe 块预取边界开销 |
| **Plan 1：单卡 `24 GB 4090`（`MA-INT8` + `AP-VEDA-Sage`）** | `1× 4090` (INT8 GEMM + FP8/INT4 Attn) | `330.3 – 660.6` 混合 | **`38% – 46%`** | `140 – 260 TOPS` | **Ada 甜点区**：无 PCIe 通信、全权重 HBM/GDDR6X 常驻 |
| **Plan 1：`1+4` 4-Way Ulysses（`BF16` vs. `FP8 All-to-All`）** | `4× 4090` (BF16 / INT8) | `4× 165.2 = 661` (BF16)<br>`4× 330.3 = 1,321` (FP8) | **BF16: `22% – 28%`** (`5s`)<br>**FP8-A2A: `30% – 36%`** (`5s`) / **`38%+`** (`15s`) | `145–185 TFLOPS` (BF16)<br>`400–480 TOPS` (FP8) | **跨 NUMA `SYS` 通信墙**（`~12 GB/s`）：`5s` 通信占比在 BF16 达 `~58%`，FP8-A2A 降至 `~40%` |
| **Plan 2：`8× H100 SXM`（`CP8` + `TE FP8` + `FA3`）** | `8× H100` (FP8 / BF16) | `8× 1,979 = 15.83 PFLOPS` (FP8) | **`46% – 55%`** | `7.3 – 8.7 PFLOPS` | `900 GB/s` NVLink 4.0 使 All-to-All 占比跌破 **`< 5%`** |

### 3.3 表 C：互联通信量与单步（Per-NFE）耗时分解（`768p 5s` vs. `15s`）

| 并行方案（均使用 `4` 或 `8` 卡承载 DiT） | `768p 5s` 通信量 / Rank / NFE | 有效互联带宽 | 计算时间 / NFE | 通信时间 / NFE | 净单步耗时（加速比 vs `1× 4090` BF16 理论） |
|---|---|---:|---:|---:|---|
| **Plan 1 反例：`4× 4090 PCIe TP` (`_tp_plan`)** | `~26–38 GB`（100+ 次细粒度 All-Reduce） | `~10–12 GB/s`（跨 `SYS` 延迟主导） | `~4.4 s` | `~5.5 – 7.5 s`（含同步气泡） | **`~10.5 – 12.0 s / NFE`**（仅 `~1.3–1.6×`，**不采用**） |
| **Plan 1：`1+4` 4-Way Ulysses（`BF16 All-to-All`）** | **`71.6 GB / rank / NFE`**（50 层 QKV+O） | `~12 GB/s`（跨 NUMA `SYS`） | `~4.4 s` | **`~6.0 s`** | **`~10.4 s / NFE`**（`~1.7×–2.2×` @ `5s`；`15s` 升至 `~2.5×`） |
| **Plan 1 推荐：`1+4` 4-Way Ulysses（`FP8 All-to-All`）** | **`35.8 GB / rank / NFE`**（`e4m3fn` 减半） | `~12 GB/s`（跨 NUMA `SYS`） | `~4.4 s` | **`~3.0 s`** | **`~7.4 s / NFE`**（**`~2.4×–2.9×`** @ `5s`；`15s` 达 **`~3.0×`**） |
| **Plan 1 降级：`1+2` Intra-`PIX`（`GPU 3↔4`, `MA-INT8`）** | **`35.8 GB / rank / NFE`**（2-Way FP8 A2A） | **`~22 GB/s`**（单 PCIe 桥同 NUMA 1） | `~4.5 s`（INT8 加速） | **`~1.6 s`** | **`~6.1 s / NFE`**（2 卡即跑出近线性 `~1.7×`，无 `SYS` 跨片惩罚） |
| **Plan 2：`8× H100 SXM CP8`（`FP8 TE + FA3`）** | `~18 GB / rank / NFE`（8 路 FP8 A2A） | **`~750+ GB/s` 有效**（NVLink 4.0） | **`~0.42 s`** | **`~0.025 s`** | **`~0.45 s / NFE`**（20 步仅 `~9 s`，8 步 `~3.6 s`！） |

### 3.4 表 D：研发全周期墙钟时间（Wall-Clock）与云端估算成本

> **云端参考费率**：按 2026 年主流市场 `H100 80GB SXM` 按需/竞价约 **`$2.80 / GPU-hr`**（`8× H100` ≈ `$22.4/hr`，`16× H100` ≈ `$44.8/hr`）；本地 `5× RTX 4090` 边际电费忽略记 `$0` 云支。

| 研发里程碑任务 | Plan 1（`5× RTX 4090` 本地闭环） | Plan 2（`8×–16× H100` 集群） | 成本对比与差异本质 |
|---|---|---|---|
| **M3–M4 闭环基线 + `1+4` BF16 教师参考 + R1 全部 PTQ/Sparse 消融（`N=30..256`）** | **`~12 – 18 h`**（`4× DP` 并发评测），**`$0` 云费** | `~2 – 3 h`（`$50 – $90`） | Plan 1 完全胜任，无须为 PTQ 与稀疏推理租用 H100 |
| **R2 Turbo 4/8 步评测 + R3 `8B/4B MC-ARA` 特征抽取与训练** | 抽取 `~45 min` + 训练 `~2 h` + 评测 `~3 h` = **`~6 h`**，**`$0` 云费** | `~1 h`（`~$25`） | `MC-ARA` 仅需训练 `~45M` 适配器，Plan 1 半天内完成 |
| **R4 `DF-QALoRA`（`480p 39f` vs. Plan 2 `768p 124–243f`）** | `480p` 轨迹缓存 `~2 h` + Stage 1 `~2.5 h` + Stage 2 `~2.5–4 h` = **`~7 – 9 h`**，**`$0` 云费** | `768p` 全参 QAT（`16× H100`, 50K 片段）：`~18 – 28 h`（**`$800 – $1,250`**） | Plan 1 覆盖 `480p` 低秩恢复验证；Plan 2 才具备 `768p` 全参稳态训练能力 |
| **R5 `H3-OmniTurbo`（`480p` `Tri-Role` vs. Plan 2 `768p` `pi-Flow/DWD`）** | `480p` 轨迹 `~3 h` + 3 阶段 D-DMD/rCM `~12 – 17 h` = **`~15 – 20 h`**，**`$0` 云费** | `768p` 全参 `rCM + Visual-DWD`（`16× H100`）：`~36 – 60 h`（**`$1,600 – $2,700`**） | Plan 1 可验证算法与 `g_av-ca` 增益；`768p` `Visual-DWD` 生产级训练必须上 Plan 2 |
| **`Edge-H3` (`20.1B → 3B`) + `1M` VLM 端到端梯度蒸馏** | **不可行**（仅做 `< 10 min` FP16 代理检查） | `32× H100` `~5 – 10 天`（**`$10,000 – $21,000+`**） | 高昂资本支出，必须在 Plan 1 充分论证需求后再决策 |
| **全套基准验证总预算（R0–R5 完整研发循环）** | **总墙钟 `~40 – 53 h`（约 `2–3` 个工作日），云费用 `$0`** | 完整 H100 升级档（含 `768p` 全参 QAT+Distill+DWD）：**`$2,500 – $4,100`**（含 `Edge-H3` 则 **`$13K – $25K+`**） | 先跑通 Plan 1 可节省 **100% 探索期云支出** |

### 3.5 表 E：预期画质、音画同步与端到端延迟缩放投影

| 指标维度（`768p 5s @ 24fps` 为主基准） | Plan 1 基线：`1× 4090` `MA-INT8 + AP-VEDA + Dual-Spec`（`20 NFE`） | Plan 1 极速：`1× 4090` `8-NFE Turbo + AP-VEDA`（`24 GB`） | Plan 1 `16 GB` Sim：`MA-W4A8 g128 + DF-QALoRA + 4-NFE + AP-VEDA` | Plan 1 多卡：`5× 4090 1+4`（`FP8-A2A`, `8-NFE / 20-NFE`） | Plan 2：`8×–16× H100`（`768p` 全参 `rCM/DWD` + `CP8`） |
|---|---|---|---|---|---|
| **`768p 5s` 端到端生成耗时**<br>*(含 Stage 1 + Stage 2 + Tiled VAE)* | `~110 – 145 s`<br>*(未优化 INT8 基线 `~3–7 min`)* | **`~65 – 85 s`**<br>*(`4-NFE` 可达 `~35–45 s`)* | **`~45 – 65 s`**<br>*(Tiled `ViT3D` VAE 占 `~12–18 s`；`480p` `~18–25 s`)* | **`~22 – 32 s`** (`8-NFE`)<br>**`~38 – 52 s`** (`20-NFE`)<br>*(`BF16 教师 ~75–95 s`)* | **`~4 – 9 s`** (`4/8-NFE`, `+DWD` 最低 `~4 s`)<br>**`~15 – 22 s`** (`20-NFE` 全精)<br>*(H100 FP8 4 步蒸馏权重迁回单张 4090 预期 `~28–35 s`)* |
| **`VBench-16 / 2.0` 相对无损 BF16** | `|\Delta| <= 0.5%` | `|\Delta| <= 0.8%`（`Flow5 >= 92%`） | `|\Delta| <= 0.8% – 1.2%`（依赖 R4 `DF-QALoRA`） | **`0.00%`（无损教师）** / `< 0.5%` | **`+1.5% ~ +3.0%` vs. Plan 1 压缩版**（消除 AdaLN 剪枝与 `480p` 训练分辨率差，见 [configs/dual_compute_plan.yaml](../configs/dual_compute_plan.yaml)） |
| **`ADR`（音频消歧）与 `VABench` 保持** | `|\Delta \text{ADR}| <= 0.8\text{ pp}$ | `+1.5 ~ +3.0 pp`（R5 `g_av-ca` 增益潜力） | `<= 1.0 pp`（`0.45/0.35/0.20` + 稠密 Zone B + `DF-QALoRA`） | 与 BF16 教师对齐 | **`+2.0 ~ +4.0 pp` ADR**（`100K+` 真实 AV 语料全参数端到端微调） |
| **`AV-Sync`（`5s` & `15s 768p`）** | `< 5 ms` 漂移（修正 `17k+5` 后） | `< 10 ms` 漂移 | `< 15 ms` 漂移 | `< 5 ms` 漂移 | **`15s (360f)` 长视频同步漂移显著收敛**（原生 `768p 15s` 训练覆盖） |

---

## 4. 明确 ROI 评估与 H100 扩容决策结论（Decision Verdict）

### 4.1 最终决策裁定：**暂不启动 H100 云端扩容，优先榨干 Plan 1（`5× RTX 4090`）R0–R5 全部门控**

基于当前技术现状与投入产出比（ROI）核算，给出明确工程裁定：

1. **为什么现在租用 H100 是低 ROI 决策**：
   - 在 M3–M4 阶段，核心未知数（如 `Comfy-Org` `int8_convrot` / `w6a8` / `Turbo 4/8-step` 的真实画质与 `ADR` 基线、`AP-VEDA-Sage` 的音文稠密保护收益、`1+4 FP8 All-to-All` 的真实 PCIe 加速比、`8B MC-ARA` 对 `32B` 语义的保持率）**100% 可在零边际云费用的本机 `5× RTX 4090` 上于 2–3 个工作日内完成定量证伪**。
   - 若直接上云租用 `8×–16× H100`，往往会把大量算力空耗在环境适配、`17k+5` 对齐修 Bug 与基线探索上，单次全量训练即需 `$2,500–$4,100`，属于典型的过早基建扩张。
2. **Plan 1 能够独立交付的核心研究与工程产出**：
   - 完整的 `Comfy-Org ↔ Diffusers` 兼容加载器与 `167 ms` AV 对齐修复（`PROP-05`）；
   - `1+4` 无损 BF16 教师基线与统计检验完备的 `VBench-2.0 + VABench + ADR` 评测体系（`PROP-06`）；
   - 训练免调的 **`MA-INT8-ConvRot` + `AP-VEDA-Sage` + `Dual-Spectrum`（逐层 K/V）** 与 **`8B MC-ARA`**，足以把单张 `RTX 4090` 推入 **`~22–85 s`（`1+4` / `8-NFE`）** 的高保真可用区间，并把 **`16 GB` PC 模拟**压入 **`<= 15.2 GiB`** 稳定闭环。

### 4.2 升级至 Plan 2（`8×–32× H100`）的四大硬性触发门槛（Escalation Gates）

仅当出现以下任一**经过 Plan 1 数据证实**的客观条件时，才批准立项启动 Plan 2云端集群：

1. **Trigger 1（`16 GB` 质量硬缺口）**：`MA-W4A8` 经 R4 `480p` `DF-QALoRA` 恢复后，在 `768p 5s` 评测上仍无法满足 `|ΔVBench| <= 1.0%` 或 `|ΔADR| <= 1.0 pp`，且归因确认为「`480p → 768p` 分辨率泛化差」或「`QA-LoRA` 低秩瓶颈」，需要 `768p` 全参数 STE QAT。
2. **Trigger 2（`4-NFE` + `Visual-DWD` 产品化需求）**：R2/R5 证实官方与 `480p` LoRA 蒸馏无法兼顾 `4-NFE` 极速与 `>= 90% Flow5` 动态保留，或产品要求 `16 GB` PC 端彻底消除 `4.85 GiB` `ViT3D` VAE 耗时——此时必须上 `16× H100` 训练 `768p` 全参数 `pi-Flow/rCM` 与感知/GAN `Visual-DWD`。
3. **Trigger 3（`15s` 长视频多主体一致性）**：业务需要原生 `768p 10–15s`（`240–365f`）流式低延迟生成（`Self-Forcing` / `CausVid`），超出 `5× 4090` 训练激活容量。
4. **Trigger 4（`Edge-H3` 端侧立项）**：项目正式决定将 MiniMax-H3 能力落地到 `8–12 GB` 手机 NPU / 端侧设备，需要 `32×–64× H100` 执行 `20.1B → 3B` 跨架构蒸馏与 `0-Conv3d` `TAE-H3` 训练（详见 [05. Part B 端侧蓝图边界](./05_videomodel_hexareel_transfer_analysis.md)）。

---

## 5. `v0.6.0` 实测校准：Plan 1 达成边界与 A100 / H100 步数蒸馏与 QAT 算力核定

经过 Round 1–3 在 `5× RTX 4090` 上的完整实测（详见 [round1_silicon_benchmark_report.md](research/round1_silicon_benchmark_report.md)、[round2_silicon_benchmark_report.md](research/round2_silicon_benchmark_report.md) 与 [round3_silicon_benchmark_report.md](research/round3_silicon_benchmark_report.md)），Plan 1 已大幅超越最初预期：
- **单卡 24 GB RTX 4090**：已实现 **`58.5 s` warm (`61.2 s` amort)** 的真 Sub-60s 完整 `768×1344 124f @ 24fps` 音视频联合生成（`4.11×` 快于 5×4090 PP4 BF16 教师，全纪录 `SNR 26.34 dB`，`AV-Sync 231.2 ms`，`0/8` 坍塌）；`Turbo-8@5` Balanced-Gold 达 **`67.6 s` warm**（`PickScore 20.28`，`AV-Sync 201.2 ms`，`0/8` 坍塌）。
- **16 GB / 12 GB / 8 GB 消费级 PC 全覆盖**：`12 GB` 档位实测 `9.85 GiB` 峰值显存 + `44.2 GiB` Host RAM（2-slot Ring-Buffer `-10.7 GiB`）且在 30-prompt 规模上与 `24 GB` 画质逐小数位一致；`8 GB` 档位实测 `6.16 GiB` 峰值显存解锁原生 `768×1344` 音视频生成。

同时，实测亦明确划定了 **`5× RTX 4090` 不适合强行承担的训练任务**（在线全分辨率 `768p` 20B DiT 步数蒸馏 `D-DMD/rCM` 与全参数 QAT），并核定对应的 `A100 80GB SXM4` / `H100 80GB SXM5` 集群需求：

| 训练目标（`20.1B` AdaLN-pruned Omni-DiT，先蒸馏后量化） | 推荐最小集群 | 单步耗时 / 有效 Batch | 训练总时长估算 | 说明与风险 |
|---|---|---|---|---|
| **① `LoRA` 步数蒸馏（`4步 → 2步` / 强化 `4步` 音画稳定，混合 `480p+768p`）** | `8× A100 80GB` / `8× H100 80GB` | `A100 ~22–32 s/step`；`H100 ~8–12 s/step`（`BS=8–16`） | **`A100`: `1.5–2.5 天`；`H100`: `12–24 小时`** | 需同时驻留 Student + Fake Score + Real Score（冻结教师），`80 GB` 显存 + NVLink 可免除 CPU offload 瓶颈 |
| **② 生产级全参/高秩 `768p` 2–4步 `D-DMD / rCM` 蒸馏** | `16× H100 80GB SXM`（或 `32× A100`） | `H100 ~6–10 s/step`（`BS=32–64`，FSDP2+CP） | **`H100`: `2–4 天`；`A100`: `4–7 天`** | 达到与官方 Turbo LoRA 同级或更优的 `2–4步` 音画零坍塌泛化 |
| **③ `W4A8 / NVFP4` QAT-LoRA（在蒸馏后执行，恢复 4-bit 量化损失）** | `8× A100 80GB` / `8× H100 80GB` | `A100 ~10–15 s/step`；`H100 ~4–6 s/step`（`BS=16`） | **`A100`: `8–14 小时`；`H100`: `3–6 小时`** | 严格遵循「**先全精度步数蒸馏 → 再做 QAT/PTQ 量化**」顺序，避免 4-bit 阶跃噪声破坏 ODE 速度场曲率 |
| **④ 本地 `5× RTX 4090` 高 ROI 训练定位** | `5× RTX 4090 24GB`（PCIe） | `MC-ARA v2`（`3,199` 开放域样本）+ `AS-SVD v2` | **`~15–25 分钟`（`$0` 云费）** | 文本编码器条件蒸馏与免训练闭式 SVD 残差在本地 5×4090 上具备最高投入产出比 |
