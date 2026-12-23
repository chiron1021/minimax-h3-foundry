# 05. `videomodel` 与 `HexaReel` 技术迁移分析：从 2B 端侧栈到 MiniMax-H3 Foundry

> **文档定位与硬件边界声明（重要）**
> 1. **Part A（`videomodel v2.14.0`）**：面向本机 **`5× RTX 4090 (24 GB)`** 工作站与 **`16 GB` 消费级 PC 模拟**的**直接可迁移技术栈**，涵盖架构感知量化与 1 秒校准、`Q4_1 + FWHT-32` 与通道整除性审计、流匹配 QAT 三大失效模式修复、嵌套步数与单基座多角色 `D-DMD` 蒸馏、2-Pass 线性注意力流式推理，以及 `gpu_dispatcher.py` + `topvenue_metrics.py` 自动化评测脚手架。
> 2. **Part B（`HexaReel v1.8.1-universal`）**：**严格限定为「架构兼容性与前瞻设计约束分析（Architecture Compatibility & Design Guardrails ONLY）」——绝非本机 NPU 实机执行计划。** 本实验服务器不存在任何高通骁龙（Qualcomm Snapdragon `SM8750` / `SM8850` / `SM8250`）或移动端 NPU 设备，因此不在本机执行 QNN/HTP 编译或移动端真机测试；仅允许在单张 RTX 4090 上运行极轻量（`< 10 min`）的 **FP16 动态范围溢出、`deep_prescale` 数值等价性与 `mod 32/128` 对齐代理审计脚本**，为未来在 Plan 2（H100 集群）上蒸馏 `3B` 级 `Edge-H3` 学生模型提供工程红线。
>
> **关联文档**：[01. MiniMax-H3 架构与算力测算](./01_minimax_h3_architecture_and_compute.md) ｜ [04. 大视频模型 PC 部署经验](./04_large_video_model_pc_deployment_lessons.md) ｜ [06. 双算力路线规划（4090 vs H100）](./06_dual_compute_plan_4090_vs_h100.md) ｜ [Subagent A 技术提案](./research/subagent_a_proposals.md) ｜ [Subagent B 可行性门控](./research/subagent_b_feasibility.md)

---

## 1. 总体迁移矩阵：`videomodel` + `HexaReel` 到 MiniMax-H3 的映射

`videomodel`（SANA-Video 2B 算法与训练侧）与 `HexaReel`（`SANA-Hex` Android/C++/Hexagon HTP/Vulkan 运行时侧）构成一套完整的**算法–系统协同设计闭环**：前者解决低比特量化与少步蒸馏中的**方差淹没、STE 震荡与轨迹坍塌**，后者解决推理落地中的**分阶段驻留、静态图爆炸、FP16 `65,504` 溢出与内存带宽墙**。

| 技术域 | 源仓库实证资产 | 迁移至 MiniMax-H3 **PC GPU（`16 GB / 24 GB / 5× 4090`）** | 面向未来 **`Edge-H3`（NPU 设计护栏，非本机执行）** |
|---|---|---|---|
| **架构感知量化与校准** | `week04_quant_lib.py`（Linear+Conv2d 统一量化、`1.03 s` AWQ+SmoothQuant、`TempINT8` + 结构 BF16/FP32 保护） | **直接迁移（Round 1）**：模态分层校准权重（`0.45 Vid / 0.35 Aud / 0.20 Txt`），高敏投影保留 `INT8`，`proj_in/out`、`audio_proj`、`norm_q/k`、`time_embedder`、`AudioVAE` 锁 `FP32/BF16` | **强制护栏**：避免触发逐通道降级为逐张量的 QNN 算子拆分；保留时间/跨模态敏感层高比特 |
| **旋转对齐量化格式** | `Q4_1`（非对称 `QK=32`）+ `FWHT-32`（`+0 MB`，`p_w=0.0204` 统计胜过 `SVD-r32`）+ `Cin % 32` 审计 | **直接迁移（Round 1）**：利用 H3 全主干 `5376/7168/14336/5120/2688` **100% 整除 `32` 与 `128`** 的红利；注意 `16 GB` PC 需用 `g=128 / Q4_K`（`4.5 bpw`）替代 `Q4_1 g32`（`5.0 bpw`）以防激活 OOM | **强制护栏**：`Q4_1 + FWHT-32`（`5.0 bpw`，`20 B / 32 weights`）与 GGUF v2 位精确对齐，仅 `+0.66%` HVX 周期（HMX 融合后为 `0`），显著优于 `+22.45%` 周期的 `SVD-r32` |
| **流匹配 QAT 修复** | `RV-LSQ-SVD` & `Co-Design QAT`：控方差 + `min-SNR(γ=5.0)` 无 `bs=1` 归一化 + `TMD` + 2-Stage `Gated Block-AP` / `E2E-QP` + 解耦 AdamW LR | **直接迁移（Round 4，条件触发）**：升级为 `DF-QALoRA`——双模态门控（`mse_vid` 与 `mse_aud`）、`shift_v=12 / shift_a=3` 独立 min-SNR、`QA-LoRA` 作用于 **post-`FWHT-32` 激活**实现 `+0.0 MB` 折叠 | **直接收益**：Stage 2 锁定整数 `qweight`（`wd=0.0`），确保端侧导出权重无未折叠低秩分支 |
| **少步蒸馏与 Pareto 前沿** | 嵌套 24 步网格 + 无 CFG 烘焙 + `1-teacher-2-role` LoRA Critic（`< 21.3 GB/GPU`）+ `4-NFE` vs `8-NFE` 诚实 Pareto | **直接迁移（Round 2 / Round 5）**：扩展为 **`Tri-Role` 单基座 LoRA 引擎**（`< 20.8 GiB/GPU`），对齐 20 步双调度网格；用 AV 对比代理 `g_av-ca` 替代 CFG `g_ca`；用**2 点有限差分 `rCM`** 规避 `jvp` 与 FSDP/FA2 冲突 | **关键前提**：`cfg=1.0` 单流前向使端侧推理延迟减半；依据设备算力预算选择 `4-NFE`（稳 `E_warp`）或 `8-NFE`（保 `>= 92%` 动态运动） |
| **长序列流式与内存调度** | `2-Pass` 线性注意力（`cos=0.999955 @ 81f`）+ 3 阶段串行卸载 + `ggml_gallocr` + `TAEW2.1`（`0-Conv3d`） | **架构差异适配**：H3 主干为 $O(N^2)$ 非因果全注意力，不可直接套用线性 2-Pass，改用 `AP-VEDA-Sage`（`64/128` 模态对齐打包）+ `Dual-Spectrum`（**逐层重算 `K_vid, V_vid`**）+ `16 GB` 3 阶段 `BlockSwap` + 分块 `ViT3D VAE` | **强制护栏**：未来 `Edge-H3 3B` 学生采用「**2-Pass 线性视频 + 稠密音文跨模态桥**」混合架构，并以 `0-Conv3d` `TAE-H3` 替代 `4.85 GiB` 36 层 `ViT3D` |
| **工程调度与顶会评测** | `gpu_dispatcher.py`（`fcntl` 19-job DAG + 5s 双重轮询）+ `topvenue_metrics.py`（VBench-16、零泄漏 FVD/KVD/FID、Bootstrap/Wilcoxon） | **直接复用与扩展（Round 0+）**：升级为 `gpu_pool.py` v2（增加 `free_mib >= 16384` 与共享宿主反抢占探测）；评测套件扩展为 **VBench-16/2.0 + VABench + Synchformer + CLAP + FAD + ADR** | **端侧遥测补充**：移动端禁用单一 `PSS`（漏统计 `ION/DMA-BUF`），改用 `/proc/meminfo MemAvailable` 增量 + ABBA 同温 + Wi-Fi ADB 协议 |

---

## 2. Part A — `videomodel` (`v2.14.0`) 可复用核心技术深挖

### 2.1 架构感知的层解剖、1 秒校准与敏感度保护

`videomodel` 在启动量化前，首先对模型进行**算子构成与激活离群值解剖**，这一方法论对 69.2B 全模态体量的 MiniMax-H3 尤为关键：

1. **统一 `Linear + Conv2d` 量化接口（`week04_quant_lib.py` & `q4_1_ste_modules.py`）**：
   - 在 SANA-Video 2B 中，`58.69%` 的权重位于由 `Conv2d(1x1)` 与 `Conv2d(3x1)` 实现的 `GLUMBConv` FFN 中；仅量化 `nn.Linear` 会遗漏近六成 DiT 参数。`week04_quant_lib.py` 统一封装 `Linear` 与 `Conv2d`，并通过 `conv_temp_to_ggml` 将时间卷积 `[Cout, Cin, 3, 1]` 无损重排为 `[3, Cout, Cin]` 切片矩阵乘。
   - **MiniMax-H3 映射**：H3 主干 `50` 层 Transformer 中的 `QKV/O` 与 `SwiGLU` FFN（`20.1B` 参数）全部为标准 `nn.Linear`，可直接复用统一量化抽象；同时必须将 `Visual VAE`（36 层 `ViT3D`）或 `Audio VAE`（`1D Conv`）排除在激进 4-bit 链路外——尤其是 **`Audio VAE` 必须锁定 `FP32`**（详见 [Subagent B 可行性报告](./research/subagent_b_feasibility.md)）。
2. **`88×` 更快的 `1.03 s` AWQ + SmoothQuant 校准（vs. GPTQ）**：
   - `week04_quant_lib.py` 仅使用 **3 条校准提示词**（总耗时 **`1.03 s`**），对 `PackedInt4Module`（`g128` BF16 `scale/zero` + `uint8` 半字节打包）执行 **AWQ $\alpha \in \{0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0\}$ 网格搜索**，对 `PackedInt8Module` 执行 **SmoothQuant $\alpha = 0.5$**。
   - **实测对比**：相比耗时 `91.12 s` 的二阶 GPTQ，该方法**快 `88×`**，且感知误差 **LPIPS 降低 `23.9%`**。
   - **MiniMax-H3 适配（模态分层校准）**：由于 H3 中线性投影与交叉注意力同样存在高达数十倍的激活离群值，且视频占 `98.4%` token（`N=32,560 @ 768p 5s`）而音频仅占 `1.25%`（`N=414`），直接按全局均值计算 AWQ/SmoothQuant 通道显著性会导致视频离群值掩盖音频关键通道。因此迁移时（`PROP-01`）应在 **16–32 条教师轨迹**上按模态加权聚合通道统计量：**`0.45 Video + 0.35 Audio + 0.20 Text`**，同时在在线 `FWHT-32` 量化后处理中按 `token_tags` 分别计算三组动态激活缩放因子 $(s_{\text{txt}}, s_{\text{aud}}, s_{\text{vid}})$，并通过单次融合 GEMM 的逐行缩放尾声（epilogue）写出，避免拆成 3 次小矩阵核启动。
3. **混合精度保护策略（`TempINT8` + 结构 BF16/FP32）**：
   - 在 SANA-2B 中，线性与交叉注意力层存在 **`88.44×`** 激活离群值，而时间卷积 `ff.conv_temp`（`301M` 参数）对 INT4 极为敏感——将其保留为 **`Q8_0`（`QK8_0=32`）** 可使 LPIPS 下降 **`-0.0357`**（$p = 9.8 \times 10^{-4}$）；同时将 `DW-Conv 3×3`、归一化层、`proj_in/proj_out` 与 `scale_shift_table` 保留在 `BF16/FP32`。
   - **MiniMax-H3 映射**：在 `16 GB` 级 `W4A8` 配置中，对早期/末期层（Blocks `0–4, 45–49`）及音频梯度高敏的 `to_v` / `to_out`（占 DiT 权重 `<= 5%–10%`）保留 `INT8/FP8`，并将 `proj_in/out`、`audio_proj_in/out`、`norm_q/k`、`time_embedder`（若为 unpruned）与 `AudioVAE` 严格锁定在 `FP32/BF16`。

### 2.2 `Q4_1` + `FWHT-32` 统计优于 `SVD-r32` 与通道整除性审计

`videomodel` 在 Week 7–10（`B1-Q1..B1-Q4`）系统对比了硬件对齐量化格式，给出三条可直接指导 MiniMax-H3 的定量结论：

1. **非对称 `Q4_1` 优于对称 `Q4_0`**：采用 `QK4_1=32` 的非对称 4-bit 格式（无符号 `[0..15]` + FP16 `d` 与 `m`，每 32 权重占 `20 B` = **`5.0 bpw`**），将 FFN 权重相对 L2 误差从 **`0.0907` 降至 `0.0740`**。
2. **正交块旋转 `FWHT-32`（`+0 MB`）在统计学上显著击败低秩 `SVD-r32`**：
   - 在量化前左/右乘 $32 \times 32$ 快速沃尔什-阿达玛矩阵 $H_{32} = H_{32}^T = H_{32}^{-1}$，可在 **`+0 MB` 权重开销**下打散通道离群值（端侧 HVX 仅多 **`+0.66%` 周期**，且可在 HMX 激活准备中融合归零；PC GPU 上亦可与激活量化融合进单一 Triton Kernel）。
   - **`VBench-256`（$N=256$ 配对检验）**：`Q4_1 + FWHT-32`（`B1-Q3`）感知保真度显著优于 `SVD-r32`（`B1-Q4`）：**LPIPS `0.2667` vs. `0.2778`**（Wilcoxon $p_w = 0.0204$）。反之，在 `FWHT-32` 之上再叠加 `SVD-r32` 会增加 **`+30 MB` 权重** 与 **`+22.45%` HVX 周期**，却对 `PickScore`（$p_w = 0.916$）和 `LPIPS`（$p_w = 0.113$）均**无统计学显著收益**。
3. **跨模型通道整除性审计（为什么 MiniMax-H3 天生契合 `FWHT-32/128`）**：
   - `fwht_blocksize_weight_anatomy.json` 的审计表明，SANA-Video 2B（`Cin = 2240, 6720`）由于 `2240 % 128 = 64 != 0`，**`0/40`** 层能整除 `128`，只有 **`bs=32`** 能实现 **`40/40`** 整除并将 SQNR 从 **`21.883 dB` 提升至 `22.151 dB`**（对比模型还包括 LTX-Video 2B `Cin=2048, 8192` 与 Wan2.1-1.3B `Cin=1536, 8960`）。
   - **MiniMax-H3 架构红利与 `16 GB` 比特率修正**：经源码核验，MiniMax-H3 主干全部核心线性维度——`hidden_size = 5376`（`42×128`）、`inner_dim = 7168`（`56×128`）、`ffn_dim = 14336`（`112×128`）、`text_dim = 5120`（`40×128`）、`time_embed_dim = 2688`（`21×128`）——**100% 同时整除 `32` 和 `128`**，零填充即可支持 `FWHT-32` 或 `FWHT-128`。
   - **⚠️ `Subagent B` 关键显存修正**：在 20.1B AdaLN 剪枝版 H3 上，若严格使用 `Q4_1 g32`（`5.0 bpw`）+ `10%` INT8 敏感层 + `0.62 GB` AdaLN，总权重将达 `14.08 GB`（`13.11 GiB`），叠加 `768p 5s` 激活后逼近 `16 GB` PC 极限（`15.6–16.1 GiB`）；因此 **`16 GB` PC 档的 `MA-W4A8` 须采用 `g=128` / `Q4_K` 级双层缩放（`~4.5 bpw`）+ `<= 5%` INT8 保护**，将 DiT 权重压至 **`11.94 GB`（`11.12 GiB`）**，留出安全激活余量。此外，RTX 4090（Ada `sm_89`）原生支持 `INT8×INT8`（`torch._int_mm`）与 `FP8`（`torch._scaled_mm`，`330–660 TOPS`）而非原生 `W4A8` MMA 指令，故需以 Triton `INT4→FP8` / `INT4→INT8` 融合反量化核微基准验证其优于 BF16。

### 2.3 流匹配 QAT 三大经验失效模式及根治方案

`videomodel`（`train_rv_lsq_svd_qat_5gpu.py`、`train_codesign_qat_5gpu.py`）通过消融实验定位了在视频 Flow-Matching DiT 上直接做 Naive STE QAT 必败的三大根因，并给出了经过 5× RTX 4090 实证的完整修复方案：

| 失效模式 | 实证症状与物理根因 | `videomodel` 根治机制 | MiniMax-H3 (`DF-QALoRA`, `PROP-02`) 适配改造 |
|---|---|---|---|
| **A. 流匹配目标方差淹没与轨迹漂移** | 纯 FM 目标方差（`0.15–0.17`）比量化残差（`~0.001`）大两个数量级，导致学生轨迹严重漂移（`LPIPS = 0.4030`） | **同噪声流形控制变量（Control Variate）+ `min-SNR(γ=5.0)` + `TMD`**：<br>1. $\mathcal{L}_{\text{total}} = (1 - w_{\text{fm}})\mathcal{L}_{\text{cv}} + w_{\text{fm}}\mathcal{L}_{\text{fm}} + w_{\text{tmd}}\mathcal{L}_{\text{tmd}}$，$w_{\text{fm}} \in [0.001, 0.005]$，`flow_shift=8.0`；<br>2. `w_snr = min(snr, 5.0) / clamp(snr, 1e-4)`，**严禁在 `bs=1/GPU` 时做 batch-mean 归一化**（否则会把 SNR 权重曲线直接除掉！）；<br>3. `compute_tmd_loss` 匹配相邻帧速度差 $\Delta_t v$（`mse_dt + 0.1*cos_loss`，权重 `0.25`） | 针对 H3 同向双调度，拆分为视频（`shift_v=12.0`）与音频（`shift_a=3.0`）**两条独立 min-SNR ($\gamma=5.0$, 无 batch-mean 归一化)** 曲线；引入音频梯度平衡系数 $\lambda_a \in [1.5, 3.0]$ 与 **`40 Hz` 音频潜变量 `TMD` 损失**；使用 `480p 39f` 离线预计算教师速度库（`< 20.5 GiB/GPU`） |
| **B. 权重衰减 + 无门控 STE 阈值震荡** | `weight_decay=0.01` 叠加无门控 STE，使 INT4 权重在量化区间边界来回跳变 | **两阶段门控训练**：<br>1. **Stage 1 `Gated Block-AP`**：逐块优化 `(d, m)`，严格执行 **`mse_after < mse_before` 回滚门控**（实测 `18–20/20` 块通过）；<br>2. **Stage 2 `E2E-QP`**：**彻底冻结整数 `qweight` 半字节**，仅微调连续 `(d, m)`、可选 SVD/可折叠分支与敏感 FP32/BF16 权重，强制 **`weight_decay = 0.0`** | Stage 1 叠加 `FraQAT`（`8→6→4.5→4` 分数比特退火）并执行**双模态门控**：仅当 `mse_vid_after < mse_vid_before` **且** `mse_aud_after <= 1.02 * mse_aud_before` 时接受该块更新；Stage 2 采用 **`QA-LoRA` 作用于 post-`FWHT-32` 激活 `H_32 x`**，训练后无损折叠入 `Q4_1` 零点 `m`（`+0.0 MB` 推理开销）；采用冻结 BF16 `FlatParameter` + 确定性 `qweight.detach()` 规避 FSDP `uint8` 打包陷阱 |
| **C. AdamW 抵消 `_LSQGradScaleFn`** | 传统 LSQ 反向梯度缩放因子 $g = 1/\sqrt{N \cdot Q_p}$ 同时乘以 AdamW 的一阶矩 $m_t$ 与二阶矩根 $\sqrt{v_t}$，比值 $m_t/\sqrt{v_t}$ 将其**代数抵消** | 放弃单一依赖反向缩放，在 `build_codesign_param_groups` 中对不同角色参数组显式设置**解耦学习率**（全组 `wd=0.0`）：<br>`q4_scale=1.5e-6`, `q4_w_min=3.0e-6` (`2×`), `q8_scale=3.75e-7` (`0.25×`), `svd_branch=2.5e-5`, `sensitive_fp32=8e-6` | 直接沿用解耦参数组学习率框架：`(q4_scale, q4_w_min, q8_scale, qa_lora, audio_heads_fp32)` 独立调速，全组锁定 `weight_decay = 0.0` |

此外，`videomodel` 在 `OpenVidHD`（`cleaning_rules.md`）中总结的数据卫生规范——**R1–R6 质量过滤、针对 `VBench-946` 的严格文本/片段零泄漏去重、`50%` 难样本（`H1..H5`）+ `50%` 常规样本防分布漂移课程、以及 `50%` 首句 + `50%` 全文提示词混合**——也应直接迁移到 MiniMax-H3 的评测基准去重与微调数据管线中。

### 2.4 嵌套轨迹网格、单基座多角色 `D-DMD` 与诚实 Pareto 前沿

1. **嵌套步数网格与无 CFG 蒸馏迁移**：
   - `videomodel` 通过 `precompute_teacher_trajectories_5gpu.py` 在 24 步网格（`flow_shift=8.0`）上离线缓存教师轨迹，使 `{3, 4, 6, 8}-NFE` 共享完全对齐的时间步节点，并将 `CFG=6.0` 烘焙入 `cfg=1.0` 学生以直接砍半推理 NFE。
   - **MiniMax-H3 关键差异**：官方 MiniMax-H3 本身已完成引导蒸馏（`cfg=1.0`，20 NFE 单流前向，详见 [Subagent A 提案](./research/subagent_a_proposals.md)），因此 **不存在 `2×` CFG 开销需要烘焙**，但必须把嵌套网格迁移至 H3 的 **20 步双调度时间轴（`shift_v=12.0, shift_a=3.0`）**：`4-NFE: [0, 5, 10, 15, 20]` 与 `8-NFE: [0, 2, 5, 7, 10, 12, 15, 17, 20]`。同时，由于 `videomodel` 中原本依赖的 CFG 差分项 $g_{\text{ca}}$ 消失，而 H3 的 `ADR`（音频消歧推理）基线仅 `27.4%`，`PROP-03` 创新性地以**跨模态对比音视频代理项** $g_{\text{av-ca}} = v_{\text{real}}(x_v, x_a, c) - v_{\text{real}}(x_v, \tilde{x}_a^{\text{shift}}, c)$ 替代 $g_{\text{ca}}$，在蒸馏阶段零推理成本地强化音画因果绑定。
2. **从 `1-Teacher-2-Role` 升级为 `Tri-Role` 单基座 LoRA 引擎（`< 20.8 GiB/GPU`）**：
   - 标准 `D-DMD` 需同时驻留「生成器 + 冻结教师 + 假分数评论家」三套模型（在 20.1B H3 上会瞬间撑爆 `5× 4090` 显存）。`videomodel` 证明了用**单一冻结主干 + 动态切换 LoRA 缩放系数（`s_real` vs `s_fake`，`r=16`，TTUR `5:1`）** 可将 `D-DMD` 压进 `21.3 GB/GPU`（含 `tau_DM in [0.02, 0.98]` 与 `tau_CA in [0.15, 0.85]` 切分、`real_anchor_weight=0.08` 及归一化代理梯度）。
   - 迁移到 H3 时扩展为 **`Tri-Role`（`LoRA_off` 教师 / `LoRA_student r=32` / `LoRA_critic r=16`）** 共享 FSDP `FULL_SHARD` 分片底座，实测显存账本控制在 **`~16.7–20.4 GiB/GPU`**（`480p 39f` 潜变量）；且必须将连续一致性 `rCM` 中的 `torch.func.jvp` 替换为 **2 点有限差分 `rCM`**（因为 `jvp` 在 PyTorch FSDP + FlashAttention-2/SageAttention 下会崩溃）。
3. **诚实的 `4-NFE` vs. `8-NFE` Pareto 权衡（拒绝单一指标遮蔽）**：
   - `videomodel` 在 `VBench-256`（`49f`）上的配对评测揭示了一个关键规律：
     - **`ours_ddmd_4nfe`**：拿下最高 `VBench Total = 81.41%`（超越 BF16 `80.28%` 与 MobileWan `79.24%`）和最低扭曲误差 `E_warp × 1e3 = 0.97`，但光流运动幅度 **`Flow5` 减半至 `4.74 px`**（BF16 为 `10.57 px`）；
     - **`ours_polish_8nfe`**：保留 **`92.5%` 教师运动幅度（`Flow5 = 9.77 px`）**，并在 `VB Sem (70.53%)`、`OpenVid-256 FVD@16f (577.9 < BF16 672.9)`、`KVD (2.86)` 与 `PickScore (21.191)` 上全面领先。
   - **MiniMax-H3 工程决策**：绝不用 `4-NFE` 的高 `VBench Total` 掩盖动态坍塌与音频瞬态抹平，必须同时发布 `{4-NFE 极速, 8-NFE 保真}` 双档位 Pareto（默认 `24 GB` 甜点档走 `8-NFE`），且**严禁在 `<= 6 NFE` 上叠加特征缓存（`Dual-Spectrum`/`EasyCache`）**。

### 2.5 2-Pass 流式注意力、`gpu_dispatcher.py` 与 `topvenue_metrics.py` 复用

1. **Exact `2-Pass` 线性注意力流式推理（`streaming_linear_attn.py`）**：
   - 在 `81f (5s)` 上，传统分块自回归（`Chunk-AR`）破坏双向时序一致性并产生严重边界接缝（`seam_spike = 2.745`）。`videomodel` 通过 Pass 1 跨块累积线性注意力全局状态 `S_total, K_sum`（20 层仅 **`19.31 MB`**），Pass 2 配合时间卷积 1 帧重叠光晕（halo）执行精确全局注意力，与非分块全序列达到 **`cos = 0.999955`**，相对 `Chunk-AR` 提升 **`+9.27` 至 `+9.98` VBench Total**、`E_warp` 降低 **`4–5×`**、接缝尖峰压至 **`1.024`**。
   - **H3 映射**：H3 原生主干是 Softmax $O(N^2)$ 全注意力，无法直接运行 `S_total` 累积；但这一 exact 2-pass 范式是未来 `Edge-H3 3B` 学生（Part B）实现 `5s -> 15s` `O(1)` 显存扩展的核心基石。
2. **`gpu_dispatcher.py` 自动化队列与防碰撞探针**：
   - `videomodel` 的 **`fcntl` 文件锁 JSON 队列（19-job DAG + 僵尸 PID 回收）** 与 **间隔 5 秒双重 `nvidia-smi` 轮询**，可直接改造为本项目的 `gpu_pool.py` v2。针对当前 `5× RTX 4090` 宿主存在外部不可见 PID 占卡（实测占用 `8.97–13.54 GiB`）的现实，`gpu_pool.py` 必须把判定标准从「`used < 1024 MiB`」升级为精确的 **`free_mib >= job_required_mib`**（如 `16 GB` 模拟档强制 `free_mib >= 16384`）并支持 `1+4 → 1+2 (PIX) → 1-GPU` 弹性降级。
3. **`topvenue_metrics.py` 顶会级统计评测框架**：
   - 持久化多 GPU 评测池（一次加载重型评测器、跨 sweep 缓存参考帧）与 **1000 次重采样配对 Bootstrap 95% CI + 配对 Wilcoxon 符号秩检验 + 配对 t 检验**，是识破伪提升（如否定 `SVD-r32`）的核心武器。
   - 在 MiniMax-H3 上，在保留原有 `VBench-16`、`I3D FVD`、无偏 `KVD`、`FID`、`PickScore-v1`、`SigLIP-SO400M`、`OWLv2` 与 `RAFT E_warp / Flow5` 的基础上，新增 **`VBench-2.0`（物理/人体）、`VABench`（音画 15 维）、`Synchformer`（AV-Sync ms）、`CLAP`、`FAD` 与 `ADR`（音频消歧）**。

---

## 3. Part B — `HexaReel` (`v1.8.1-universal`) 架构兼容性与设计护栏分析（非本机 NPU 执行）

> **⚠️ 范围声明（Architecture Compatibility & Design Analysis ONLY）**
> 本部分所有内容均基于 `HexaReel v1.8.1-universal`（`SM8850 v81` / `SM8750 v79` / `SM8250`）源码规律对 **MiniMax-H3 及未来蒸馏端侧学生（`Edge-H3`）** 进行架构级兼容性分析。**本服务器不具备高通 NPU 硬件，不在本机执行任何 QNN/HTP/Android APK 编译或实机基准**；在 `5× RTX 4090` 上仅可选运行 `< 10 分钟` 的 PyTorch FP16 溢出范围与对齐代理核验。

### 3.1 `3-Stage` 严格串行卸载与 `QNN-Static` vs. 动态 GGUF 教训

1. **`HexaReel` 三阶段生命周期与 `<= 9 GiB` 内存门槛**：
   - `HexaReel`（总磁盘 `3.308 GiB`）在 `keepDitLoaded=false` 下严格串行运行 Stage 1（`Gemma-2-2B Q4_K_M` `1.591 GiB`，硬门控 `cos >= 0.993` 保持 $\sqrt{2304}=48.0$ 尺度）→ Stage 2（`SANA-2B GGUF v2` `1.712–1.806 GiB`）→ Stage 3（`TAEW2.1` `18.79 MiB`），在 `LOW_RAM_THRESHOLD_BYTES = 9 GiB` 下自动降档防 OOM。
   - **对 H3 的双重启示**：
     - **近期（`16 GB` PC GPU）**：直接映射到 `PROP-06` 的三阶段 GPU 生命周期管理（Stage 1 `8B/4B MC-ARA` → 彻底 `del + empty_cache()` → Stage 2 `MA-W4A8` + `BlockSwap` → 彻底释放 → Stage 3 `AudioVAE FP32 + Tiled ViT3D VAE`），确保总峰值 `<= 15.2 GiB`。
     - **远期（`Edge-H3` NPU）**：未来在 Plan 2 H100 上蒸馏出的 `3B` 级 `Edge-H3`（`Q4_1+FWHT-32` `~1.95 GiB`）同样必须遵循三阶段严进严出，否则 `12 GB` 旗舰手机必定爆内存。
2. **为什么静态 NPU 编译（`QNN-Static`）会在 Video DiT 上溃败**：
   - `HexaReel` 实测证明，将 SANA-2B 编译为静态图会产生 **18 个 `EPContext` 分片**，触及高通 **`12–13` 上下文硬上限**、因各自持有激活缓冲导致工作区暴涨至 **`6.87–7.04 GiB`**、触发 `> 5D` 张量报错（`Error 3110`）、静默将逐通道量化降级为逐张量，并在 `RMSNorm` $x^2 > 65,504$ 时发生 FP16 溢出。
   - 相反，基于 `llama.cpp / GGML` 的**单文件动态图（`ggml_gallocr` 共享草稿内存）** 将工作区从 `2.02 GiB` 压低到 **`189 MiB @ 256p`**、**`645.8 MiB @ 480p 17f`**、**`718.5 MiB @ 49f 2-pass`**（`VmHWM = 1.68 GiB`），同时原生支持 `Q4_1`/`Q8_0` 与动态分辨率/帧数。因此，未来 `Edge-H3` 应直接以**动态 GGUF v2（`Contract H3-Edge-C1`）**为唯一端侧交付格式，避免走 `QNN-Static` 多分片路线。

### 3.2 `N % 32` 硬件对齐、FP16 `65,504` 溢出与 H3 专属数学陷阱

1. **HMX `N % 32` 填充对齐与 GPU `64/128` 模态打包的同构性**：
   - `HexaReel` 在 `sana_dit_engine.cpp`（L906–909, L1180–1183）中通过 `n_pad = ((N + 31) / 32) * 32 - N` 将线性注意力 `K, V` 序列长度填充到 `32` 的倍数（如 `7800 → 7808`、`1560 → 1568`），使矩阵乘命中 **`HTP_MM_KERNEL_HMX_F16_BATCHED`**，直接砍掉 **`-97.6%` `hvx-flat` 标量周期**，带来 **`5.10×` `MUL_MAT` 加速** 与 **`2.07×` 端到端提速（`6.52 s/NFE`）**。
   - **向 MiniMax-H3 GPU 核的迁移（`PROP-04`）**：`diffusers` 原生直接传入未对齐的 $N$（如 `33,100`），导致 50 层注意力与 GEMM 尾部出现部分 warp/CTA 碎片。`PROP-04` 将其升级为 **`64/128` 模态对齐打包 `[Text (pad→64) | Audio (pad→64) | Video (pad→128)]`**，不仅对齐 Tensor Core CTA，还把需要 `100%` 稠密高精度的音文 token 集中到连续头部区域。
2. **零成本 `deep_prescale = 1/64` 与 `Subagent B` 发现的 H3 两大 FP16 溢出陷阱**：
   - `HexaReel` 发现 Hexagon HMX 以 FP16 累加，在深层（`block_idx >= 12`）极易超过 `65,504` 溢出为 `NaN`；其零开销解法是离线将 `1/64` 静态乘入 `b.attn1_out`、`b.ff_conv_pt`、`ff_conv_temp_w` 与 `b.attn2_q`（及 `1/8` 乘入 `cap_l2_w`，并关闭 `HEXAREEL_F16_CROSS_ATTN=0`）。
   - **⚠️ 面向 MiniMax-H3 的两项关键架构修正（`Subagent B` 审计捕获）**：
     1. **AdaLN `shift`（$\beta$）残差尺度不变性破坏**：在 SANA 的部分无偏置或特定调制路径外，**MiniMax-H3 每个 Block 均通过 AdaLN 向残差流注入 `shift`（$\beta$）**：
        $$h_{\ell+1} = h_\ell + g_\ell \odot \mathcal{F}_\ell\big(\text{Norm}(h_\ell) \odot (1 + \gamma_\ell) + \beta_\ell\big)$$
        如果像 `HexaReel` 那样**仅对线性层权重乘以 `1/64`**，而不按同比例缩放 `adaln_proj` 输出的 `shift` $\beta_\ell$（或在激活端/输出端保持缩放配对），就会**破坏残差比例等价性并引发数值漂移**！因此在 H3 上实施 `deep_prescale` 必须同步重缩放 `norm` 后偏置项及 `adaln_proj` 的 $(\gamma_\ell, \beta_\ell, g_\ell)$ 耦合系数，并通过 1× RTX 4090 代理脚本验证 FP32 输出相对 L2 误差 `< 1e-4`。
     2. **`Audio VAE` `SnakeBeta` 指数爆炸**：MiniMax-H3 的 BigVGAN 音频解码器使用 `SnakeBeta` 激活：
        $$f(x) = x + \frac{1}{\exp(\beta) + 10^{-9}} \sin^2\big(\exp(\alpha)\cdot x\big)$$
        其中 $\exp(\alpha)$ 与 $1/\exp(\beta)$ 在 FP16 动态范围（最大 `65,504`）下极易上溢或下溢失真。因此 **PC 端 `Audio VAE` 必须强制 `FP32`**；而未来 `Edge-H3` NPU 方案则必须将 `SnakeBeta` 替换为有界 $\alpha$ 激活（或将该 `< 0.15 GiB` 音频解码放到 ARMv9 CPU `FP32` 执行）。

### 3.3 `TAEW2.1` `O(1)` 帧流式解码 vs. H3 `4.85 GiB` 36 层 ViT3D

| 对比维度 | `HexaReel` (`TAEW2.1`) | MiniMax-H3 官方 `Visual VAE` | 面向 PC 与未来端侧的演进路线 |
|---|---|---|---|
| **结构与体积** | **`18.79 MiB` FP16**，**`0` 个 `Conv3d`**，`7/16` 稀疏 Winograd + strip-fused `L20+22` + `fp16 fmla` | **36 层非因果 `ViT3D`**，权重 **`4.85 GiB` FP16**（`9.70 GiB` FP32） | `ViT3D` 是 H3 成为 `16 GB` PC 隐形 OOM 杀手的根源（非 `1–2 GB` 轻量 CNN） |
| **时序扩展内存** | **严格 $O(1)$ 流式**：`49f → 81f` 内存增长 **`0 MiB`**，保真度 **`58.75–71.83 dB` PSNR** | 全序列非因果注意力与 3D 块激活随帧数线性/超线性膨胀 | **Plan 1（PC）**：强制启用 **`256×256` 空间分块 + `17f` 时序分块**（`PROP-06`），`480p` 可选验证 `DWD` 像素头 PoC<br>**Plan 2（H100）**：训练 `768p` `Visual-DWD` 旁路头，或面向 `Edge-H3` 蒸馏 **`0-Conv3d` `TAE-H3`（`~30–45 MiB`）** |

### 3.4 GGUF v2 元数据契约、移动端微架构与遥测规范

1. **自描述 GGUF v2 元数据契约（`Contract C1` → `Contract H3-C1` / `Contract H3-Edge-C1`）**：
   - 借鉴 `HexaReel` `export_sana_gguf_v2.py` 将 `sana.{turbo_steps, flow_shift, guidance_free, scheduler_type, use_fwht, fwht_block_size, svd_rank, has_act_inv_scale}` 写入模型头部的实践，MiniMax-H3 的统一加载器（`PROP-05` `checkpoint_io.py`）与未来端侧 GGUF 导出必须显式封装：**`h3.shift_video=12.0`、`h3.shift_audio=3.0`、`h3.frame_align_rule="17k+5"`、`h3.audio_fps=40`、`h3.fwht_block_size=32`、`h3.adaln_mode`（`msvd_r64` 或 `t_table`）**，从源头杜绝帧率/音频对齐偏差（`167 ms` 音画漂移）和调度错配。
2. **Hexagon VTCM / LPDDR5X / Vulkan 1.1 与真实内存遥测红线**：
   - 若未来 `Edge-H3` 进入端侧实机阶段，应直接沿用 `HexaReel` 的硬件优化清单：4 KiB LPDDR5X 页突发重排（`conv_dw_3x3` `14.84×` 提速至 `37.3 GB/s`）、Hexagon v81 `8× HVX` 的 `c_vecs -= 2` VTCM 约束、`HTP0` 常驻钉扎（`CPU=0`）、Adreno Vulkan 1.1 **`<= 256 MiB` 缓冲分块** + `64×64` SSA GEMM（避开 2s KGSL 看门狗）+ 寄存器内 `subgroupShuffleXor` `FWHT-32`。
   - **遥测防欺骗规则**：Android `PSS` 会漏统计 NPU/GPU 的 `ION/DMA-BUF` 内存，端侧基准必须以 `/proc/meminfo` `MemAvailable` 差值为准，并在**相同起始 SoC 温度下执行 ABBA 交替测试 + Wi-Fi ADB 脱离 USB 充电**。

---

## 4. 可交付物边界与本机 1× RTX 4090 代理核验清单

为保证严格遵守项目分工与硬件事实边界：
1. **在 Plan 1（本机 `5× RTX 4090`）直接进入 `iterate optimize` 优化队列（Rounds 0–5）的资产**：全部源自 **Part A（`videomodel`）** 与 **Part B 的 PC 生命周期思想**——即 `checkpoint_io.py` + `gpu_pool.py` v2（R0）、`MA-INT8/W4A8` + `AP-VEDA-Sage` + `Dual-Spectrum` 逐层 K/V（R1）、官方 Turbo 4/8 步基准（R2）、`8B MC-ARA`（R3）、条件触发 `DF-QALoRA`（R4）与条件触发 `Tri-Role D-DMD`（R5）。
2. **仅限于设计归档与 `< 10 分钟` 单卡代理核验的资产**：Part B 的端侧 NPU 规范将整理为独立设计蓝图 `docs/edge_h3_npu_blueprint.md`（未来交付物，非本轮创建）；本机上仅可运行一个只读代理脚本（如 `scripts/audit_h3_fp16_range_and_alignment.py`），在 **1× RTX 4090** 上验证（i）H3 DiT 与 `AudioVAE SnakeBeta` 哪些层激活平方 `x^2` 触及 `65,504`，（ii）含 AdaLN `(scale, shift, gate)` 配对缩放的 `deep_prescale` 在 FP32 下相对 L2 误差 `< 1e-4`，以及（iii）通道 `mod 32 / 128` 账本。任何跨架构 `20.1B → 3B Edge-H3` 蒸馏均推迟至 Plan 2 H100 集群决策阶段再行立项。
