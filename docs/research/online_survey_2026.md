# MiniMax-H3 (Hailuo 3.0) 在线文献与开源生态深度调研报告

> 本报告属于 `minimax-h3-foundry` 调研档案，构建于 [02. 竞品模型对比与评测基准](../02_model_comparison_and_benchmarks.md) 与 [03. 核心论文与开源生态项目](../03_papers_and_ecosystem_projects.md) 之上，结合 [01. MiniMax-H3 架构深度拆解与算力测算](../01_minimax_h3_architecture_and_compute.md) 进行源码级口径对齐，并通过在线检索系统核验并扩展了截至 2026 年底的论文标题、arXiv ID、开源仓库、ModelScope / `hf-mirror.com` 国内可用性与关键量化指标，覆盖五大方向：**官方架构与生态、步数蒸馏与无解码器加速、视频 DiT 量化与 QAT、注意力/缓存加速、横向竞品与评测基准**。
>
> **下游方案与工程评审索引**：[Subagent A 技术提案集 (`PROP-01`–`PROP-07`)](./subagent_a_proposals.md) | [Subagent B 可行性与工程门禁报告](./subagent_b_feasibility.md)

---

## 1. MiniMax-H3 官方架构、核心组件与部署生态核验

### 1.1 核心架构与参数拆分
* **`MiniMaxAI/MiniMax-H3`（Omni-DiT 主干）**：总参数量 **33.1B** 稠密（50 层 DiT Block），采用单流打包序列（Packed Sequence）同时联合建模文本条件、多模态参考 Token、音频潜变量与视频潜变量，配合 MM-RoPE 与 Dual-Flow 音画同步。
* **条件模式双分支（`FL2VA` vs. `Ref2VA`）**：
  * **`FL2VA`**（First/Last-Frame to Video-Audio）：面向 T2VA、I2VA 及首尾帧插值，原生画质与音频纯净度更高。
  * **`Ref2VA`**（Reference-to-Video-Audio）：支持最多 **9 图 + 3 视频 + 3 音频** 全模态参考（角色 ID、音色克隆、动作/风格控制）。社区已探索将 `FL2VA` 与 `Ref2VA` 的特定层（如 `AdaLN` 投影层）混合替换以兼顾画质与多参考一致性。
* **文本与多模态编码器（`Qwen3-VL-32B`）**：截断保留前 50 层，丢弃第 51–63 层及 LM Head，仅提取 **`hidden_states[50]`** 送入 DiT 条件空间（5120 维）。
* **视觉 VAE（`H3-VisualVAE`）**：因果 3D CNN 编码器 + **36 层重型 ViT3D 解码器**（`diffusers 0.43.0` 实测为非因果 ViT3D，详见 [1.3 节](#13-diffusers-0430-源码实测核验与口径对齐)），压缩比 **`f16t4d24`**（16× 空间、4× 时间、24 通道），支持 `768p` 原生输出（4–15s @ 24fps）及基于上下文重生成的 **`H3-Regenerate-2K`** 2K 超分。
* **音频 VAE（`H3-AudioVAE`）**：DAC 谱系编码器 + BigVGAN 解码器架构，独立处理左右声道输出 **32 kHz 原生立体声**，潜空间帧率为 **40 Hz**。
* **同源衍生与周边论文**：
  * **`MiniMaxAI/MiniMax-H3-Image`**：去掉音频层的同源文生图/多参考编辑模型（支持高分辨率与 6 步蒸馏采样）。
  * **`H3-World`**（*H3-World: Turning Language Understanding into World Control*, **`arXiv:2609.01560`**）：仅微调 **0.199%** LoRA 参数将 33B H3 转化为语言可控交互式世界模型。
  * **`Sol-H3`**（*Sol-H3: Recursive Self-Improvement for MiniMax-H3 Inference Acceleration on Sol-Engine across Cloud and Edge*, **`arXiv:2609.35110`**）：两阶段跨分辨率调度 + 潜空间到潜空间映射绕过 VAE 解码-重编码瓶颈，实现最高 **30×** 加速。

### 1.2 社区剪枝、轻量化编码器与国内镜像生态
| 优化方向 / 仓库 | 核心机制与实测效果 | HF / 国内镜像可用性 |
|---|---|---|
| **AdaLN 低秩剪枝**（`AdaLN-pruned` / `multimodalart/MiniMax-H3-Pruned`） | 50 层 `adaln_proj.linear`（如 `Linear(2688→96768)`）占 33.1B DiT 的 **~40%（~13B）**。因所有 AdaLN 仅读取同一标量时间步嵌入 `silu(time_embedder(t))`（1D 低秩流形），将其投影/替换为查找表 LUT 后可将 DiT 压至 **~19.3B–20B**，数值误差趋近于零且 **100% 兼容原有 LoRA**。 | `Comfy-Org/MiniMax-H3`（HF & **ModelScope 已同步**）直接提供剪枝单文件权重 |
| **`SearchingMan/MiniMax-H3-Text-Encoders`** | 将裁剪后的 32B 编码器替换为 **8B 恢复版 Qwen3-VL + ARA（自适应表示对齐）适配权重**，即插即用导入 ComfyUI，免去手动拼接 ARA 节点。 | Hugging Face（可通过 `hf-mirror.com` 直连） |
| **`ClipProj-MiniMax-H3`**（`NicoLab28` / `ComfyUI-ClipProj`） | 利用共享分词器空间的位置对齐性，通过岭回归校准逐位置线性/MLP 投影矩阵（`conditioning_adapter.safetensors`），用 **Qwen3-VL-4B / 8B** 替代 32B，编码器显存从 **~15.7–16 GB（32B INT8）降至 ~4.5–6 GB**。 | Hugging Face（可通过 `hf-mirror.com` 直连） |
| **`Comfy-Org/MiniMax-H3` & `-Image`** | 提供打包拆分 safetensors（BF16 / FP8 / **AdaLN-pruned `INT8-ConvRot`**）及官方 T2V/I2V/Ref2V 工作流，配合 ComfyUI Dynamic VRAM 实现 16–24 GB 单卡落地。 | **ModelScope 已同步** + HF |
| **`unsloth/MiniMax-H3-GGUF` & `-Image-GGUF`** | 提供 `Q2_K` 至 `Q8_0` 全系列 GGUF 及 FP8 权重，支持低显存消费级本地推理与短片段 LoRA 微调。 | HF（可通过 `hf-mirror.com` 直连） |
| **`DiffSynth-Studio` & `MiniMax-H3-NF4`** | 集成 H3 推理与 `bitsandbytes` NF4/FP8/INT8 量化管理。 | **ModelScope 托管 `MiniMax-H3-NF4` 与 `MiniMax-H3-Image-PE`** |
| **四大推理/服务引擎** | ① **ComfyUI**（Dynamic VRAM + Comfy-Kitchen INT8 注意力）；② **LightX2V**（`ModelTC`，集成蒸馏/量化/卸载/并行）；③ **vLLM-Omni**（单实例化编码器与双 DiT `FL2VA`/`Ref2VA` 调度、Cache-DiT、`/v1/videos`、TP/PP）；④ **SGLang-Diffusion**（LMSYS Day-0 支持、TP + Ulysses 序列并行、Cache-DiT 20%–165% 提速）。 | GitHub 开源 + PyPI 清华源安装 |

### 1.3 `diffusers 0.43.0` 源码实测核验与口径对齐
结合本地 `diffusers 0.43.0`（`transformer_minimax_h3.py`、`modular_pipeline.py`、`denoise.py`、`encoders.py`、`autoencoder_kl_minimax_h3.py`、`autoencoder_kl_minimax_h3_audio.py`）与 [01. MiniMax-H3 架构深度拆解与算力测算](../01_minimax_h3_architecture_and_compute.md) 的源码审计，以下关键细节需在调研与实验设计中严格遵循（完整工程账本见 [`subagent_a_proposals.md` 第 0 节](./subagent_a_proposals.md#0-verified-minimax-h3-architectural-ground-truth-ledger-code-audited-constraints)）：
* **引导蒸馏单路去噪（`20 NFEs`，非 `40 NFEs`）**：`MiniMaxH3LoopDenoiser` 每步仅执行 **1 次前向传播**（无 negative prompt 与 CFG guider 翻倍开销）；`768p 5s`（`1280×704`）对齐后 `124` 帧（`37` 视频潜帧 + `207 × 2 = 414` 立体声音频 Token，总序列 $N \approx 33,100$），单步约 `2.902 PFLOPs`（注意力占 `54.1%`），20 步共 `58.04 PFLOPs`。
* **编码器截断下限（`num_hidden_layers >= 51`）**：`encoders.py:63-70` 显式读取归一化前的 `hidden_states[50]`，因此截断 `Qwen3-VL-32B` 时**必须保留至少 51 层**（`0..50`），仅保留 50 层会触发索引越界或维度语义错位。
* **36 层非因果 ViT3D Visual VAE（`4.85 GiB` FP16）**：`AutoencoderKLMiniMaxH3` 实为 **36 层非因果 ViT3D**，权重本身即占 **`4.85 GiB`（FP16）/ `9.70 GiB`（FP32）**（显著高于早期 `1–2 GB` 轻量 CNN 估算），默认启用 `256×256` 空间分块（tiling）以压制 16 GB/24 GB 显存峰值。
* **Audio VAE FP32 与帧长对齐约束**：`AutoencoderKLMiniMaxH3Audio`（`0.564 GiB` FP32）内含 BigVGAN `SnakeBeta`，极易在 FP16 下溢出（`65,504` 上限），必须保持 FP32；同时必须严格在 `align_num_frames(f, 17, 5)` 之后调用 `audio_latent_num_frames(...)`（如 `5s@24fps` 对齐至 `124f → 207` 音频潜帧），直接按 `seconds * 40` 计算会引入 **`167 ms` 音画漂移**。
* **`Comfy-Org` 检查点兼容性边界**：`Comfy-Org` 剪枝权重使用离散 `adaln_t_table` 与 `.comfy_quant` 元数据替换 `time_embedder`，`diffusers 0.43.0` 的 `single_file_utils.py:4327` 会显式拒绝此类检查点，需通过统一加载桥接层兼容（详见 [`subagent_b_feasibility.md`](./subagent_b_feasibility.md)）。

---

## 2. 步数蒸馏与无解码器（Decoder-Bypass）加速

| 方法 / 仓库 | 论文 / 机构 / arXiv | 核心机理与创新 | 关键实测指标与镜像可用性 |
|---|---|---|---|
| **`ModelTC/Minimax-H3-Turbo`** | ModelTC（LightX2V 官方维护） | 面向 H3 T2VA / I2VA / Ref2VA 的少步蒸馏 LoRA | 将 20–32 步采样压至 **4–8 步**；可在 HF / `hf-mirror.com` 获取 |
| **`pi-H3`**（`Lakonik/pi-H3`） | **pi-Flow**: *Policy-Based Few-Step Generation via Imitation Distillation* (`arXiv:2510.14974`, ICLR, Stanford/Adobe)<br>**DWD**: *Decoding Without a Decoder: Direct Pixel Prediction from Diffusion Transformers* (`arXiv:2611.22287`, Stanford/Luma AI/Caltech) | **pi-Flow v2（2–4 步策略模仿蒸馏）+ DWD（最后一步线性像素预测头直接出像素）**，彻底绕开 36 层 H3-VisualVAE 解码器的显存尖峰与延迟；v1.5 增强了 I2V 一致性。 | DWD 在 Wan-2.1 上将时序扭曲误差（warping error）降低 **23%**；`pi-H3` 实现最高 **10×** 加速（配合 4B 编码器在 **16 GB RTX 5070 Ti** 上将 5s 视频压至 **46–48 s**）。**ModelScope 已有 `Lakonik/pi-H3` 镜像**。 |
| **`FastH3`**（`FastVideo/FastH3-Omni-Comfy`） | **VSA**: *VSA: Faster Video Diffusion with Trainable Sparse Attention* (`arXiv:2505.13389`, UCSD / FastVideo + Nuva Lab) | **4–8 步稀疏蒸馏**（含 Ref2VA Omni 变体）：保持文本与音频 Token 全稠密，对视频-视频注意力应用粗到细块路由稀疏化（VSA-H3）。 | 最高 **14×** 加速（Blackwell/H100/RTX），5–14s 立体声视频秒级/十秒级生成。**ModelScope 托管 `FastVideo-FastH3`**。 |
| **`TaoMate-H3`**（`TaoLiveAIGC/TaoMate-H3`） | 阿里淘宝直播 AIGC 团队 | **3 步激进 LoRA** + 锚点引导持久记忆（Anchor-Guided Persistent Memory），专为长程流式分块（chunkwise）音视频生成设计。 | 低延迟连续流式输出；作为 standalone 首遍生成易损伤剧烈运动与人声，更适合作为高分辨率精修/流式通道。**ModelScope 托管 `TaoMate-H3` / `TaoMate-H3-FL2VA` / `Taomate-F1`**。 |
| **`TurboDiffusion`** | *TurboDiffusion: Accelerating Video Diffusion Models by 100-200 Times* (`arXiv:2512.16093`, 清华 TSAIL + 生数科技) | **rCM**（分数正则化连续时间一致性蒸馏）+ **SLA**（可训练稀疏线性注意）+ **SageAttention2++** + **块级 W8A8 INT8 量化** 四合一全栈协同。 | 单张 **RTX 5090** 上对 Wan2.1/2.2 实现 **100×–200×** 端到端加速（数十分钟压至数秒），是当前视频 DiT 加速最高范式模板。 |
| **`DMD2`** | *Improved Distribution Matching Distillation for Fast Image Synthesis* (`arXiv:2405.14867`, MIT/Adobe) | 双时间尺度更新 + GAN 损失，移除昂贵回归损失实现 1–4 步无 CFG 蒸馏。 | 支撑单步/少步高保真生成，为后续视频蒸馏奠基。 |
| **`CausVid`** | *From Slow Bidirectional to Fast Causal Video Generators* (`arXiv:2412.07772`) | 将 DMD 扩展至视频，将双向 DiT 转为 **4 步因果自回归流式生成器**。 | 50 步双向模型压缩为 4 步实时交互流式生成。 |
| **`Self-Forcing`** | *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion* (`arXiv:2506.08009`, NeurIPS) | 训练期利用 KV Cache 在模型**自身自回归滚动生成**的历史上训练，消除 Teacher-Forcing 曝光偏差。 | 支撑稳定长时长、低漂移的实时流式视频生成。 |

---

## 3. 视频 DiT 量化与量化感知训练（QAT）专项梳理

### 3.1 PTQ、旋转平滑与低秩协同（W8A8 / W6A8 / W4A8 / W4A4 / NVFP4）
| 方法 | 论文标题与 arXiv ID | 核心机理 | 关键实测指标与对 H3 的启示 |
|---|---|---|---|
| **SVDQuant & Nunchaku** | *SVDQuant: Absorbing Outliers by Low-Rank Components for 4-Bit Diffusion Models* (`arXiv:2411.05007`, **ICLR 2025 Spotlight**, MIT Han Lab) | **16-bit Rank-32 SVD 低秩分支**吸收激活离群值，主干压至 **W4A4**；`Nunchaku` CUDA 融合核消除低秩访存开销。 | FLUX.1-dev (12B) 显存降 **3.5×–3.6×**；相比 W4A16 提速 **~3.0×**；在 16 GB 卡免卸载比 offloaded BF16 提速 **8.7×**。 |
| **ViDiT-Q** | *ViDiT-Q: Efficient and Accurate Quantization of Diffusion Transformers for Image and Video Generation* (`arXiv:2406.02540`, **ICLR 2025**, 清华/微软/无问芯穹) | 面向视频时空通道离群值与跨步漂移，提出动态 Token 分组 + 静动态通道平衡 + 指标解耦混合精度（`ViDiT-Q-MP`）。 | **W8A8 无损**；**W4A8 画质退化极微**；内存减 **2.0×–2.5×**；定制 CUDA 核端到端提速 **1.4×–1.7×**。 |
| **Q-DiT** | *Q-DiT: Accurate Post-Training Quantization for Diffusion Transformers* (`arXiv:2406.17343`, **CVPR 2025**, 清华) | 基于进化搜索（以 FID/FVD 为导向）自动分配输入通道分组粒度 + 样本级动态激活量化。 | ImageNet DiT-XL/2：**W6A8** 达 FID **12.21** / IS **117.75**；**W4A8** 达 FID **15.76** / IS **98.78**（避免常规 PTQ 崩溃）。 |
| **QuaRot / SpinQuant** | *QuaRot* (`arXiv:2404.00456`, NeurIPS 2024)<br>*SpinQuant* (`arXiv:2405.16406`, ICLR 2025) | 通过 **FWHT（快速沃尔什-阿达玛变换）** 或可学习正交旋转矩阵消除离群值，实现 W4A4KV4。 | LLM 旋转先驱；但全局 FWHT 在大维数 DiT 上具 $O(K^2)/O(K\log K)$ 开销且与 AdaLN 时间步调制不匹配。 |
| **ConvRot** | *ConvRot: Rotation-Based Plug-and-Play 4-bit Quantization for Diffusion Transformers* (`arXiv:2512.03673`, 华为/清华) | 针对 DiT 的**免训练、即插即用分组正则 Hadamard 旋转**，利用 GPU 原生类卷积矩阵乘（GEMM）高效执行，局部化抑制离群值。 | 直接赋能 H3 社区 **`INT8-ConvRot`**（误差 **<1%**，剪枝后 ~21 GB 驻留 24 GB RTX 4090）与 **`INT4-ConvRot` / `W4A8`**（~11.6 GB 适配 16 GB RTX 5070 Ti）。 |
| **DiRotQ** | *DiRotQ: Rotation-Aware Quantization for 4-bit Diffusion Transformers* (`arXiv:2605.16732`) | 基于 **PCA 旋转** 将主方差子空间保护于高精度，其余映射至 **INT W4A4 / NVFP4**。 | PixArt (MJHQ-30K) W4A4 达 FID **15.9** / PSNR **19.1 dB**（优于 SVDQuant 的 18.9 / 17.6 dB）；FLUX.1-dev 在 RTX 4090 省显存 **2.1×**、提速 **2.3×**；Blackwell NVFP4 提速 **2.0×**。 |
| **6Bit-Diffusion** | *6Bit-Diffusion: Inference-Time Mixed-Precision Quantization for Video Diffusion Models* (`arXiv:2603.18742`) | 利用输入输出差值预测器在推理期于 **NVFP4 与 INT8/INT16** 间动态路由，并结合 **Temporal Delta Cache (TDC)**。 | 端到端加速 **1.92×**，显存降低 **3.32×**，特别契合 H3 长序列多步动态精度需求。 |
| **JetDiffusion** | *JetDiffusion: Pushing the Speed Limits of Video Generation with NVFP4 Sparse Attention* (`arXiv:2611.33268`) | **NVFP4 线性量化** + 90% 稀疏度 **VSQA（Video Sparse Quantized Attention）** + 步数蒸馏 + 连续批处理调度。 | VSQA 注意力提速 **8–29×**；Wan2.1-14B 在 RTX 5090 实现最高 **273×** 端到端提速（720p 压至 **11.64 s**）。 |

### 3.2 QAT 与 LoRA-Aware QAT（面向极低比特 DiT 与音视频保真）
在 `W4A8 / W4A4 / NVFP4` 甚至更低比特下，纯 PTQ 在 **Audio VAE 同步（微秒级音画偏移）** 与 **人类手部/物理细节（VBench-2.0）** 上容易出现不可逆退化，需引入轻量 QAT 或 LoRA-Aware QAT：
1. **EfficientQAT**（*EfficientQAT: Efficient Quantization-Aware Training for Large Language Models*, `arXiv:2407.11062`）：提出 **Block-AP（逐块全参量化训练）+ E2E-QP（端到端量化参数微调）** 两阶段范式，大幅降低 7B–70B 模型 INT2/INT4 QAT 的显存与时间成本——可直接迁移至 `Qwen3-VL-32B`（截断 51 层）编码器与 50 层 H3 DiT 的逐块低比特恢复。
2. **BitDistill / BitDistiller**（*BitNet Distillation*, `arXiv:2510.13998`, Microsoft；先驱 *BitDistiller*, `arXiv:2402.10631`）：结合 **SubLN**、多头注意力蒸馏（MiniLM 风格）与连续预热将全精度模型蒸馏至 1.58-bit（三值 `{-1, 0, 1}`）或 sub-4-bit，为极低比特文本条件器压缩提供方法论参考。
3. **QA-LoRA**（*QA-LoRA: Quantization-Aware Low-Rank Adaptation of Large Language Models*, `arXiv:2309.14717`）：将分组量化与低秩适配耦合，使 LoRA 权重在微调后可**无损合并进 INT4 量化权重**（消除 Nunchaku 之外的运行时反量化分支开销）。
4. **EfficientDM（QALoRA for Diffusion）**（*EfficientDM: Efficient Quantization-Aware Fine-Tuning of Low-Bit Diffusion Models*, `arXiv:2310.03270`）：专为扩散模型设计的**无数据 QAT 框架**，通过可合并的 **QALoRA** 与尺度感知优化，在不需大量真实训练数据的前提下修复低比特扩散模型的生成退化。
5. **FraQAT**（*FraQAT: Quantization Aware Training with Fractional bits*, `arXiv:2510.14823`）：面向现代 DiT（SD3.5-Medium、Sana、PixArt-$\Sigma$、FLUX.1-schnell）的**分数比特 QAT（W4A8）**，通过渐进式分数比特过渡抑制量化震荡，FID 较标准 QAT 降低 **4%–7%**（较前代基线降 **16%**），并已在高通骁龙 8 Elite NPU 端侧验证。
6. **SLA2-QAT**（`arXiv:2602.12675`）：将 QAT 直接嵌入可训练稀疏-线性注意力路由器与权重中，使低比特注意力与低比特线性层协同适配。

---

## 4. 低比特/稀疏注意力与免训练特征缓存

### 4.1 注意力加速核与稀疏模式
| 方法 | 论文标题与 arXiv ID | 核心机理 | 关键实测收益与 H3 适配定位 |
|---|---|---|---|
| **SageAttention2 / 2++** | *SageAttention2* (`arXiv:2411.10958`, ICML 2025)<br>*SageAttention2++* (`arXiv:2505.21136`, 清华 TSAIL) | 离群值平滑 + 线程/Warp 级 **INT4 QK + FP8 PV** 量化注意力。 | **Ada 架构（RTX 4090）最优主力核**；在 H3 RTX 5090 基线上也可将 5s 生成从 ~75s 压至 ~50s。 |
| **SageAttention3** | *SageAttention3* (`arXiv:2505.11594`, 清华 TSAIL) | 面向 **Blackwell 架构（RTX 5090 / 5070 Ti）** 的 **Microscaling FP4 注意力** + 8-bit 训练支持。 | Blackwell 上实现 **3×–5× 注意力核提速**，50 系卡部署 H3 必装。 |
| **SpargeAttn / SpargeAttn2** | *SpargeAttn* (`arXiv:2502.18137`, ICML 2025)<br>*SpargeAttention2* (`arXiv:2602.13515`) | 免训练两阶段在线过滤稀疏+量化注意力；v2 引入 **混合 Top-k + Top-p 掩码 + 蒸馏微调**。 | 无需重训即削减 3D 视频注意力 $O(N^2)$ 计算量。 |
| **VEDA** | *Veda: Scalable Video Diffusion via Distilled Sparse Attention* (`arXiv:2605.30325`, 字节/港大/中科大) | 将 Tile 选择建模为显式重构问题，采用**轻量蒸馏 FP8 预测器**；**文本/音频 Token 保持全稠密、仅对视觉 Tile 稀疏计算**。 | **原生面向 MiniMax-H3** 验证：免训练切换零改权重/种子提速 **~25%**；蒸馏稀疏版端到端提速 **3×–5×+** 且不损伤音画同步。 |
| **Spark-H3** | *Spark-H3: Adaptive Block Sparse Attention for Video Diffusion Models* (`arXiv:2611.24256`) | 针对 H3 定制的**免训练自适应块稀疏注意力**，专门优化消费级/专业级 RTX 40/50 系显卡。 | 显著降低长视频（10–15s）显存占用与注意力延迟。 |
| **Radial Attention** | *Radial Attention: $O(n \log n)$ Sparse Attention with Energy Decay for Long Video Generation* (`arXiv:2506.19852`, MIT Han Lab) | 利用视频时空注意力的**径向能量衰减规律**构造 $O(n \log n)$ 静态稀疏掩码 + LoRA 上下文扩展。 | 面向 H3 **15s 超长视频**长程上下文扩展的理想静态掩码基线。 |
| **SLA / SLA2** | *SLA* (`arXiv:2509.24006`)<br>*SLA2* (`arXiv:2602.12675`, 清华 TSAIL) | 将注意力权重分解为关键（精确稀疏）、边缘（$O(N)$ 线性）与可忽略三类；SLA2 增加**可学习路由器 + QAT**。 | TurboDiffusion 核心引擎组件，极低微调成本大幅消解 3D 全注意力瓶颈。 |

### 4.2 特征缓存与轨迹预测（Feature Caching & Forecasting）
| 方法 | 论文标题与 arXiv ID | 核心机理 | 实测提速与叠加特性 |
|---|---|---|---|
| **TeaCache** | *Timestep Embedding Tells: It's Time to Cache for Video Diffusion Model* (`arXiv:2411.19108`, **CVPR 2025**, 阿里) | 利用时间步调制输入变化与输出残差的相关性，通过多项式拟合阈值跳步。 | 典型 **~4×** 加速基线；缺点是需针对每个新模型重新标定多项式系数。 |
| **TaylorSeer** | *From Reusing to Forecasting* (`arXiv:2503.06923`, **ICCV 2025**)<br>*Confidence-Gated Taylor* (`arXiv:2508.02240`) | 从特征复用升级为 **泰勒级数外推预测**，续作采用块级预测 + 置信度门控回退。 | 最高 **~5×** 加速，长跨度跳步下运动连贯性优于直接特征复用。 |
| **MagCache** | *MagCache: Fast Video Generation with Magnitude-Aware Cache* (`arXiv:2506.09045`, **NeurIPS 2025**) | 发现跨步残差幅值比单调递减规律，**仅需 1 条校准样本**即可完成自适应误差建模与跳步。 | **2×–3×** 加速，极易迁移至 H3。 |
| **EasyCache** | *Less is Enough: Training-Free Video Diffusion Acceleration via Runtime-Adaptive Caching* (`arXiv:2507.02860`, 华科/旷视/港大) | 运行时动态检测变换率局部稳定相位，**零离线校准、免调参**。 | 通用视频模型 **2.1×–3.3×**；在 H3 RTX 5090 上叠加 SageAttn+Spectrum 可额外压缩至 **~30 s**（基线 ~75 s）。 |
| **Spectrum** | *Adaptive Spectral Feature Forecasting for Diffusion Sampling Acceleration* (`arXiv:2603.01623`, Stanford/字节) | 将潜特征视为时间函数，通过**切比雪夫多项式（Chebyshev）+ 岭回归**进行有界全局频谱外推预测。 | FLUX.1 / Wan2.1 提速 **~4.8×**；在 H3 RTX 5090 上叠加 SageAttn 将耗时从 ~50 s 降至 **~40 s**。*(注：所有缓存方法在 4 步 Turbo/pi-H3 下步数过少，通常不建议再叠加。)* |

---

## 5. 2025–2026 横向竞品与评测基准补充核验

### 5.1 开源竞品最新参数与技术细节核验
| 模型 | 核心论文 / arXiv ID | 架构与最新核验细节 | 与 MiniMax-H3 的关键差异 |
|---|---|---|---|
| **LTX-2 / 2.3 / 2.5** | *LTX-2: Efficient Joint Audio-Visual Foundation Model* (`arXiv:2601.03233`, Lightricks) | **LTX-2**：非对称双流 DiT（**14B 视频流 + 5B 音频流**）；**LTX-2.5** 扩展至 **~22B** 主干 + Gemma 文本编码器（~12B），支持原生 **4K @ 50fps**、IC-LoRA 参考控制与 8 步极速生成。 | 消费级实时交互与高帧率 4K 占优（RTX 5090 32GB 甜点）；H3 在 **32B Qwen3-VL 中文/复杂语义、Ref2VA（9图3视频3音频）多参考统一流** 上更具上限。 |
| **Wan 2.2** | 基于 *Wan: Open and Advanced Large-Scale Video Generative Models* (`arXiv:2503.20314`, 阿里) | **`A14B`**：27B 总参 / **14B 激活** 高低噪声双专家 MoE；**`TI2V-5B`**：极高压缩因果 VAE（`4×32×32`），支持 RTX 4090 直跑 720p @ 24fps；**Apache 2.0**。 | 最宽松商用协议，无声视觉质量极强，但缺乏 H3 单遍原生 32kHz 立体声与统一 Ref2VA 上下文。 |
| **HunyuanVideo 1.5** | *HunyuanVideo 1.5 Technical Report* (`arXiv:2511.18870`, 腾讯) | **8.3B** 稠密轻量主干 + **SSTA（选择性滑动瓦片注意力，较 FlashAttn 提速 ~1.87×）** + 8–12 步蒸馏 + 独立潜空间超分网络（720p→1080p），配合卸载 ~14 GB VRAM 可跑。 | 单卡轻量化 1080p 门槛最低，但无原生同步音频流。 |
| **Step-Video-T2V** | *Step-Video-T2V Technical Report* (`arXiv:2502.10248`, StepFun) | **30B** 稠密 + 深压缩 Video-VAE（`16×16` 空间、`8×` 时间）+ Video DPO，支持 204 帧 @ 544×992。 | 同属 30B 级稠密架构，但缺乏 H3 的 AdaLN 40% 低秩可剪枝性，压缩弹性小于 H3。 |
| **SANA-Video 2B / 2.5** | *SANA-Video: Efficient Video Generation with Block Linear Diffusion Transformer* (`arXiv:2509.24695`, NVIDIA/HKU/MIT) | **2B Block Linear DiT**（$O(N)$ 线性注意力 + **恒定显存块级 KV Cache**），VBench 总分 **83.71–84.05**，较同类 1.3B 稠密模型提速 **16×**；**SANA-Video 2.5** 进一步扩展至混合注意力与并行音频流。 | 端侧/手机 NPU 轻量极限标杆（~3.3 GiB 全栈），作为 H3 极致压缩的轻量参照系。 |

### 5.2 权威评测基准与 MiniMax-H3 实测锚点
1. **Artificial Analysis Video Arena**：
   * **I2V Arena**：**#4 / 52**（Elo **~1,493**，开源权重第一梯队）；
   * **Video Edit Arena**：**#5 / 13**（Elo **~1,389–1,390**）；
   * **T2V Arena**：**#13 / 52**（Elo **~1,455**）；**AA-Video-T2V v2.1（含音频）**：**~1,161**；MiniMax 机构级综合 Elo 位列第一梯队（~1,220+ 区间）。
2. **VBench-2.0**（*VBench-2.0: Advancing Video Generation Benchmark Suite for Intrinsic Faithfulness*, **`arXiv:2503.21755`**, 上海 AI Lab / NTU）：5 大核心维度 **18 个细粒度指标**（Human Fidelity、Physics、Commonsense、Controllability、Creativity），专门捕捉低比特量化与剪枝首先破坏的手部解剖和物理规律异常。
3. **VABench**（*VABench: A Comprehensive Benchmark for Audio-Video Generation*, **`arXiv:2512.09299`**）：面向 T2AV / I2AV / Stereo AV 的 **15 维音视频联合评测基准**，覆盖 7 类场景与毫秒级 AV 同步、唇音一致性等核心指标。
4. **HAVABench**（*HAVABench: A Fine-Grained Benchmark for Human-Centric Joint Audio-Video Generation*, 2026 年 12 月发布）：聚焦以人为中心的失败模式诊断，包含 **>1,300** 条测试用例、**6 大模态维度下的 20 个细粒度指标**，严格执行**模态隔离评测**（单模态独立评测 + MLLM 与 SyncNet/Whisper/OCR/光流专家工具 + 前提门控）。
5. **OpenS2V-Eval**（*OpenS2V-Nexus: A Detailed Benchmark and Million-Scale Dataset for Subject-to-Video Generation*, **`arXiv:2505.20292`**）：包含 7 大类 180 条提示词与 `NexusScore` / `NaturalScore` / `GmeScore`，专用于检验 `Ref2VA` 多参考主体一致性与 4B/8B 替换编码器后的保持度。
6. **物理世界推理专项基准 — *"Can MiniMax-H3 Reason About the Physical World? An Evaluation of Omni-Modal Generative Model"* (`arXiv:2609.18323`)**：
   * **评测方式**：采用**隐式提示条件（Implicit Prompt Conditioning）**将关键事件线索拆散分布于多模态输入，覆盖 **517 条专家校验样本**与 4 类场景：**MSR（多视角空间推理）、ADR（音频消歧推理）、VDR（视频决策推理）、AVIR（音视频融合推理）**。
   * **H3 基准实测结论**：MiniMax-H3 总体成功率仅 **41.97%**——其中 **VDR 最高（56.00%）**，而 **ADR（依赖音频线索消除视觉歧义）最低（27.40%）**。
   * **对部署压缩的直接警示**：原版 H3 在跨模态声学因果绑定上本就最脆弱（27.40%），因此在做 **QAT / PTQ 低比特量化、`4B/8B ClipProj` 编码器替换、`VEDA/VSA` 稀疏注意力** 时，**必须保留音频流与文本-音频交叉注意力的更高精度（如 Audio VAE FP32/FP16、VEDA 全稠密音频 Token）**，并在评测集中纳入跨模态消歧（ADR）压力测试。
