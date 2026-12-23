# 02. 2025–2026 视频/音视频模型横向对比与 Benchmark 评测体系调研

> 本文从**模型定位与参数规模、开源许可、消费级 PC 可部署性**三个维度，将 MiniMax-H3 与 2025–2026 主流开源及闭源视频模型进行全面对比，并系统梳理面向「视频 + 原生立体声 + 多参考可控 + 物理因果推理」场景的权威 Benchmark 体系。
> 延伸调研：[在线文献深度综述](./research/online_survey_2026.md) · [MiniMax-H3 优化生态与核心论文全景](./03_papers_and_ecosystem_projects.md)

---

## 1. 2025–2026 主流开源视频 / 音视频模型横向对比

当前开源视频生成生态已分化为三条主线：**全模态原生音视频重型模型（MiniMax-H3、LTX-2.x）**、**MoE/高压缩通用视觉基座（Wan 2.2、Step-Video-T2V）**、以及**轻量高性价比端侧/单卡模型（HunyuanVideo 1.5、Wan 2.2-5B、SANA-Video 2B / 2.5）**。

| 模型 | 机构 / 核心论文 | 核心 DiT 参数量 | 文本/多模态编码器 | 核心架构与最新核验亮点 | 原生音频 | 原生分辨率与时长 | 最低可用 VRAM（量化+卸载） | 推荐全速 VRAM | 开源协议 |
|---|---|---:|---|---|:-:|---|---:|---:|---|
| **MiniMax-H3** | MiniMax | **33.1B** 稠密<br>（AdaLN 剪枝后 **20.1B**） | `Qwen3-VL-32B`（须 `>=51` 层取 `hidden_states[50]`；社区有 4B/8B 适配） | 单流 Omni-DiT、MM-RoPE、Dual-Flow（`shift_v=12.0 / shift_a=3.0`）；`FL2VA` + `Ref2VA`（最多 9 图+3 视频+3 音频）；`17k+5` 帧对齐 | **✅ 32 kHz 立体声** | `768p`（云端 2K），`4–15s @ 24fps` | **12–16 GB**（`W4A8 g128` / `NF4` + 4B/8B 编码器） | **24–32 GB**（INT8/NVFP4）<br>**80–120 GB**（BF16） | MiniMax H3 Community License |
| **LTX-2 / 2.3 / 2.5** | Lightricks<br>*LTX-2* (`arXiv:2601.03233`) | **LTX-2**：**14B 视频 + 5B 音频**<br>**LTX-2.5**：扩展至 **~22B** | Gemma-based（~12B） | **非对称双流 DiT**（双向音画交叉注意力）、原生多镜头叙事、IC-LoRA 参考控制、内置空间超分（可达 **4K @ 50fps**）、**8 步蒸馏极速** | **✅ 原生音画同步** | `720p–1080p`（超分 **4K @ 50fps**） | **16–24 GB**（FP8/GGUF+卸载） | **32 GB**（RTX 5090 甜点）– 80 GB | LTX-2.x Community License（年营收 <\$10M 免费） |
| **Wan 2.2-A14B** | Alibaba Wan-AI<br>基于 *Wan* (`arXiv:2503.20314`) | **27B MoE**（每步激活 **14B**） | T5-XXL（~9.4B） | **高/低噪声双专家 MoE**（不增单步算力大幅扩参）、高压缩 3D VAE、强构图与电影级写实感 | ❌（另配 S2V 音频驱动） | `720p`，5s+ | **14–16 GB**（FP8/GGUF+卸载） | **24 GB**（FP8+卸载）– **80 GB**（全驻留） | **Apache 2.0**（最宽松） |
| **Wan 2.2-TI2V-5B** | Alibaba Wan-AI (`arXiv:2503.20314`) | **5B** 稠密 | ~4.7B | 极高压缩因果 3D VAE（**`4×32×32`**），文生/图生合一，支持消费级 RTX 4090 直跑 720p | ❌ | `720p @ 24fps` | **12–16 GB**（FP8） | **24 GB**（无卸载直跑） | **Apache 2.0** |
| **HunyuanVideo 1.5** | Tencent<br>`arXiv:2511.18870` | **8.3B** 稠密（较初代 13B 精简） | 精简多模态编码器 | **SSTA（选择性滑动瓦片注意力，较 FlashAttn 提速 ~1.87×）** + **8–12 步蒸馏** + 独立潜空间超分（`720p → 1080p`） | ❌（初代另配 HunyuanVideo-Foley） | `720p → 1080p` | **~14 GB**（配合卸载最低门槛） | **24 GB** | Tencent Hunyuan Community License |
| **Step-Video-T2V** | StepFun<br>`arXiv:2502.10248` | **30B** 稠密 | 双语定制编码器 | 3D 全注意力 + 极深压缩 Video-VAE（**`16×16` 空间、`8×` 时间**）+ **Video DPO**，原生 **204 帧**超长序列 | ❌ | `544×992`，**204 帧** | **~27 GB**（INT4+卸载） | **77–80 GB**（A100/H100） | 定制社区协议 |
| **SANA-Video 2B / 2.5** | NVIDIA / HKU / MIT<br>`arXiv:2509.24695` | **2B Block Linear DiT**（2.5 扩展混合注意与音频流） | Gemma-2-2B | **$O(N)$ 块级线性注意力** + **恒定显存块级 KV Cache**，VBench 总分 **83.71–84.05**，较 1.3B 稠密提速 **16×** | ❌（2.5 引入并行音频流） | `480p–720p`，3–5s | **3.31 GiB**（端侧 NPU 全栈）– 8 GB | **8–12 GB** | NVIDIA 开源许可 |

### 核心竞品对比结论（何时选 MiniMax-H3 vs 竞品？）

1. **MiniMax-H3 的不可替代优势**：
   - **唯一在 30B+ 开源权重级别同时实现「原生 32 kHz 立体声音画同生 + 9 图 3 视频 3 音频全模态参考控制（Ref2VA）+ 15 秒长时长」** 的模型；
   - 结构上具备独特的 **AdaLN 39.3% 低秩可剪枝性** 与 **FL2VA/Ref2VA 共享主干特性**，且主干隐维（`5376 / 7168 / 14336`）**100% 整除 `32` 与 `128`**，其工程压缩弹性显著大于同等 30B 稠密模型（如 Step-Video-T2V）。
2. **与 LTX-2 / 2.3 / 2.5 的核心取舍**：
   - **LTX-2.x**（`arXiv:2601.03233`）天生为「极速交互 + 多镜头 + 超分 4K @ 50fps + 8 步极速生成」设计，RTX 5090 (32GB) 原生推理体验极佳；
   - **MiniMax-H3** 在重度多模态参考一致性（Ref2VA）、中文与复杂场景语义（`Qwen3-VL-32B` 底座）以及立体声对话/音效自然度上更具上限，但需要更重的压缩工程才能在 16–24 GB 卡上提速。
3. **与 Wan 2.2 / HunyuanVideo 1.5 的核心取舍**：
   - 若仅需无声视觉生成且追求最宽松商用协议，**Wan 2.2（Apache 2.0）** 是首选；若追求单卡 1080p 最低部署门槛，**HunyuanVideo 1.5（8.3B + SSTA `1.87×`）** 更易落地；
   - 但两者均缺乏原生单遍（Single-Pass）同步立体声与全模态上下文统一流，难以替代 H3 的音视频一体化工作流。

---

## 2. 闭源前沿格局定位（2026 年底视角）

在 **Artificial Analysis Video Arena** 等盲测竞技场中，开源的 MiniMax-H3 直接对标以下闭源商业模型：
- **Alibaba Wan 3.0 / HappyWan**：在 T2V、I2V、视频编辑三大榜单均位居最前列，语义遵循度极强；
- **ByteDance Seedance 2.0 / 2.5（即梦 Dreamina）**：运动流畅度、镜头语言与多镜头叙事极强；
- **Kuaishou Kling 3.0 / 4.0（可灵）**：在图生视频（I2V）与物理运动一致性上处于顶尖梯队；
- **Google Veo 3 / 3.1 & OpenAI Sora 2**：原生音视频与长程物理世界模拟标杆。

**MiniMax-H3 的实测站位**（Artificial Analysis Video Arena）：

| 评测榜单 | MiniMax-H3 排名 / 表现 | Elo 评分 | 解读 |
|---|---|---:|---|
| **Image-to-Video Arena** | **#4** / 52 款模型 | **~1,493** | 开源权重模型中的绝对顶尖，首帧/关键帧控制极强 |
| **Video Edit Arena** | **#5** / 13 款模型 | **~1,389–1,390** | 得益于统一全模态上下文（Omni-Context）优势 |
| **Text-to-Video Arena** | **#13** / 52 款模型 | **~1,455** | 稳居主流中上游，开源权重中极具竞争力 |
| **AA-Video-T2V v2.1（含音频）** | 音频使能第一梯队 | **~1,161** | 证明其原生立体声与画面融合具备商用可用性 |
| **MiniMax 机构级综合榜** | 第一梯队 | **~1,220+ 区间** | 跨任务综合表现处于行业最前列 |

---

## 3. 视频与音视频生成 Benchmark 全景调研

随着 2025–2026 模型从「画质好看」迈向「物理真实 + 音画精准同步 + 跨模态推理 + 主体可控」，仅测 FVD 或老版 VBench-1.0（已高度饱和）已远远不够。部署 MiniMax-H3 时的评测必须建立**「视觉内在忠实度 + 音画联合同步 + 物理/声学推理 + 参考一致性 + 系统效率」**多维评测体系：

### 3.1 权威 Benchmark 对比表

| Benchmark | 论文 / 发布机构 / arXiv | 评测核心目标 | 核心维度与细粒度指标 | 对 MiniMax-H3 部署评测的价值 |
|---|---|---|---|---|
| **Artificial Analysis Video Arena** | Artificial Analysis（持续更新） | 盲测人类主观偏好（Elo） | T2V / I2V / Video Edit / With-Audio（v2.1）成对投票 Elo | 宏观定位基线；本地难以直接复现，用作外部参照锚点 |
| **VBench-1.0** | 上海 AI Lab / NTU (CVPR 2024) | 表面视觉质量与语义一致性 | 16 维官方指标（美学、成像、运动平滑、动态度、主体/背景一致、OWLv2 等） | 本实验室（`videomodel`）已建成成熟 5-GPU 自动化管线，可直接复用检验量化前后视觉退化 |
| **VBench-2.0** | *VBench-2.0: Advancing Video Generation Benchmark Suite for Intrinsic Faithfulness* (`arXiv:2503.21755`, 上海 AI Lab / NTU) | **内在忠实度（Intrinsic Faithfulness）** | **5 大核心维度、18 个细粒度指标**：Human Fidelity（手部/人体解剖）、Physics（重力/流体/碰撞）、Commonsense、Controllability、Creativity | **必测基准**：低比特量化或激进剪枝极易先破坏手部解剖与物理规律，VBench-2.0 区分度远高于 VBench-1.0 |
| **VABench** | *VABench: A Comprehensive Benchmark for Audio-Video Generation* (`arXiv:2512.09299`) | **原生同步音视频生成专用基准** | 覆盖 **T2AV / I2AV / Stereo AV** 与 **7 类场景**，共 **15 个评测维度**：图文/音文/音画对齐、毫秒级 AV 同步、唇音一致性（Lip-Speech）、多模态 QA、音质美学 | **MiniMax-H3 核心基准**：专治「量化后画面没崩但声音滞后、对口型漂移、立体声失真」的盲区 |
| **HAVABench** | *HAVABench: A Fine-Grained Benchmark for Human-Centric Joint Audio-Video Generation* (2026 年 12 月) | **以人为中心的音视频失败模式诊断** | **>1,300 条测试用例**、**6 大模态维度下的 20 个细粒度指标**；严格执行**模态隔离评测**（单模态独立评测 + MLLM 与 SyncNet/Whisper/OCR/光流专家工具 + **前提门控**） | 精确诊断人声口型、动作发声触发与双模态退化归因，适合做 `Audio VAE` 精度与 `VEDA/AP-VEDA-Sage` 消融 |
| **OpenS2V-Eval** | *OpenS2V-Nexus: A Detailed Benchmark and Million-Scale Dataset for Subject-to-Video Generation* (`arXiv:2505.20292`) | 多参考主体一致生成评测 | **7 大类 180 条提示词**，核心指标：**`NexusScore`**（主体一致性）、**`NaturalScore`**（自然度）、**`GmeScore`**（文本对齐） | 专门检验 **`Ref2VA`** 多参考主体保持度以及 `4B/8B MC-ARA` 替换编码器后的语义/参考退化 |

### 3.2 专项深度解析：MiniMax-H3 物理世界推理评测（`arXiv:2609.18323`）

2026 年 9 月发布的专门针对 MiniMax-H3 的评测工作 ***Can MiniMax-H3 Reason About the Physical World? An Evaluation of Omni-Modal Generative Model***（`arXiv:2609.18323`）揭示了原版 33.1B 模型在部署压缩前就存在的**结构性不对称脆弱点**：

- **评测设计**：采用**隐式提示条件（Implicit Prompt Conditioning）**，将关键物理/声学事件线索拆散分布于多模态输入中，避免在文本中直接明示结果，共覆盖 **517 条专家校验样本** 与四大场景：
  - **MSR**：多视角空间推理（Multi-view Spatial Reasoning）
  - **ADR**：音频消歧推理（Audio-Disambiguated Reasoning，需依赖音频线索确定画面中发生的关键物理事件）
  - **VDR**：视频决策推理（Video-Decision Reasoning）
  - **AVIR**：音视频融合推理（Audio-Visual Integration Reasoning）
- **核心实测结果**：
  - MiniMax-H3 总体物理/跨模态推理成功率仅 **41.97%**；
  - 其中 **VDR 表现最高（56.00%）**，而 **ADR（音频消歧推理）最低（27.40%）**！
- **对本项目部署与压缩优化的直接工程启示**：
  1. 原版 H3 在跨模态声学因果绑定上本身最为脆弱（`27.40% ADR` vs `56.00% VDR`），叠加序列中音频仅占 `1.25%`（`414 / 33,100`）的绝对弱势地位；
  2. 因此在执行 **PTQ/QAT 低比特量化（`MA-ConvRot` / `DF-QALoRA`）**、**稀疏注意力（`AP-VEDA-Sage`）**、**双速率特征缓存（`Dual-Spectrum`）** 及 **文本编码器轻量替换（`4B/8B MC-ARA`）** 时，**必须实施严格的「音频流与跨模态注意力全精度/全稠密保护」**：
     - 锁定 `Audio VAE` 为 **FP32**；
     - 稀疏注意力中保持 `[Text, Audio]` Token 及其与视频的交叉注意力 **100% 稠密且高精度（BF16/FP8）**；
     - 在量化校准与 `MC-ARA` 蒸馏中显式提高音频/声学因果样本权重，并将 **ADR 隐式提示子集** 纳入强制回归门控（`|\Delta \text{ADR}| \le 1.2\text{ pp}`）。

### 3.3 本项目推荐的「压缩/部署质量-效率双轨评测协议」

结合 PC 端压缩部署的科研与工程需求，在后续实验中固定以下**四组量化指标**（以多卡 `1+4` 无损 `pruned_bf16` / BF16 教师输出为 Reference，使用配对 Wilcoxon 检验与 Bootstrap 95% CI）：

1. **视觉质量与运动保真度**：
   - 无参考质量：**VBench-2.0**（Human Fidelity / Physics / Commonsense）+ **VBench-16** + `PickScore-v1`；
   - 相对 BF16 教师与防坍缩门控：`PSNR / SSIM / LPIPS`、`RAFT E_warp`、`Flow5`（严防 4 步蒸馏动态幅度腰斩）、`FVD / KVD`。
2. **音频质量、音画同步与物理消歧（H3 专属核心）**：
   - 音频保真度：**FAD（Fréchet Audio Distance）**、波形信噪比、`audio_rms > -45 dBFS` 与削波率 `audio_clip < 0.01`；
   - 跨模态对齐：**Synchformer AV-Sync Offset（毫秒级偏移，门控 `<= 20 ms`）**、**CLAP Text-Audio 相似度**、说话场景 **SyncNet Lip-Sync Confidence**（对齐 VABench / HAVABench），以及 **ADR 隐式声学推理准确率**。
3. **文本编码器与参考一致性（4B/8B 替换与 Ref2VA 消融）**：
   - `Qwen3-VL-32B hidden_states[50]` 余弦相似度（`8B MC-ARA` 门控 **`cos >= 0.990`**）、`OpenS2V-Eval`（`NexusScore` / `NaturalScore` / `GmeScore`）。
4. **PC 系统部署效率指标**：
   - **分阶段峰值显存（Stage 1/2/3 Peak VRAM）** 与 **宿主 RAM 峰值**；
   - **TTFF / 端到端总耗时（E2E Latency）**、**单步 DiT 耗时（s/NFE）**、**有效吞吐率（MP·s / min）** 与 **PCIe / NUMA `SYS` 通信占比**。
