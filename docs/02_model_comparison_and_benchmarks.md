# 02. 2025–2026 视频/音视频模型横向对比与 Benchmark 评测体系调研

> 本文从**模型定位与参数规模、开源许可、消费级 PC 可部署性**三个维度，将 MiniMax-H3 与 2025–2026 主流开源及闭源视频模型进行全面对比，并系统梳理面向「视频 + 原生立体声 + 多参考可控」场景的权威 Benchmark 体系。

---

## 1. 2025–2026 主流开源视频 / 音视频模型横向对比

当前开源视频生成生态已分化为三条主线：**全模态原生音视频重型模型（MiniMax-H3、LTX-2.x）**、**MoE/高压缩通用视觉基座（Wan 2.2、Step-Video-T2V）**、以及**轻量高性价比端侧/单卡模型（HunyuanVideo 1.5、Wan 2.2-5B、SANA-Video 2B）**。

| 模型 | 机构 | 核心 DiT 参数量 | 文本/多模态编码器 | 核心架构亮点 | 原生音频 | 原生分辨率与时长 | 最低可用 VRAM（量化+卸载） | 推荐全速 VRAM | 开源协议 |
|---|---|---:|---|---|:-:|---|---:|---:|---|
| **MiniMax-H3** | MiniMax | **33.1B** 稠密<br>（AdaLN 剪枝后 **~20B**） | Qwen3-VL-32B（截断 50 层；社区有 4B/8B 适配） | 单流 Omni-DiT、MM-RoPE、Dual-Flow 音画同步；`FL2VA` + `Ref2VA`（最多 9 图+3 视频+3 音频） | **✅ 32 kHz 立体声** | `768p`（云端 2K），`4–15s @ 24fps` | **12–16 GB**（W4A8/NF4 + 4B 编码器） | **24–32 GB**（INT8/NVFP4）<br>**80–120 GB**（BF16） | MiniMax H3 Community License（有限商授权） |
| **LTX-2 / 2.3 / 2.5** | Lightricks | **~22B**（音视频联合） | Gemma-based（~12B） | 非对称多流 DiT（音画交叉注意力）、原生多镜头叙事、内置空间超分（可达 4K）、8 步蒸馏极速 | **✅ 原生音画同步** | `720p–1080p`（超分 4K），高帧率 | **16–24 GB**（FP8/GGUF+卸载） | **32 GB**（RTX 5090 甜点）– 80 GB | LTX-2.x Community License（年营收 <\$10M 免费） |
| **Wan 2.2-A14B** | Alibaba Wan-AI | **27B MoE**（每步激活 **14B**） | T5-XXL（~9.4B） | **高/低噪声双专家 MoE**（不增单步算力大幅扩参）、高压缩 3D VAE、强构图与写实感 | ❌（另配 S2V 音频驱动） | `720p`，5s+ | **14–16 GB**（FP8/GGUF+卸载） | **24 GB**（FP8+卸载）– **80 GB**（全驻留） | **Apache 2.0**（最宽松） |
| **Wan 2.2-TI2V-5B** | Alibaba Wan-AI | **5B** 稠密 | ~4.7B | 面向消费级单卡设计，高压缩比 VAE，文生/图生合一 | ❌ | `720p @ 24fps` | **12–16 GB**（FP8） | **24 GB**（无卸载直跑） | **Apache 2.0** |
| **HunyuanVideo 1.5** | Tencent | **8.3B**（较初代 13B 精简） | 精简多模态编码器 | **SSTA（选择性滑动瓦片注意力）** + 8–12 步蒸馏 + 独立超分网络至 1080p | ❌（初代另配 HunyuanVideo-Foley） | `720p → 1080p` | **12–16 GB**（FP8+卸载） | **24 GB** | Tencent Hunyuan Community License |
| **HunyuanVideo (v1)** | Tencent | **13B** 稠密 | LLaMA 派生（~14B） | 双流→单流 MMDiT、电影级物理运动；3D VAE 解码显存尖峰显著 | ❌ | `720p`，5s | **14–22 GB**（FP8+卸载） | **60–80 GB**（FP16 驻留） | Tencent Hunyuan Community License |
| **Step-Video-T2V** | StepFun | **30B** 稠密 | 双语定制编码器 | 3D 全注意力 + 极深压缩 Video-VAE（`16×16` 空间、`8×` 时间），原生 **204 帧**超长序列 | ❌ | `544×992`，204 帧（~8s） | **~27 GB**（INT4+卸载） | **77–80 GB**（A100/H100） | 定制社区协议 |
| **SANA-Video 2B** *(参考：轻量端侧对照)* | NVIDIA | **2B** 线性 DiT | Gemma-2-2B | **线性注意力 $O(N)$** + 块级因果流式（本实验室已验证手机 NPU 端侧部署） | ❌ | `480p–720p`，3–5s | **4–8 GB**（手机端 3.3 GiB 全栈） | **8–12 GB** | NVIDIA 开源许可 |

### 核心竞品对比结论（何时选 MiniMax-H3 vs 竞品？）

1. **MiniMax-H3 的不可替代优势**：
   - **唯一在 30B+ 开源权重级别同时实现「原生 32 kHz 立体声音画同生 + 9 图 3 视频 3 音频全模态参考控制（Ref2VA）+ 15 秒长时长」** 的模型；
   - 结构上具备独特的 **AdaLN 40% 低秩可剪枝性** 与 **FL2VA/Ref2VA 共享主干特性**，使其部署压缩空间显著大于同等 30B 稠密模型（如 Step-Video-T2V）。
2. **与 LTX-2 / 2.5 的核心取舍**：
   - **LTX-2.x** 天生为「极速交互 + 多镜头 + 超分 4K」设计，22B 参数在 RTX 4090/5090 上原生推理速度更快；
   - **MiniMax-H3** 在重度多模态参考一致性（Ref2VA）、中文与复杂场景语义（Qwen3-VL-32B 底座）以及立体声对话/音效自然度上更具上限，但需要更重的压缩工程才能在 16–24 GB 卡上提速。
3. **与 Wan 2.2 / HunyuanVideo 1.5 的核心取舍**：
   - 若仅需无声视觉生成且追求最宽松商用协议，**Wan 2.2（Apache 2.0）** 是首选；若追求轻量化单卡 1080p，**HunyuanVideo 1.5（8.3B）** 更易落地；
   - 但两者均缺乏原生单遍（Single-Pass）同步立体声与全模态上下文统一流，难以直接替代 H3 的音视频一体化工作流。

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
| **Video Edit Arena** | **#5** / 13 款模型 | **~1,390** | 得益于统一全模态上下文（Omni-Context）优势 |
| **Text-to-Video Arena** | **#13** / 52 款模型 | **~1,455** | 稳居主流中上游，开源权重中极具竞争力 |
| **AA-Video-T2V v2.1（含音频）** | 音频使能第一梯队 | **~1,161** | 证明其原生立体声与画面融合具备商用可用性 |
| **AA-Video-Editing v1.2** | 上游 | **~1,152** | 指令编辑与风格迁移保持稳定 |

---

## 3. 视频与音视频生成 Benchmark 全景调研

随着 2025–2026 模型从「画质好看」迈向「物理真实 + 音画精准同步 + 主体可控」，仅测 FVD 或老版 VBench-1.0（已高度饱和）已远远不够。部署 MiniMax-H3 时的评测必须建立**「视觉内在忠实度 + 音画联合同步 + 参考一致性 + 系统效率」四维 Benchmark 体系**：

### 3.1 权威 Benchmark 对比表

| Benchmark | 发布机构 / 时间 | 评测核心目标 | 核心维度与指标 | 对 MiniMax-H3 部署评测的价值 |
|---|---|---|---|---|
| **Artificial Analysis Video Arena** | Artificial Analysis（持续更新） | 盲测人类主观偏好（Elo） | T2V / I2V / Video Edit / With-Audio（v2.1）成对投票 Elo | 宏观定位基线；本地难以直接复现，可作为外部参照锚点 |
| **VBench-1.0** | 上海 AI Lab / NTU (CVPR 2024) | 表面视觉质量与语义一致性 | 16 维官方指标（美学、成像、运动平滑、动态度、主体/背景一致、OWLv2 语义核验等） | 本实验室（`videomodel` Week 9）已建成成熟 5-GPU 自动化管线，可直接复用检验量化前后视觉退化 |
| **VBench-2.0** | 上海 AI Lab / NTU (`arXiv:2503.21755`, 2025) | **内在忠实度（Intrinsic Faithfulness）** | 5 大核心维度：**Human Fidelity（人体/手部解剖）、Physics（重力/流体/碰撞）、Commonsense（常识逻辑）、Controllability（时空可控性）、Creativity**；结合 VLM/LLM 与专用异常检测器 | **强烈推荐引入**：低比特量化或激进剪枝/稀疏注意力极易先破坏手部解剖与物理规律，VBench-2.0 区分度远高于 VBench-1.0 |
| **VABench** | 2025–2026（CVF / arXiv） | **原生同步音视频生成专用基准** | 覆盖 **T2AV / I2AV / Stereo AV** 三大任务与 7 类场景（动物、人声、音乐、环境、物理碰撞声、复杂场景、虚拟世界），共 **15 个评测维度**：图文/音文/音画两两对齐、**时间级音画同步**、**唇音一致性（Lip-Speech）**、多模态 QA、音质美学 | **MiniMax-H3 必测基准！** 专治「量化后画面没崩但声音滞后、对口型漂移、立体声失真」的盲区 |
| **HAVABench / AVGen-Bench / Verse-Bench** | 2025–2026 | 人声/复杂音视频失败模式诊断 | 聚焦人物说话、多音源分离、细粒度声学-视觉触发对齐 | 适合做 `Audio VAE` 精度消融与稀疏注意力（VEDA/SLA）对音频 Token 影响的压力测试 |
| **MovieGenBench / OpenS2V-Eval** | Meta / 开源社区 | 电影级长提示词与多参考主体保持 | 主体 ID 一致性（Face/Object Sim）、镜头语言遵循、多参考融合自然度 | 专门评测 MiniMax-H3 **`Ref2VA` 权重** 及 **4B/8B 替换文本编码器** 后的长指令与参考保持能力 |

### 3.2 本项目推荐的「压缩/部署质量-效率双轨评测协议」

结合 PC 端压缩部署的科研与工程需求，建议在后续实验中固定以下**四组量化指标**（并以多卡 BF16 未剪枝/未量化输出为 Reference Teacher，使用配对 Wilcoxon 检验与 Bootstrap 95% CI）：

1. **视觉质量与保真度**：
   - 无参考质量：**VBench-2.0**（重点看 Human Fidelity / Physics / Commonsense）+ 兼容 **VBench-16** + `PickScore-v1`；
   - 相对 BF16 教师退化度：`PSNR / SSIM / LPIPS`、`RAFT E_warp`（时序抖动检测）、`FVD / KVD`。
2. **音频质量与音画同步（H3 专属核心）**：
   - 音频保真度：**FAD（Fréchet Audio Distance）**、波形信噪比/削波率（验证 Audio VAE FP32 vs FP16 必要性）；
   - 跨模态对齐：**ImageBind / Synchformer AV-Sync Offset（毫秒级视听偏移）**、**CLAP Text-Audio 相似度**、说话场景 **SyncNet Lip-Sync Confidence**（对齐 VABench 协议）。
3. **文本编码器与参考一致性（4B/8B 替换与 Ref2VA 消融）**：
   - 文本隐状态余弦相似度（`hidden_states[50]` 对齐度）、复杂中英文提示词 `SigLIP-SO400M` / VLM-QA 遵循率、参考主体人脸/物体特征余弦相似度（ArcFace / DINOv2）。
4. **PC 系统部署效率指标**：
   - **分阶段峰值显存（Stage 1/2/3 Peak VRAM）** 与 **宿主内存峰值（Host RAM Peak）**；
   - **TTFF / 端到端总耗时（E2E Latency）**、**单步 DiT 耗时（s/NFE）**、**有效吞吐率（MP·s / min）**；
   - **PCIe H2D/D2H 卸载占比**（通过 `torch.profiler` / Nsight 量化 Offload 开销）。
