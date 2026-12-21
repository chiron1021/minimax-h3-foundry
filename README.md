# MiniMax-H3 PC 端本地部署调研与工程路线图

> **项目路径**：`/home/chikaitian/project/minimax-h3-deploy`  
> **项目目标**：以在**消费级 / 工作站 PC 端高效部署 MiniMax-H3（Hailuo 3.0 开源权重）**为核心目标，完成算力与显存需求测算、主流音视频模型横向对比、评测基准（Benchmark）梳理、相关论文与社区加速项目调研，以及 14B–33B+ 超大参数视频模型 PC 端部署范式的系统性学习与总结。  
> **调研时间**：2026 年 12 月（覆盖至 2026 下半年最新生态进展）

---

## 1. 核心结论速查（Executive Summary）

| 调研维度 | 核心结论 |
|---|---|
| **模型本质与规模** | **MiniMax-H3**（2026 年 8 月初开源权重，`MiniMaxAI/MiniMax-H3`）是原生全模态音视频扩散模型（DiT），核心共享 DiT 约 **33.1B**（50 层），搭配截断版 **Qwen3-VL-32B**（取第 50 层隐状态）及独立 **Visual VAE + 32 kHz Stereo Audio VAE**，完整可执行管线约 **69.2B** 参数；官方提供 `FL2VA`（文/首尾帧生音视频）与 `Ref2VA`（多参考图/视频/音频生音视频）两套权重（差异主要集中在 AdaLN 投影层）。 |
| **PC 端真实显卡门槛** | **原版 BF16 不可直接单卡部署**（DiT ~66 GB + 文本编码器 ~64 GB，合计 >120 GB）。但经社区 **AdaLN 低秩剪枝（33B→~20B，几乎零损）+ 旋转量化（INT8-ConvRot / W4A8 / NVFP4）+ 4B/8B 文本编码器适配 + 阶段分离卸载** 后：<br>• **16 GB 显卡（如 RTX 5070 Ti / 4080）**：可跑（W4A8/NVFP4 + 4B 文本编码器适配 + Turbo/pi-H3），5s 视频极限优化可达 **~46–48 s**；<br>• **24 GB 显卡（如 RTX 4090 / 3090）**：**PC 端性价比甜点档**（剪枝 INT8-ConvRot ~21 GB 驻留 + SageAttention/VEDA），20 步 768p 约 **3–7 min**，叠加 4–8 步 Turbo LoRA 可压至 **1 min 内**；<br>• **32 GB 显卡（RTX 5090）**：原生 Blackwell NVFP4 + SageAttention3 + EasyCache，5s 0.4MP 可低至 **~30 s**；<br>• **8–12 GB 显卡**：需激进 Q3/Q4 + 32–128 GB 系统内存卸载，降分至 480p–540p，单条约 6–25 min。 |
| **本机现有算力评估** | 当前实验机配备 **5× RTX 4090（单卡 24 GB，总显存 120 GB，CUDA 13.2）+ 1 TiB 系统内存 + 104 核 Xeon Gold 6230R + 2.1 TB 可用 `/home/chikaitian` 存储**。既可**单卡严格复现主流 24 GB / 限显存 16 GB PC 部署方案**，也可利用多卡做 **BF16 零卸载无损教师基线（vLLM-Omni / SGLang-Diffusion / xDiT USP）** 与多卡并行 Benchmark 评测。 |
| **竞品定位与 Benchmark** | 在 **Artificial Analysis Video Arena** 盲测中，MiniMax-H3 处于开源音视频模型第一梯队（I2V `#4` Elo `~1,493`、T2V `#13` Elo `~1,455`、Video Edit `#5` Elo `~1,390`、带音频 T2V v2.1 Elo `~1,161`）。开源最强直接竞品为 **LTX-2/2.5（22B 原生音视频，极速）**、**Wan 2.2（27B MoE / 14B 激活，Apache 2.0 协议最宽松）**、**HunyuanVideo 1.5（8.3B 轻量高质）** 与 **Step-Video-T2V（30B 稠密长序列）**。评测需采用 **VBench-2.0（物理/人体/常识内在忠实度）+ VABench（15 维音画同步/唇音一致/立体声）+ 系统级显存与延迟指标** 三轨并行。 |
| **超大视频模型部署启示** | 33B+ 视频模型 PC 端落地不能靠单一技巧，必须组合**六大技术支柱**：① 结构冗余剪枝（AdaLN 剪枝 + 文本编码器截断/蒸馏替换）；② 阶段分离生命周期调度与异步卸载（严防 3D VAE 解码显存尖峰）；③ 离群值旋转低比特量化（ConvRot / SVDQuant / NVFP4，Audio VAE 严禁低比特量化）；④ 低比特稀疏注意力核（SageAttention2/3、SLA、VEDA）；⑤ 少步轨迹蒸馏（Turbo LoRA、rCM、TaoMate、pi-H3）；⑥ 特征缓存（EasyCache / MagCache / TaylorSeer，注意与 4 步蒸馏的耦合边界）。 |

---

## 2. 文档目录导航

| 编号 | 文档路径 | 核心内容 |
|---|---|---|
| **01** | [docs/01_minimax_h3_architecture_and_compute.md](docs/01_minimax_h3_architecture_and_compute.md) | **MiniMax-H3 架构深度拆解与 PC 算力/显存/耗时全档位测算**：组件参数账本、FL2VA/Ref2VA 差异、AdaLN 剪枝原理、显存分阶段峰值分析、8 GB / 12 GB / 16 GB / 24 GB / 32 GB / Apple Silicon / 本机 5×4090 算力适配表 |
| **02** | [docs/02_model_comparison_and_benchmarks.md](docs/02_model_comparison_and_benchmarks.md) | **2025–2026 竞品模型横向对比与 Benchmark 体系**：MiniMax-H3 vs Wan 2.2 / LTX-2.x / HunyuanVideo 1.5 / Step-Video-T2V / 闭源前沿（Seedance/Veo/Kling/Sora）；AA Video Arena 排名、VBench-2.0、VABench、OpenS2V 与部署效率评测协议 |
| **03** | [docs/03_papers_and_ecosystem_projects.md](docs/03_papers_and_ecosystem_projects.md) | **MiniMax-H3 专属优化生态与大模型视频部署论文/项目全景**：Comfy-Org / Unsloth GGUF / DiffSynth-Studio / LightX2V / Wan2GP / vLLM-Omni / SGLang-Diffusion / xDiT / pi-H3 / FastH3 / TaoMate / VEDA / TurboDiffusion / SVDQuant-Nunchaku / SageAttention3 / TeaCache-MagCache-TaylorSeer-EasyCache 文献矩阵 |
| **04** | [docs/04_large_video_model_pc_deployment_lessons.md](docs/04_large_video_model_pc_deployment_lessons.md) | **超大参数视频模型 PC 端部署核心范式总结与落地路线图**：六大工程规律提炼、音视频联合部署特殊陷阱、与 2B 手机 NPU 部署（SANA-Video）的范式迁移对照，以及本机 Phase 1–4 实操推进计划 |
| **Config** | [configs/env_setup.sh](configs/env_setup.sh) | 遵循 `GEMINI.md` 的存储路径、Conda 环境、国内镜像源（ModelScope / hf-mirror / 清华 TUNA）与 Git 配置脚本 |

---

## 3. 环境与资源规范（严格遵循 `GEMINI.md`）

1. **存储红线**：本项目所有权重、缓存、环境、日志与输出视频**严禁写入 `/root` 或 `/tmp`**，统一置于 `/home/chikaitian/` 下（运行前执行 `source configs/env_setup.sh`）。
2. **代理流量保护**：保持 Clash 代理处于**规则模式（Rule）**，严禁关闭代理；下载 MiniMax-H3 权重与 Python 依赖**一律优先国内直连源**：
   - 模型权重：优先 **ModelScope**（`Comfy-Org/MiniMax-H3`、`DiffSynth-Studio` 等）→ 次选 **`hf-mirror.com`**；
   - 依赖包：优先清华 TUNA (`https://pypi.tuna.tsinghua.edu.cn/simple`) 或中科大/阿里云镜像；
   - 若某超大体积权重仅海外源收录，下载前须先评估体积并确认。
3. **独立 Conda 环境**：后续实测阶段统一创建在 `/home/chikaitian/envs/minimax-h3`（Python 3.11 + PyTorch + CUDA 12.8/13.x 兼容栈）。
4. **License 合规提示**：`MiniMaxAI/MiniMax-H3` 采用定制的 **MiniMax H3 Community License**（非 Apache 2.0，包含营收门槛与特定地域/合规条款；前端 `H3-Context-IR` 与 2K 超分 `H3-Regenerate-2K` 仍为云端托管），学术研究与个人本地部署前应核对官方 LICENSE 文件。

---

## 4. 下一步执行计划（Roadmap 概览）

- **Phase 1（环境搭建与无损基线）**：在 `/home/chikaitian/envs/minimax-h3` 部署 Diffusers / ComfyUI / vLLM-Omni 基线；优先从 ModelScope 拉取 `Comfy-Org/MiniMax-H3` 剪枝 INT8-ConvRot 权重与截断 Qwen3-VL 文本编码器，在单张 RTX 4090 上打通首条 768p 5s 音视频生成闭环。
- **Phase 2（多档位 PC 显存剖析与加速栈评测）**：在 24 GB（RTX 4090）与模拟 16 GB 显存预算下，系统评测 `AdaLN-pruned + INT8-ConvRot / W4A8 / NF4`、`4B/8B 文本编码器适配`、`SageAttention / VEDA`、`Turbo / pi-H3` 与 `EasyCache / MagCache` 的帕累托前沿。
- **Phase 3（质量与音画同步定量评测）**：搭建自动化评测脚本，对各压缩/加速档位运行 **VBench-2.0 子集 + VABench 音画同步/唇音一致指标 + 阶段显存/耗时 Profile**，并与 BF16 多卡教师基线做配对对比。
- **Phase 4（单卡消费级封装与多卡并发服务）**：形成面向个人 PC（16 GB / 24 GB）的一键部署配置，以及面向 5× RTX 4090 的多卡零卸载服务方案。
