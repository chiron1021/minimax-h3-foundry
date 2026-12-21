# 04. 超大参数视频模型（14B–33B+）PC 端部署核心范式总结与工程路线图

> 本文从 Wan 2.2（27B MoE）、Step-Video-T2V（30B）、LTX-2.x（22B）、HunyuanVideo（13B）与 MiniMax-H3（33.1B DiT + 32B VLM）的 PC 端部署实践中，提炼出 **6 条具有普适性的系统-算法协同规律**，对照分析**从 2B 手机端到 33B+ PC 端的范式跃迁**，并给出本项目的分阶段实操推进计划。

---

## 1. 超大视频模型 PC 端落地的六大核心规律

### 规律一：先做「结构零损剪枝」，再做「比特压缩」
在 14B–33B+ 视频模型上，盲目把原版权重压到 INT3/INT4 往往导致物理崩塌与画质锐降；真正高明的部署第一步永远是**挖掘架构层面的无损/近无损结构冗余**：
- **MiniMax-H3 的教科书级案例**：
  1. `adaln_proj.linear` 占 33.1B DiT 的 **40%（~13B）**，因仅受 1D 时间步标量驱动，低秩剪枝/LUT 化后直接瘦身至 **~20B**，零掉点、不破坏 LoRA；
  2. `Qwen3-VL-32B` 仅消费 `hidden_states[50]`，直接裁掉 51–63 层及 LM Head，再用 **4B/8B + Conditioning Adapter** 替代可将条件编码器显存从 `64 GB (BF16) → 15.7 GB (32B INT8) → 4.5 GB (4B)`，压缩超 **14×**；
  3. `FL2VA` 与 `Ref2VA` 共享绝大多数主干权重、仅 AdaLN 路由不同，多任务部署无需存两份完整主干。
- **对比 Wan 2.2 与 HunyuanVideo 1.5**：Wan 2.2 通过 **高/低噪声双专家 MoE** 实现「27B 容量、14B 单步算力」，HunyuanVideo 1.5 通过 **SSTA 稀疏架构重构** 将 13B 精简至 8.3B。这共同说明：**架构级减参的收益远大于硬压低比特的代价**。

### 规律二：「分阶段生命周期管理 + 异步块级卸载」彻底打破总参数显存幻觉
69.2B 总参数并不等于需要 140 GB 显存。视频生成天然具备严格的串行三阶段数据流：
1. **Stage 1（条件编码）**：文本/图像/参考音频编码结束后，立即将庞大的 VLM 编码器彻底释放回 Host RAM（或磁盘缓存），仅保留几 MB 的条件 Embedding；
2. **Stage 2（DiT 迭代去噪）**：独占全部显存。24 GB 卡可全量常驻剪枝 INT8-ConvRot（~21 GB）；16 GB 卡采用 W4A8/NF4（~12 GB）或开启 **ComfyUI Dynamic VRAM / BlockSwap**（用异步 CUDA Stream 预取下一层 Block 权重，以大宿主内存 64 GB+ 换取显存零溢出）；
3. **Stage 3（3D Visual VAE + Audio VAE 解码）**：释放 DiT 显存后再加载双 VAE，并**强制启用时空 Tiled Decode**——HunyuanVideo 与 Wan 的血泪教训反复证明，**未分块的 3D VAE 解码是消费卡最隐蔽的 OOM 杀手**。

### 规律三：遵循「正交维度乘法加速律」（TurboDiffusion / H3 Stack 范式）
单靠某一项技术永远无法把 33B 视频模型从 10 分钟压到 30 秒，但**四个正交维度的加速比可以相乘**：

$$\text{Total Speedup} \approx \underbrace{S_{\text{Prune+Quant}}}_{\text{内存带宽与 Tensor Core}} \times \underbrace{S_{\text{Attn Kernel}}}_{\text{SageAttn / VEDA / SLA}} \times \underbrace{S_{\text{Step Distill}}}_{\text{20 步} \to \text{4–8 步 Turbo/rCM}} \times \underbrace{S_{\text{Cache / DWD}}}_{\text{EasyCache / pi-H3}}$$

- **典型正交组合（高画质 24 GB 档）**：`AdaLN-pruned INT8-ConvRot` × `SageAttention2 + VEDA` × `EasyCache/MagCache`（20 步保真，提速 ~3–4×）；
- **典型正交组合（极速交互 16–32 GB 档）**：`AdaLN-pruned W4A8 / NVFP4` × `SageAttention2/3` × `Turbo 4–8 步 / pi-H3 (2–4 步 + DWD)`（累计提速 **5×–15×+**，类似 TurboDiffusion 的百倍思路）。
- **⚠️ 严防「非正交干涉陷阱」**：
  - **特征缓存（TeaCache/MagCache/EasyCache）与极限少步蒸馏（3–4 步）通常冲突**：4 步轨迹相邻步变化剧烈，再跳步会瞬间崩塌；缓存应优先用于 12–28 步采样，少步蒸馏应直接配稀疏注意力 + 低比特内核；
  - **层裁剪（FastH3）与极限 4-bit 量化叠加**可能产生复合精度退化，必须做配对消融。

### 规律四：原生音视频联合模型（T2AV / Ref2VA）的三大特殊部署陷阱
与纯视觉视频模型（Wan / Hunyuan / SANA）相比，部署 MiniMax-H3 与 LTX-2 这类**原生音视频全模态模型**存在三个容易踩坑的盲区：
1. **Audio VAE 绝对不可随意降精度**：32 kHz 立体声对量化噪声极其敏感，FP16/INT8 极易引入金属底噪、爆音或相位失真；Audio VAE 体积本就 <1 GB，**务必锁定 FP32**；
2. **稀疏注意力与 Token 剪枝必须保护音频 Token**：音频 Token 数量远少于视频 Token（占比往往 <5%），却决定全局视听同步与口型对齐。任何空间稀疏注意力（如 VEDA / SpargeAttn / Radial）或 Token 裁剪**必须对 Audio Token 及 Cross-Modal 注意力保留全连接豁免**；
3. **`Ref2VA` 场景的显存非线性膨胀**：输入多张参考图或参考视频会显著拉长上下文序列 $N$，激活显存和注意力耗时随之放大，PC 端必须针对参考输入做显式分辨率/帧数预算控制（Context Budgeting）。

### 规律五：从「2B 手机端 NPU 部署」到「33B+ PC 端 GPU 部署」的范式迁移对照

结合本实验室在 `videomodel`（`SANA-Video 2B` + 一加 13 `SM8750 HTP0`）积累的深厚经验，下表清晰对比两类任务的**可迁移资产**与**根本范式差异**：

| 对比维度 | 2B 手机端 NPU 部署（如 SANA-Video 2B） | 33B+ PC 端 GPU 部署（如 MiniMax-H3） | 迁移策略 |
|---|---|---|---|
| **核心瓶颈** | 极小 SRAM/LPDDR 带宽 + 固定拓扑算子（不支持动态图）+ 功耗温控墙（`ΔT`） | **24/16 GB VRAM 容量墙** + **3D+Audio 二次方注意力算力墙** + **PCIe Host↔GPU 卸载带宽** | 不能照搬移动端静态图切分，需转向 CUDA 融合核 + 异步流式卸载 |
| **离群值量化机理** | `Q4_1 + FWHT-32` 旋转平滑（消除激活尖峰，无需 SVD 额外算力） | **`INT8-ConvRot` / `INT4-ConvRot` / `SVDQuant-Nunchaku`**（高度同源！） | **高度直接迁移**：可把 `FWHT / 旋转平滑 + 敏感度分层量化` 经验用于 H3 的 W4A8/INT4 精度恢复与 QAT-LoRA |
| **少步蒸馏经验** | `D-DMD 3/4-NFE` + `8-NFE Polish` 互补 Pareto 前沿（无 CFG） | `Turbo LoRA (4–8 步)`、`rCM`、`pi-H3 (2–4 步)`、`TaoMate (3 步)` | **高度直接迁移**：双档位 Pareto 前沿思想（4 步极速 vs 8 步精修）同样适用于 H3 PC 部署 |
| **注意力复杂度** | SANA 原生线性注意力 $O(N)$，天然支持流式恒定内存 | H3 为全非因果注意力 $O(N^2)$，15s 长视频算力暴涨 | **根本变化**：PC 端必须引入 **SageAttention2/3 + VEDA/SLA 稀疏注意力** 与多卡 **xDiT USP 序列并行** |
| **条件编码器代价** | Gemma-2-2B Q4 仅 `1.59 GiB` | Qwen3-VL-32B 原版 `~64 GB`（成为独立瓶颈） | **新增核心战场**：必须评测截断 + AWQ/INT8 vs 4B/8B Adapter 的语义保持率 |
| **评测体系** | VBench-16 + OpenVid FVD + PickScore + 配对统计检验 | 升级为 **VBench-2.0（物理/人体）+ VABench（15 维音画同步/唇音）+ Ref2VA 主体一致性 + 配对检验** | **框架直接复用，指标全面升级**：将原有 5-GPU 自动化评测+统计检验脚手架扩展至音视频模态 |

### 规律六：多卡 PC 工作站（5× RTX 4090）如何超越「单卡硬塞」？
在多卡 RTX 4090（无 NVLink，PCIe 互联）环境下，选择并行策略有明确铁律：
- **避免高通信张量并行（TP）**：PCIe 4.0 双向带宽有限，细粒度 All-Reduce 会严重拖慢 50 层 DiT；
- **首选「异构阶段拆分 + 序列并行（USP: Ulysses + Ring Attention）」**：
  - 例如：`GPU 0` 专职常驻 Qwen3-VL-32B（截断 INT8）+ Visual/Audio VAE，实现**零阶段卸载开销**；
  - `GPU 1–4` 对长视频序列运行 **4 路 USP（xDiT）**，将显存均摊到 4 张卡（每卡仅需承载 ~1/4 激活与并行分片，甚至可直接无量化跑 AdaLN-pruned BF16 教师模型！），同时获得接近线性的长视频加速比。

---

## 2. 本项目四阶段实操落地路线图

所有实验严格遵循 `GEMINI.md` 规范（目录置于 `/home/chikaitian/project/minimax-h3-deploy`，Conda 环境置于 `/home/chikaitian/envs/minimax-h3`，模型权重一律优先 ModelScope / `hf-mirror.com` 直连下载）。

### Phase 1：环境构建与最小闭环打通（1× RTX 4090 · 24 GB）
1. 执行 `source configs/env_setup.sh`，在 `/home/chikaitian/envs/minimax-h3` 创建 Python 3.11 + PyTorch + CUDA 环境（清华 TUNA 源）；
2. 通过 ModelScope 国内直连拉取 `Comfy-Org/MiniMax-H3` 的 **AdaLN-pruned INT8-ConvRot（FL2VA）**、截断版文本编码器与双 VAE（Visual FP16 + Audio FP32）；
3. 跑通首条 `768p @ 5s (24fps)` 带 32 kHz 立体声的生成闭环，记录基准耗时与分阶段显存曲线（Stage 1 / Stage 2 / Stage 3）。

### Phase 2：双档位消费级 PC 优化与消融实验（24 GB 甜点档 & 模拟 16 GB 档）
1. **24 GB（RTX 4090）帕累托前沿扫描**：
   - 基线：`Pruned INT8-ConvRot`（20 步）；
   - 核加速叠加：`+ SageAttention2`、`+ VEDA`、`+ EasyCache / MagCache`；
   - 步数加速叠加：`+ Turbo LoRA (4/8 步)`、`+ pi-H3 (2–4 步)`。
2. **16 GB（模拟 RTX 5070 Ti / 4080 显存上限）破壁验证**：
   - 组合 `W4A8 / INT4-ConvRot / GGUF Q4_K` + `Qwen3-VL-4B/8B Adapter` + `Dynamic VRAM / BlockSwap` + `Tiled VAE`；
   - 验证显存峰值稳定 `< 15.5 GB` 下的画质、音质与单条耗时（目标 `< 60 s / 5s clip`）。

### Phase 3：多卡无损基线与顶会级音视频 Benchmark 评测（5× RTX 4090）
1. 利用 `4–5× RTX 4090`（xDiT USP 或 vLLM-Omni）搭建 **BF16 无损教师基线**；
2. 编写统一评测脚本，在代表性提示词集（覆盖人体动作、物理交互、中英文对话唇音、多音效场景）上跑全套：
   - 视觉：**VBench-2.0 核心维 + VBench-16 + LPIPS / FVD / E_warp**；
   - 音画：**Synchformer AV-Sync + CLAP + FAD + Lip-Sync**（对齐 VABench）；
   - 统计检验：配对 Bootstrap 95% CI 与 Wilcoxon 检验，定量揭示「哪一项压缩最先伤害音画同步或物理一致性」。

### Phase 4：进阶算法创新与桌面一键部署封装
1. **潜在创新研究点**（结合实验室积累）：
   - 针对 H3 音视频联合注意力的**模态感知混合精度与稀疏保护机制**（保护 Audio Token 与跨模态注意力头，对纯视觉冗余块施以更激进的 4-bit/稀疏压缩）；
   - 基于 **FWHT/ConvRot + 轻量 QAT-LoRA** 的 16 GB 消费卡高保真 W4A8 恢复方案；
   - `FL2VA / Ref2VA` 共享主干 + 动态热插拔 AdaLN 权重的单卡双任务低显存加载器。
2. **交付形态**：输出面向 16 GB / 24 GB 消费 PC 的标准化推理脚本与 ComfyUI/DiffSynth 配置包，以及面向多卡工作站的 `vLLM-Omni` OpenAI 兼容服务配置。
