# `minimax-h3-foundry`

> **MiniMax-H3 Quantization (PTQ/QAT), Step Distillation, Multi-GPU USP Deployment & Reproducible Audio-Video Benchmarking**  
> **Repository**: [`chiron1021/minimax-h3-foundry`](https://github.com/chiron1021/minimax-h3-foundry) | **Version**: `v0.2.0` | **Local Path**: `/home/chikaitian/project/minimax-h3-foundry`

`minimax-h3-foundry` expands on the initial `minimax-h3-deploy` architecture & deployment survey to deliver an end-to-end engineering suite for **MiniMax-H3 (`33.1B` joint video-audio DiT + `Qwen3-VL-32B` + Visual/Audio VAEs)** across:
- **24 GB Workstation / Consumer GPU (`RTX 4090`)**: AdaLN-pruned `20.1B` `INT8-ConvRot` / `FP8`, `SageAttention2`, `EasyCache` / `4–8 step Turbo` distillation.
- **16 GB PC Simulated Budget (`pc_16gb_sim`)**: Contention-guarded memory capping (`free_mib >= 16384`, `<= 15,966 MiB`) with `W6A8` / `W4A8-ConvRot` / `QAT-LoRA (RV-LSQ-SVD)`, `BlockSwap`, and Tiled VAE.
- **5× RTX 4090 Heterogeneous Cluster (`multi_5x4090`)**: `GPU 0` Encoder/Dual-VAE + `GPU 1..4` Ulysses/Ring Sequence Parallelism (`Pruned BF16`) and contention-aware 5-GPU batch evaluation.

---

## 1. Repository Structure & Index

| Component | Path | Purpose |
|---|---|---|
| **Environment Bootstrap** | [configs/env_setup.sh](configs/env_setup.sh) | Redirects all caches/temp/Conda/Git dirs under `/home/chikaitian/` & sets domestic mirrors (`ModelScope`, `hf-mirror.com`, TUNA) |
| **Conda Setup Script** | [scripts/setup_env.sh](scripts/setup_env.sh) | Creates `/home/chikaitian/envs/minimax-h3` (Python 3.11) and installs PyTorch, `diffusers>=0.43.0`, `modelscope>=1.40`, `torchao`, `sageattention` |
| **Weight Manifest** | [configs/models_manifest.yaml](configs/models_manifest.yaml) | Staged ModelScope manifest (`Tier 0` ~47.7 GB, `Tier A-ext`, `Tier B`, `Tier C`) with exact byte sizes |
| **Weight Downloader** | [scripts/download_weights.py](scripts/download_weights.py) | Zero-copy `local_dir` ModelScope downloader + relative symlinks (`src/minimax_h3_foundry/models/downloader.py`) |
| **Dual-Compute Plan** | [configs/dual_compute_plan.yaml](configs/dual_compute_plan.yaml) | Plan 1 (Local 5× RTX 4090) vs Plan 2 (Unconstrained H100 cluster) resource & scope schema |
| **Deploy Configs** | [configs/deploy/rtx4090_24gb_int8.yaml](configs/deploy/rtx4090_24gb_int8.yaml), [pc_16gb_sim_w4a8.yaml](configs/deploy/pc_16gb_sim_w4a8.yaml), [multi_5x4090_usp_bf16.yaml](configs/deploy/multi_5x4090_usp_bf16.yaml) | Hardware-calibrated single-GPU 24 GB, simulated 16 GB, and 5×4090 USP inference profiles |
| **Eval Prompt Suites** | [configs/eval/prompts_smoke.json](configs/eval/prompts_smoke.json), [prompts_core_30.json](configs/eval/prompts_core_30.json), [prompts_ref2va_12.json](configs/eval/prompts_ref2va_12.json) | Bilingual T2VA / speech / foley / physics / multi-reference AV benchmark prompts |
| **Package & Env Guard** | [pyproject.toml](pyproject.toml), [src/minimax_h3_foundry/utils/env_guard.py](src/minimax_h3_foundry/utils/env_guard.py) | Editable Python package + runtime `/home/chikaitian/` compliance assertions |
| **Changelog** | [CHANGELOG.md](CHANGELOG.md) | Versioned history (`v0.1.0` -> `v0.1.1` -> `v0.2.0`) |

### Survey & Architecture Docs

| # | Document | Topic |
|---|---|---|
| **01** | [docs/01_minimax_h3_architecture_and_compute.md](docs/01_minimax_h3_architecture_and_compute.md) | MiniMax-H3 architecture breakdown, AdaLN pruning, & PC VRAM/compute ladder (`L0–L7`) |
| **02** | [docs/02_model_comparison_and_benchmarks.md](docs/02_model_comparison_and_benchmarks.md) | Comparison vs `Wan 2.2`, `LTX-2.x`, `HunyuanVideo 1.5`, `Step-Video-T2V` & AV benchmarks |
| **03** | [docs/03_papers_and_ecosystem_projects.md](docs/03_papers_and_ecosystem_projects.md) | MiniMax-H3 optimization ecosystem (`Comfy-Org`, `Unsloth`, `pi-H3`, `FastH3`, `VEDA`, `SageAttention`, `ConvRot`) |
| **04** | [docs/04_large_video_model_pc_deployment_lessons.md](docs/04_large_video_model_pc_deployment_lessons.md) | Six engineering pillars for 14B–33B+ video-audio models on consumer PCs |

---

## 2. Quickstart (M1 Bootstrap)

```bash
# 1. Load /home/chikaitian/ environment & domestic mirror settings
source /home/chikaitian/project/minimax-h3-foundry/configs/env_setup.sh

# 2. (If setting up from scratch) Create Conda environment & editable install
bash /home/chikaitian/project/minimax-h3-foundry/scripts/setup_env.sh

# 3. Download Tier 0 minimal weights (~47.7 GB) from ModelScope
/home/chikaitian/envs/minimax-h3/bin/python \
  /home/chikaitian/project/minimax-h3-foundry/scripts/download_weights.py --tier tier0_minimal
```
