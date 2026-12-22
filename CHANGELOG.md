# Changelog

All notable changes to `minimax-h3-foundry` are documented in this file.

## [v0.2.0] - 2026-12-22
### Added
- Migrated full git history (`v0.1.0`, `v0.1.1`) and survey docs (`docs/01..04`) from `minimax-h3-deploy` into `/home/chikaitian/project/minimax-h3-foundry`.
- Added strict `GEMINI.md` runtime compliance guard (`src/minimax_h3_foundry/utils/env_guard.py`) and updated `configs/env_setup.sh` so all caches, Conda envs, weights, logs, and temp directories reside strictly under `/home/chikaitian/`.
- Added package skeleton (`pyproject.toml` with `[tool.pytest.ini_options] pythonpath = ["src"]`, `src/minimax_h3_foundry/{utils,models,quant,distill,deploy,eval}/__init__.py`).
- Added deduplicated ModelScope manifest (`configs/models_manifest.yaml`) and zero-copy selective downloader (`src/minimax_h3_foundry/models/downloader.py`, `scripts/download_weights.py`) with Tier 0 bootstrap (~47.7 GB).
- Added initial deployment profiles (`configs/deploy/{rtx4090_24gb_int8,pc_16gb_sim_w4a8,multi_5x4090_usp_bf16}.yaml`), dual-compute schema (`configs/dual_compute_plan.yaml`), and bilingual AV prompt suites (`configs/eval/{prompts_smoke,prompts_core_30,prompts_ref2va_12}.json`).
- Created Conda environment `/home/chikaitian/envs/minimax-h3` (Python 3.11) via TUNA/Aliyun domestic mirrors.

## [v0.1.1] - 2026-12-21
- Added exact `config.json` FLOPs derivation and L0-L7 progressive compute ladder table in `docs/01_minimax_h3_architecture_and_compute.md`.

## [v0.1.0] - 2026-12-21
- Initial MiniMax-H3 PC deployment survey, compute analysis, benchmarks, and roadmap (`docs/01..04`).
