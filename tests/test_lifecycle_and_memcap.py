"""Contract & regression tests for Stage 1->2->3 lifecycle unload, FP32 Audio VAE, 16GB cap, and GPUPool."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from minimax_h3_foundry.deploy.multi_gpu_runner import (
    pack_and_shard_modality_sequence,
    select_heterogeneous_placement,
)
from minimax_h3_foundry.deploy.single_gpu_runner import (
    MIB,
    DeployProfileConfig,
    SingleGPURunner,
    enforce_16gb_simulation_guard,
)
from minimax_h3_foundry.models.lifecycle_pipeline import (
    BlockSwapManager,
    ConditioningBundle,
    LifecycleConfig,
    LifecyclePipeline,
    release_stage_memory,
    wrap_transformer_for_ulysses_sp,
)
from minimax_h3_foundry.utils.gpu_pool import ContentionError, GPUPool, GPUStatus
from minimax_h3_foundry.utils.telemetry import (
    TelemetryTracker,
    check_stage_released,
    get_cuda_vram_stats_mib,
    reset_cuda_peak_stats,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _DummyVideoVAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tiling_enabled = False
        self.proj = nn.Conv3d(24, 3, kernel_size=1)
        self.observed_input_dtype: torch.dtype | None = None

    def enable_tiling(self) -> None:
        self.tiling_enabled = True

    def decode(self, latents: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
        self.observed_input_dtype = latents.dtype
        b, _, t, h, w = latents.shape
        return (torch.zeros((b, 3, t, h, w), dtype=latents.dtype),)


class _DummyAudioVAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(32, 1, kernel_size=1)
        self.observed_param_dtype: torch.dtype | None = None
        self.observed_input_dtype: torch.dtype | None = None

    def decode(self, latents: torch.Tensor, return_dict: bool = False) -> tuple[torch.Tensor]:
        self.observed_param_dtype = self.conv.weight.dtype
        self.observed_input_dtype = latents.dtype
        b, _, t = latents.shape
        return (torch.zeros((b, 1, t * 4), dtype=latents.dtype),)


class _DummyTransformer(nn.Module):
    def __init__(self, num_blocks: int = 4) -> None:
        super().__init__()
        self.transformer_blocks = nn.ModuleList([nn.Linear(8, 8) for _ in range(num_blocks)])

    def forward(
        self,
        *,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros_like(hidden_states), torch.zeros_like(audio_hidden_states)


def test_stage_1_2_3_unload_lifecycle_and_fp32_audio_vae(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", "/home/chikaitian")
    out_dir = tmp_path / "test_lifecycle_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    called_encoder = {"count": 0}

    def fake_text_encoder(**kwargs: object) -> ConditioningBundle:
        called_encoder["count"] += 1
        return ConditioningBundle(
            prompt_embeds=torch.zeros((1, 4, 5120), dtype=torch.bfloat16),
            text_token_tags=torch.ones((4,), dtype=torch.long),
        )

    dit = _DummyTransformer(num_blocks=4)
    vvae = _DummyVideoVAE()
    # Intentionally construct Audio VAE in bfloat16 to verify decode_av enforces strict FP32
    avae = _DummyAudioVAE().to(dtype=torch.bfloat16)

    cfg = LifecycleConfig(
        num_inference_steps=2,
        short_edge=64,
        max_pixels=64 * 64,
        stage1_offload_text_encoder=True,
        stage3_tiled_video_vae=True,
        audio_vae_dtype="float32",
        output_dir=out_dir,
    )
    pipe = LifecyclePipeline(
        cfg,
        text_encoder_fn=fake_text_encoder,
        transformer=dit,
        video_vae=vvae,
        audio_vae=avae,
        device="cpu",
    )

    # Stage 1: encode & unload text_encoder_fn
    assert "text_encoder_fn" in pipe.components
    cond = pipe.encode_conditions("iced tea pour")
    assert called_encoder["count"] == 1
    assert "text_encoder_fn" not in pipe.components
    assert "transformer" in pipe.components
    assert pipe.lifecycle_log[-1]["stage"] == 1
    assert pipe.lifecycle_log[-1]["gc_collected"] is True

    # Stage 2: denoise & unload transformer
    latents = pipe.denoise_latents(cond, num_frames=22, height=64, width=64)
    assert "transformer" not in pipe.components
    assert "video_vae" in pipe.components
    assert "audio_vae" in pipe.components
    assert pipe.lifecycle_log[-1]["stage"] == 2
    assert latents.metadata["nfe_executed"] == 2

    import importlib.util
    import shutil

    if importlib.util.find_spec("av") is None and importlib.util.find_spec("imageio") is None:
        monkeypatch.setattr(
            "minimax_h3_foundry.models.lifecycle_pipeline._write_video_mp4",
            lambda frames, vpath, fps=24: vpath.write_bytes(b"mp4"),
        )
    if shutil.which("ffmpeg") is None and importlib.util.find_spec("av") is None:
        monkeypatch.setattr(
            "minimax_h3_foundry.models.lifecycle_pipeline._mux_av_mp4",
            lambda v, a, m: m.write_bytes(b"mux"),
        )

    # Stage 3: tiled video VAE + strict FP32 audio VAE + unload both
    av_out = pipe.decode_av(latents, output_stem="smoke")
    assert vvae.tiling_enabled is True
    assert avae.observed_param_dtype == torch.float32
    assert avae.observed_input_dtype == torch.float32
    assert "video_vae" not in pipe.components
    assert "audio_vae" not in pipe.components
    assert pipe.lifecycle_log[-1]["stage"] == 3
    assert av_out.metadata["audio_vae_dtype"] == "float32"


def test_strict_fp32_audio_vae_config_guards() -> None:
    for bad_dtype in ("float16", "bfloat16", "fp16", "int8"):
        with pytest.raises(ValueError, match="float32"):
            LifecycleConfig(audio_vae_dtype=bad_dtype)

        prof = DeployProfileConfig(lifecycle={"audio_vae_dtype": bad_dtype})
        with pytest.raises(ValueError, match="float32"):
            prof.validate_invariants()


def test_block_swap_manager_and_release_stage_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    dit = _DummyTransformer(num_blocks=5)
    mgr = BlockSwapManager(num_resident_blocks=2, execution_device="cpu")
    offloaded = mgr.attach(dit)
    assert offloaded == [2, 3, 4]
    assert len(mgr._handles) == 6
    mgr.detach()
    assert len(mgr._handles) == 0

    holder = {"a": nn.Linear(4, 4), "b": nn.Linear(4, 4)}
    res = release_stage_memory(holder, ("a",), device="cpu")
    assert res["removed"] == ["a"]
    assert "a" not in holder and "b" in holder

    monkeypatch.setattr(
        "minimax_h3_foundry.utils.telemetry.get_cuda_vram_stats_mib",
        lambda idx=0: {"allocated_mib": 1024.0, "reserved_mib": 1024.0, "max_allocated_mib": 1024.0, "max_reserved_mib": 1024.0, "free_mib": 20000.0, "total_mib": 24564.0},
    )
    with pytest.raises(RuntimeError, match="Stage VRAM release check failed"):
        check_stage_released(0, max_allowed_allocated_mib=512.0, strict=True)


def test_pc_16gb_sim_free_mib_16384_guard() -> None:
    cfg = DeployProfileConfig.from_yaml(PROJECT_ROOT / "configs" / "deploy" / "pc_16gb_sim_w4a8.yaml")
    assert cfg.require_free_mib >= 16384
    assert cfg.vram_cap_mib <= 16000
    assert cfg.enforce_mem_fraction is True
    assert cfg.max_mem_fraction <= 0.65

    total_bytes = int(24564 * MIB)
    set_calls: list[tuple[float, int]] = []

    # Case 1: Contention — only 15,000 MiB free (< 16,384 MiB) -> must raise ContentionError before setting fraction
    with pytest.raises(ContentionError, match="free=15000.0 MiB < required 16384.0 MiB"):
        enforce_16gb_simulation_guard(
            device_index=0,
            require_free_mib=16384.0,
            mem_get_info_fn=lambda _dev: (int(15000 * MIB), total_bytes),
            set_mem_fraction_fn=lambda frac, dev: set_calls.append((frac, dev)),
        )
    assert set_calls == []

    # Case 2: Healthy — 23,500 MiB free (>= 16,384 MiB) -> enforces fraction <= 0.65 and < 16 GiB cap
    info = enforce_16gb_simulation_guard(
        device_index=2,
        require_free_mib=16384.0,
        mem_get_info_fn=lambda _dev: (int(23500 * MIB), total_bytes),
        set_mem_fraction_fn=lambda frac, dev: set_calls.append((frac, dev)),
    )
    assert len(set_calls) == 1
    frac, dev = set_calls[0]
    assert dev == 2
    assert 0.0 < frac <= 0.65
    assert info["effective_cap_mib"] <= 16000.0


def test_gpu_pool_idle_vs_occupied_filtering_and_double_poll(tmp_path: Path) -> None:
    # Poll 1: GPU 0 idle, GPU 1 VRAM occupied (14000 MiB), GPU 2 looks idle on poll 1, GPU 3 idle, GPU 4 idle
    # Poll 2: GPU 2 spikes utilization to 62% -> double-poll must reject GPU 2!
    poll_outputs = iter(
        [
            "\n".join(
                [
                    "0, NVIDIA GeForce RTX 4090, 24564, 120, 24444, 0",
                    "1, NVIDIA GeForce RTX 4090, 24564, 14000, 10564, 2",
                    "2, NVIDIA GeForce RTX 4090, 24564, 200, 24364, 3",
                    "3, NVIDIA GeForce RTX 4090, 24564, 80, 24484, 0",
                    "4, NVIDIA GeForce RTX 4090, 24564, 90, 24474, 1",
                ]
            ),
            "\n".join(
                [
                    "0, NVIDIA GeForce RTX 4090, 24564, 120, 24444, 0",
                    "1, NVIDIA GeForce RTX 4090, 24564, 14000, 10564, 5",
                    "2, NVIDIA GeForce RTX 4090, 24564, 200, 24364, 62",
                    "3, NVIDIA GeForce RTX 4090, 24564, 80, 24484, 0",
                    "4, NVIDIA GeForce RTX 4090, 24564, 90, 24474, 0",
                ]
            ),
        ]
    )
    pool = GPUPool(
        lock_path=tmp_path / "test_gpu_pool.lock",
        poll_interval_s=0.0,
        smi_query_fn=lambda: next(poll_outputs),
    )

    alloc = pool.acquire_all_idle(min_free_mib=16384.0)
    assert alloc.gpu_indices == [0, 3, 4]
    assert alloc.statuses[1].is_idle is False
    assert alloc.statuses[2].is_idle is False

    # All GPUs busy -> ContentionError with diagnostics
    busy_csv = "\n".join(
        [
            "0, NVIDIA GeForce RTX 4090, 24564, 18000, 6564, 80",
            "1, NVIDIA GeForce RTX 4090, 24564, 18000, 6564, 75",
        ]
    )
    busy_pool = GPUPool(
        lock_path=tmp_path / "test_gpu_pool_busy.lock",
        poll_interval_s=0.0,
        smi_query_fn=lambda: busy_csv,
    )
    with pytest.raises(ContentionError, match="GPU 0"):
        busy_pool.acquire_all_idle()

    # Verify parse_nvidia_smi_topo strips ANSI underline/color escapes so find_pix_pairs() finds [(0, 1), (3, 4)]
    ansi_topo = "\n".join(
        [
            "\t\x1b[4mGPU0\x1b[0m\t\x1b[4mGPU1\x1b[0m\t\x1b[4mGPU2\x1b[0m\t\x1b[4mGPU3\x1b[0m\t\x1b[4mGPU4\x1b[0m",
            "\x1b[4mGPU0\x1b[0m\t X  \t\x1b[1;32mPIX\x1b[0m \tSYS \tSYS \tSYS ",
            "\x1b[4mGPU1\x1b[0m\t\x1b[1;32mPIX\x1b[0m \t X  \tSYS \tSYS \tSYS ",
            "\x1b[4mGPU2\x1b[0m\tSYS \tSYS \t X  \tSYS \tSYS ",
            "\x1b[4mGPU3\x1b[0m\tSYS \tSYS \tSYS \t X  \t\x1b[1;32mPIX\x1b[0m ",
            "\x1b[4mGPU4\x1b[0m\tSYS \tSYS \tSYS \t\x1b[1;32mPIX\x1b[0m \t X  ",
        ]
    )
    topo_pool = GPUPool(
        lock_path=tmp_path / "test_gpu_pool_topo.lock",
        topo_query_fn=lambda: ansi_topo,
    )
    assert topo_pool.find_pix_pairs() == [(0, 1), (3, 4)]


def test_heterogeneous_placement_and_modality_sharding() -> None:
    idle5 = [
        GPUStatus(i, "RTX 4090", 24564, 50, 24514, 0) for i in range(5)
    ]
    plan5 = select_heterogeneous_placement(idle5, min_free_mib=18000.0)
    assert plan5.mode == "1plus4_usp"
    assert plan5.encoder_vae_gpu == 0
    assert plan5.dit_gpus == [1, 2, 3, 4]
    assert plan5.heads_per_rank == 14

    # 2 GPUs busy (1, 2) -> 1+2 intra-PIX fallback using (3, 4) + GPU 0 Enc/VAE
    partial = [
        GPUStatus(0, "RTX 4090", 24564, 50, 24514, 0),
        GPUStatus(1, "RTX 4090", 24564, 18000, 6564, 90),
        GPUStatus(2, "RTX 4090", 24564, 18000, 6564, 90),
        GPUStatus(3, "RTX 4090", 24564, 50, 24514, 0),
        GPUStatus(4, "RTX 4090", 24564, 50, 24514, 0),
    ]
    topo = {(3, 4): "PIX", (4, 3): "PIX", (0, 3): "SYS"}
    plan3 = select_heterogeneous_placement(partial, topo=topo, min_free_mib=18000.0)
    assert plan3.mode == "1plus2_pix"
    assert plan3.encoder_vae_gpu == 0
    assert plan3.dit_gpus == [3, 4]
    assert plan3.heads_per_rank == 28

    # Modality-aware sequence sharding replicates text(1)+audio(2) and shards video(0)
    seq = torch.randn(1, 13, 8)  # 2 text + 4 audio + 7 video
    tags = torch.tensor([1, 1, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0])
    sh0, tg0, meta0 = pack_and_shard_modality_sequence(seq, tags, rank=0, world_size=4)
    assert meta0["n_non_video"] == 6
    assert meta0["n_video_shard"] == 2
    assert meta0["pad"] == 1
    assert sh0.shape == (1, 8, 8)
    assert torch.equal(tg0[:6], torch.tensor([1, 1, 2, 2, 2, 2]))


def test_single_gpu_runner_dry_run_and_telemetry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = DeployProfileConfig.from_yaml(PROJECT_ROOT / "configs" / "deploy" / "rtx4090_24gb_int8.yaml")
    runner = SingleGPURunner(cfg, device_index=0)
    dry_out_dir = tmp_path / "test_dry_out"
    res = runner.run_prompt(
        prompt="dry run test",
        prompt_id="test_dry",
        num_frames=120,
        output_dir=dry_out_dir,
        skip_guards=True,
        dry_run=True,
    )
    assert res.status == "dry_run"
    assert res.aligned_num_frames == 124
    assert res.audio_latent_frames == 207
    assert res.telemetry.num_inference_steps == 20

    # In real mode (dry_run=False) on pc_16gb_sim, skip_guards=True ONLY skips GPUPool lock
    # and STILL enforces enforce_16gb_simulation_guard()
    cfg16 = DeployProfileConfig.from_yaml(PROJECT_ROOT / "configs" / "deploy" / "pc_16gb_sim_w4a8.yaml")
    runner16 = SingleGPURunner(cfg16, device_index=0)
    guard_called = {"n": 0}

    def fake_16gb_guard(*args: object, **kwargs: object) -> dict[str, float]:
        guard_called["n"] += 1
        raise ContentionError("simulated contention under skip_guards=True")

    monkeypatch.setattr(
        "minimax_h3_foundry.deploy.single_gpu_runner.enforce_16gb_simulation_guard",
        fake_16gb_guard,
    )
    with pytest.raises(ContentionError, match="simulated contention"):
        runner16.run_prompt(
            prompt="real mode mem guard check",
            output_dir=dry_out_dir,
            skip_guards=True,
            dry_run=False,
        )
    assert guard_called["n"] == 1

    # With skip_mem_guard=True and missing weights, real mode fails loudly with FileNotFoundError
    runner_missing = SingleGPURunner(cfg16, device_index=0, project_root=tmp_path / "empty_proj_root")
    with pytest.raises(FileNotFoundError, match="Missing required MiniMax-H3 model artifacts"):
        runner_missing.run_prompt(
            prompt="missing weights check",
            output_dir=dry_out_dir,
            skip_guards=True,
            skip_mem_guard=True,
            dry_run=False,
        )


def test_block_swap_cpu_first_load_and_ulysses_padding_mask(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    # 1. CPU-first load contract when stage2_block_swap_blocks > 0 on a CUDA target device
    fake_ckpt = tmp_path / "fake_dit_blockswap.safetensors"
    fake_ckpt.parent.mkdir(parents=True, exist_ok=True)
    fake_ckpt.write_bytes(b"stub")
    try:
        toy_dit = _DummyTransformer(num_blocks=4)
        load_devices: list[str] = []
        moved_to_devs: list[str] = []

        class _FakeLoader:
            def load_comfy_transformer(self, ckpt_path: Path, **kwargs: object) -> tuple[nn.Module, object]:
                load_devices.append(str(kwargs.get("device")))
                return toy_dit, types.SimpleNamespace(comfy_quant_meta={"blk0": True})

        monkeypatch.setattr(
            "minimax_h3_foundry.models.checkpoint_io.UnifiedCheckpointLoader",
            _FakeLoader,
        )
        monkeypatch.setattr(
            "minimax_h3_foundry.models.lifecycle_pipeline.UnifiedCheckpointLoader",
            _FakeLoader,
        )
        # Avoid physical CUDA transfer on CPU-only test host while verifying resident/offload split
        orig_to = nn.Module.to

        def spy_to(self_mod: nn.Module, *args: object, **kwargs: object) -> nn.Module:
            dev = args[0] if args else kwargs.get("device")
            if isinstance(dev, torch.device) and dev.type == "cuda":
                moved_to_devs.append(str(dev))
                return self_mod
            if isinstance(dev, str) and dev.startswith("cuda"):
                moved_to_devs.append(dev)
                return self_mod
            return orig_to(self_mod, *args, **kwargs)

        monkeypatch.setattr(nn.Module, "to", spy_to)
        pipe = LifecyclePipeline(
            LifecycleConfig(stage2_block_swap_blocks=2, allow_synthetic_fallback=True),
            model_paths={"dit_checkpoint": str(fake_ckpt)},
            device="cuda:0",
        )
        loaded = pipe._load_transformer_from_cfg(None)
        assert load_devices == ["cpu"]
        assert len(moved_to_devs) >= 2  # Resident blocks 0..1 moved to cuda:0
        assert pipe._block_swap_mgr is not None
        assert pipe._block_swap_mgr._offloaded_indices == [2, 3]
        assert loaded is toy_dit
    finally:
        fake_ckpt.unlink(missing_ok=True)

    # 2. _UlyssesSPAttnProcessor builds explicit padding mask when S_full % world_size != 0
    class _ToyUSPAttn(nn.Module):
        def __init__(self, heads: int = 4, head_dim: int = 4) -> None:
            super().__init__()
            dim = heads * head_dim
            self.head_dim = head_dim
            self.fused_projections = False
            self.to_q = nn.Linear(dim, dim, bias=False)
            self.to_k = nn.Linear(dim, dim, bias=False)
            self.to_v = nn.Linear(dim, dim, bias=False)
            self.norm_q = nn.Identity()
            self.norm_k = nn.Identity()
            self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=False), nn.Identity()])
            self.processor = None

        def set_processor(self, proc: object) -> None:
            self.processor = proc

        def forward(self, hs: torch.Tensor) -> torch.Tensor:
            return self.processor(self, hs)  # type: ignore[misc]

    class _ToyUSPBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = _ToyUSPAttn()

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.attn(hidden_states)

    class _ToyUSPModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer_blocks = nn.ModuleList([_ToyUSPBlock()])
            self.norm_out = nn.Identity()

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            h = self.transformer_blocks[0](hidden_states)
            return self.norm_out(h)

    import torch.distributed as dist

    usp_model = _ToyUSPModel()
    monkeypatch.setattr(
        dist,
        "all_to_all_single",
        lambda out_t, in_t, group=None: out_t.copy_(in_t),
    )
    monkeypatch.setattr(
        dist,
        "all_gather",
        lambda out_list, in_t, group=None: [o.copy_(in_t) for o in out_list],
    )
    captured_masks: list[torch.Tensor | None] = []
    orig_sdpa = torch.nn.functional.scaled_dot_product_attention

    def spy_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: object) -> torch.Tensor:
        captured_masks.append(kwargs.get("attn_mask"))  # type: ignore[arg-type]
        return orig_sdpa(q, k, v, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", spy_sdpa)

    wrap_transformer_for_ulysses_sp(usp_model, usp_group=object(), usp_rank=0, usp_world_size=2)
    # Odd S_full = 7 -> padded to 8 -> S_local = 4 -> pad_mask shape (1, 1, 1, 8) with last token False
    out_usp = usp_model(torch.randn(1, 7, 16))
    assert out_usp.shape == (1, 7, 16)
    assert len(captured_masks) == 1 and isinstance(captured_masks[0], torch.Tensor)
    pm = captured_masks[0]
    assert pm.shape == (1, 1, 1, 8)
    assert bool(pm[0, 0, 0, :7].all()) is True
    assert bool(pm[0, 0, 0, 7].item()) is False

    # Also verify use_fp8_all_to_all=True exchanges per-rank scales via dist.all_gather
    gathered_scale_calls: list[int] = []

    def spy_all_gather(out_list: list[torch.Tensor], in_t: torch.Tensor, group: object = None) -> None:
        if in_t.numel() == 1:
            gathered_scale_calls.append(len(out_list))
            out_list[0].copy_(in_t)
            if len(out_list) > 1:
                out_list[1].copy_(in_t * 2.0)
        else:
            for o in out_list:
                o.copy_(in_t)

    monkeypatch.setattr(dist, "all_gather", spy_all_gather)
    wrap_transformer_for_ulysses_sp(
        usp_model, usp_group=object(), usp_rank=0, usp_world_size=2, use_fp8_all_to_all=True
    )
    out_fp8 = usp_model(torch.randn(1, 7, 16))
    assert out_fp8.shape == (1, 7, 16) and torch.isfinite(out_fp8).all()
    assert len(gathered_scale_calls) == 4  # q, k, v seq->head + attn_out head->seq


def test_telemetry_pre_cuda_init_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Natural live-host call (before any CUDA tensor allocation) must never raise
    reset_cuda_peak_stats([0])
    live_stats = get_cuda_vram_stats_mib(0)
    assert set(live_stats.keys()) == {
        "allocated_mib",
        "reserved_mib",
        "max_allocated_mib",
        "max_reserved_mib",
        "free_mib",
        "total_mib",
    }
    tracker_live = TelemetryTracker([0])
    tracker_live.begin_run()
    with tracker_live.track_stage(1):
        pass
    rec_live = tracker_live.end_run(height=64, width=64, num_frames=16, num_inference_steps=2)
    assert rec_live.stage1_vram_peak_mib >= 0.0

    # 2. Explicit pre-CUDA-init contract: is_available() == True and is_initialized() == False
    def _forbid(*args: object, **kwargs: object) -> None:
        raise AssertionError("CUDA query/reset must not execute when torch.cuda.is_initialized() is False")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", _forbid)
    monkeypatch.setattr(torch.cuda, "mem_get_info", _forbid)
    monkeypatch.setattr(torch.cuda, "synchronize", _forbid)

    reset_cuda_peak_stats([0, 1])
    assert get_cuda_vram_stats_mib(0) == {
        "allocated_mib": 0.0,
        "reserved_mib": 0.0,
        "max_allocated_mib": 0.0,
        "max_reserved_mib": 0.0,
        "free_mib": 0.0,
        "total_mib": 0.0,
    }
    tracker = TelemetryTracker([0, 1])
    tracker.begin_run()
    with tracker.track_stage(1):
        pass
    rec = tracker.end_run(height=64, width=64, num_frames=16, num_inference_steps=2)
    assert rec.stage1_vram_peak_mib == 0.0

    # 3. PyTorch 2.9+ RuntimeError guard when allocator on device idx is uninitialized
    def _raise_runtime(*args: object, **kwargs: object) -> None:
        raise RuntimeError("Invalid device argument")

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", _raise_runtime)
    monkeypatch.setattr(torch.cuda, "mem_get_info", _raise_runtime)
    reset_cuda_peak_stats([0])
    assert get_cuda_vram_stats_mib(0)["total_mib"] == 0.0


def test_decode_av_casts_video_latents_to_video_vae_dtype_and_keeps_audio_fp32() -> None:
    from minimax_h3_foundry.models.lifecycle_pipeline import LatentPair

    vvae = _DummyVideoVAE().to(dtype=torch.float16)
    avae = _DummyAudioVAE().to(dtype=torch.bfloat16)
    pipe = LifecyclePipeline(
        LifecycleConfig(audio_vae_dtype="float32", stage3_tiled_video_vae=False),
        video_vae=vvae,
        audio_vae=avae,
        device="cpu",
    )
    lp = LatentPair(
        video_latents=torch.zeros((1, 24, 2, 4, 4), dtype=torch.float32),
        audio_latents=torch.zeros((2, 32, 8), dtype=torch.float32),
        num_frames=8,
        num_latent_frames=2,
        num_audio_latents=8,
        height=64,
        width=64,
    )
    av_out = pipe.decode_av(lp)
    assert vvae.observed_input_dtype == torch.float16
    assert avae.observed_param_dtype == torch.float32
    assert avae.observed_input_dtype == torch.float32
    assert av_out.video_tensor is not None and av_out.video_tensor.dtype == torch.float32
    assert av_out.audio_tensor is not None and av_out.audio_tensor.dtype == torch.float32
