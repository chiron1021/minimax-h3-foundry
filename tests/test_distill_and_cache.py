"""Contract & regression tests for cache-vs-4step conflict, VEDA audio exemption, dual shift=12/3, and tri-role D-DMD."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from minimax_h3_foundry.deploy.single_gpu_runner import DeployProfileConfig
from minimax_h3_foundry.models.lifecycle_pipeline import LifecycleConfig, LifecyclePipeline
from minimax_h3_foundry.distill.ddmd_rcm_trainer import (
    DDMDRCMConfig,
    DDMDRCMTrainer,
    compute_av_contrastive_guidance,
    compute_finite_diff_rcm_loss,
    compute_nested_nfe_grid,
)
from minimax_h3_foundry.distill.sparse_cache import (
    DualSpectrumCacheManager,
    SparseAndCacheConfig,
    VEDAModalityAwareAttention,
    pack_modality_tile_aligned,
    unpack_modality_tile_aligned,
)
from minimax_h3_foundry.distill.turbo_lora import (
    TurboLoraConfig,
    TurboLoraLoader,
    build_aligned_turbo_schedules,
    remap_lora_key,
)


@pytest.mark.parametrize("steps", [1, 2, 4])
@pytest.mark.parametrize("cache_mode", ["easycache", "magcache", "taylorseer", "dual_spectrum"])
def test_fewstep_cache_conflict_raises_value_error(steps: int, cache_mode: str) -> None:
    with pytest.raises(ValueError, match="incompatible with few-step"):
        SparseAndCacheConfig(num_inference_steps=steps, cache_mode=cache_mode)

    prof = DeployProfileConfig(
        inference={"num_inference_steps": steps, "guidance_distilled_no_cfg": True},
        acceleration={"cache_mode": cache_mode},
    )
    with pytest.raises(ValueError, match="cache_mode"):
        prof.validate_invariants()


def test_fewstep_cache_allows_none_or_explicit_ablation_override() -> None:
    cfg_safe = SparseAndCacheConfig(num_inference_steps=4, cache_mode="none")
    assert cfg_safe.cache_mode == "none"

    cfg_ablation = SparseAndCacheConfig(
        num_inference_steps=4,
        cache_mode="easycache",
        allow_unsafe_cache_on_fewstep=True,
    )
    assert cfg_ablation.cache_mode == "easycache"

    # Also verify 50-layer cross-layer K/V cache OOM guard
    with pytest.raises(ValueError, match="46.68 GB OOM"):
        SparseAndCacheConfig(num_inference_steps=20, cache_mode="dual_spectrum", cache_kv_across_layers=True)
    with pytest.raises(ValueError, match="recompute_kv_layerwise=True"):
        SparseAndCacheConfig(num_inference_steps=20, cache_mode="dual_spectrum", recompute_kv_layerwise=False)


def test_veda_audio_token_sparse_attention_exemption() -> None:
    torch.manual_seed(13)
    # Interleaved [video, text, audio, video, ...] sequence
    bsz, heads, seq_len, head_dim = 1, 2, 300, 16
    tags = torch.zeros((seq_len,), dtype=torch.long)
    tags[:10] = 1   # text
    tags[10:22] = 2 # audio
    # Remaining 278 tokens are video (tag == 0)

    # Verify tile-aligned pack & unpack roundtrip
    seq_tensor = torch.randn(bsz, seq_len, heads * head_dim)
    layout = pack_modality_tile_aligned(seq_tensor, tags, text_audio_align=64, video_align=128)
    assert layout.text_audio_border_end == 64
    assert (layout.video_slice.stop - layout.video_slice.start) == 278
    assert layout.packed_states.shape[1] == 64 + 384  # 278 padded to multiple of 128 = 384
    restored = unpack_modality_tile_aligned(layout.packed_states, layout)
    assert torch.equal(restored, seq_tensor)

    # Verify Audio & Text rows receive exact dense attention (matching full SDPA) even with video_sparsity=0.8
    q = torch.randn(bsz, heads, seq_len, head_dim)
    k = torch.randn(bsz, heads, seq_len, head_dim)
    v = torch.randn(bsz, heads, seq_len, head_dim)

    cfg = SparseAndCacheConfig(
        attention_backend="veda_modality_aware",
        cache_mode="none",
        num_inference_steps=20,
        video_sparsity=0.8,
        block_size=64,
    )
    veda = VEDAModalityAwareAttention(cfg)
    out_veda = veda(q, k, v, token_tags=tags)
    out_dense = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=False)

    # Zone B (text=1, audio=2) must match full dense SDPA closely
    ta_mask = (tags == 1) | (tags == 2)
    assert torch.allclose(out_veda[:, :, ta_mask, :], out_dense[:, :, ta_mask, :], atol=1e-4)

    # Zone B2: perturbing an audio Value token MUST propagate to Video queries (audio keys are never dropped)
    v_pert = v.clone()
    v_pert[:, :, 15, :] += 50.0  # audio token
    out_veda_pert = veda(q, k, v_pert, token_tags=tags)
    vid_diff = (out_veda_pert[:, :, tags == 0, :] - out_veda[:, :, tags == 0, :]).abs().max().item()
    assert vid_diff > 1e-3


def test_veda_chunked_execution_avoids_4d_mask_and_lifecycle_fires_dual_spectrum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(19)
    # n_vid = 320 -> exercises FlexAttention BlockMask.from_kv_blocks without any dense 4D mask
    bsz, heads, seq_len, head_dim = 1, 2, 340, 16
    tags = torch.zeros((seq_len,), dtype=torch.long)
    tags[:10] = 1
    tags[10:20] = 2
    n_vid = int((tags == 0).sum().item())
    s_pad_expected = 64 + 384

    from torch.nn.attention.flex_attention import BlockMask

    observed_sdpa_calls: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...] | None]] = []
    observed_block_masks: list[tuple[tuple[int, ...], tuple[int, int] | None]] = []
    observed_flex_calls: list[tuple[tuple[int, ...], tuple[int, ...], bool]] = []
    orig_sdpa = F.scaled_dot_product_attention
    orig_from_kv = BlockMask.from_kv_blocks

    def spy_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: object) -> torch.Tensor:
        mask = kwargs.get("attn_mask")
        mask_shape = tuple(mask.shape) if isinstance(mask, torch.Tensor) else None
        if mask is not None and isinstance(mask, torch.Tensor):
            # Never allocate a global (B, H, n_vid, s_pad) 4D dense attention bias!
            assert not (mask.shape[-2] == n_vid and mask.shape[-1] == s_pad_expected)
            assert mask.shape[-2] <= 4 * 64
        observed_sdpa_calls.append((tuple(q.shape), tuple(k.shape), mask_shape))
        return orig_sdpa(q, k, v, **kwargs)

    def spy_from_kv(kv_num_blocks: torch.Tensor, kv_indices: torch.Tensor, *args: object, **kwargs: object) -> BlockMask:
        bm = orig_from_kv(kv_num_blocks, kv_indices, *args, **kwargs)
        observed_block_masks.append((tuple(kv_indices.shape), kwargs.get("seq_lengths")))  # type: ignore[arg-type]
        return bm

    from minimax_h3_foundry.distill import sparse_cache as sc_mod

    orig_get_flex = sc_mod._get_flex_attention_fn

    def spy_get_flex(*, compiled: bool = False):  # type: ignore[no-untyped-def]
        fn = orig_get_flex(compiled=compiled)

        def _wrapped(q_f: torch.Tensor, k_f: torch.Tensor, v_f: torch.Tensor, **kw: object) -> torch.Tensor:
            observed_flex_calls.append((tuple(q_f.shape), tuple(k_f.shape), isinstance(kw.get("block_mask"), BlockMask)))
            return fn(q_f, k_f, v_f, **kw)

        return _wrapped

    monkeypatch.setattr(F, "scaled_dot_product_attention", spy_sdpa)
    monkeypatch.setattr(BlockMask, "from_kv_blocks", spy_from_kv)
    monkeypatch.setattr(sc_mod, "_get_flex_attention_fn", spy_get_flex)

    veda = VEDAModalityAwareAttention(
        SparseAndCacheConfig(attention_backend="veda_modality_aware", video_sparsity=0.75, block_size=64)
    )
    q = torch.randn(bsz, heads, seq_len, head_dim)
    k = torch.randn(bsz, heads, seq_len, head_dim)
    v = torch.randn(bsz, heads, seq_len, head_dim)
    out = veda(q, k, v, token_tags=tags)
    assert out.shape == q.shape and torch.isfinite(out).all()
    # Zone B1 [Text|Audio] stays 100% dense SDPA (q_len=20, k_len=340, no mask); Video uses BlockMask + flex_attention
    assert len(observed_sdpa_calls) == 1
    assert observed_sdpa_calls[0][0][-2] == 20
    assert observed_sdpa_calls[0][1][-2] == seq_len
    assert observed_sdpa_calls[0][2] is None
    assert len(observed_block_masks) == 1
    assert len(observed_flex_calls) == 1 and observed_flex_calls[0][2] is True

    # Also check pad_vid > 0 uses BlockMask + flex_attention cleanly (no dense 4D mask)
    observed_sdpa_calls.clear()
    observed_block_masks.clear()
    observed_flex_calls.clear()
    out_pad = veda(q[:, :, :310, :], k[:, :, :310, :], v[:, :, :310, :], token_tags=tags[:310])
    assert out_pad.shape == (bsz, heads, 310, head_dim) and torch.isfinite(out_pad).all()
    assert len(observed_sdpa_calls) == 1 and observed_sdpa_calls[0][2] is None
    assert len(observed_block_masks) == 1 and len(observed_flex_calls) == 1

    # Verify DualSpectrum fires BOTH "audio_micro_pass" (with h_vid_in cache) AND "full_skip" (forecast_hidden_states)
    actions_seen: list[str] = []
    micro_pass_layer_calls: list[int] = []
    forecast_calls: list[str] = []
    recorded_calls: list[int] = []

    orig_decide = DualSpectrumCacheManager.decide_step_action
    orig_micro = DualSpectrumCacheManager.run_audio_micro_pass_layer
    orig_forecast = DualSpectrumCacheManager.forecast_hidden_states
    orig_record = DualSpectrumCacheManager.record_step_state

    def spy_decide(self_mgr: DualSpectrumCacheManager, step_idx: int) -> str:
        act = orig_decide(self_mgr, step_idx)
        actions_seen.append(act)
        return act

    def spy_micro(self_mgr: DualSpectrumCacheManager, *args: object, **kwargs: object) -> torch.Tensor:
        micro_pass_layer_calls.append(1)
        return orig_micro(self_mgr, *args, **kwargs)  # type: ignore[arg-type]

    def spy_forecast(self_mgr: DualSpectrumCacheManager, device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
        forecast_calls.append(str(dtype))
        return orig_forecast(self_mgr, device, dtype)

    def spy_record(
        self_mgr: DualSpectrumCacheManager,
        hidden_states: torch.Tensor,
        tok_tags: torch.Tensor,
        **kwargs: object,
    ) -> tuple[float, float]:
        recorded_calls.append(int(tok_tags.numel()))
        return orig_record(self_mgr, hidden_states, tok_tags, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(DualSpectrumCacheManager, "decide_step_action", spy_decide)
    monkeypatch.setattr(DualSpectrumCacheManager, "run_audio_micro_pass_layer", spy_micro)
    monkeypatch.setattr(DualSpectrumCacheManager, "forecast_hidden_states", spy_forecast)
    monkeypatch.setattr(DualSpectrumCacheManager, "record_step_state", spy_record)

    class _ToyMicroAttn(nn.Module):
        def __init__(self, dim: int = 16, head_dim_v: int = 8) -> None:
            super().__init__()
            self.head_dim = head_dim_v
            self.to_q = nn.Linear(dim, dim, bias=False)
            self.to_k = nn.Linear(dim, dim, bias=False)
            self.to_v = nn.Linear(dim, dim, bias=False)
            self.norm_q = nn.Identity()
            self.norm_k = nn.Identity()
            self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=False), nn.Identity()])

    class _ToyMicroBlock(nn.Module):
        def __init__(self, dim: int = 16) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(dim)
            self.norm2 = nn.LayerNorm(dim)
            self.attn = _ToyMicroAttn(dim=dim, head_dim_v=8)
            self.ff = nn.Linear(dim, dim, bias=False)

        def adaln_proj(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
            z = torch.zeros((temb.shape[0] * 3, 16), dtype=temb.dtype, device=temb.device)
            return z, z, z, z, z, z

        def forward(self, hs: torch.Tensor) -> torch.Tensor:
            return hs

    class _ToyDualSpecDiT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.nfe = 0
            self.transformer_blocks = nn.ModuleList([_ToyMicroBlock(16)])
            self.context_embedder = nn.Linear(5120, 16, bias=False)
            self.token_refiner = nn.Identity()
            self.audio_proj_in = nn.Linear(32, 16, bias=False)
            self.time_embedder = nn.Linear(16, 16, bias=False)
            self.audio_proj_out = nn.Linear(16, 32, bias=True)
            with torch.no_grad():
                self.audio_proj_out.weight.zero_()
                self.audio_proj_out.bias.fill_(2.0)

        def time_proj(self, t: torch.Tensor) -> torch.Tensor:
            return torch.zeros((t.shape[0], 16), dtype=torch.float32, device=t.device)

        def rope(self, pos_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            n = pos_ids.shape[0]
            return torch.ones((n, 8), dtype=torch.float32), torch.zeros((n, 8), dtype=torch.float32)

        def norm_out(self, h: torch.Tensor, temb: torch.Tensor, t_idx: torch.Tensor) -> torch.Tensor:
            return h

        def forward(
            self,
            *,
            hidden_states: torch.Tensor,
            audio_hidden_states: torch.Tensor,
            token_tags: torch.Tensor | None = None,
            **kwargs: object,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            seq_total = int(token_tags.numel()) if token_tags is not None else 10
            # Invoke block[0] so LifecyclePipeline's h_vid_in snap pre-hook populates cached_h_vid_blocks
            _ = self.transformer_blocks[0](torch.zeros((1, seq_total, 16), dtype=torch.float32))
            self.nfe += 1
            aud_val = 1.0 if self.nfe == 1 else 2.0
            return torch.ones_like(hidden_states), torch.full_like(audio_hidden_states, aud_val)

    dit = _ToyDualSpecDiT()
    pipe = LifecyclePipeline(
        LifecycleConfig(
            num_inference_steps=6,
            short_edge=64,
            max_pixels=64 * 64,
            allow_synthetic_fallback=True,
        ),
        transformer=dit,
        device="cpu",
    )
    cond = pipe.encode_conditions("cache spy")
    lat = pipe.denoise_latents(
        cond,
        num_frames=22,
        height=64,
        width=64,
        step_cfg={"attention_backend": "sdpa", "cache_mode": "dual_spectrum"},
    )
    assert len(recorded_calls) == 6
    assert "audio_micro_pass" in actions_seen
    assert "full_skip" in actions_seen
    assert len(micro_pass_layer_calls) >= 1
    assert len(forecast_calls) >= 2
    assert dit.nfe == 2
    assert lat.metadata["nfe_executed"] == dit.nfe + len(micro_pass_layer_calls) < 6


def test_dual_spectrum_layerwise_micro_pass_and_step_decision() -> None:
    cfg = SparseAndCacheConfig(
        attention_backend="veda_modality_aware",
        cache_mode="dual_spectrum",
        num_inference_steps=20,
        video_cache_thresh=0.1,
        audio_cache_thresh=0.05,
    )
    mgr = DualSpectrumCacheManager(cfg)
    tags = torch.tensor([1, 1, 2, 2, 0, 0, 0, 0])
    h0 = torch.ones(1, 8, 16)
    mgr.record_step_state(h0, tags)
    assert mgr.decide_step_action(0) == "full_compute"

    # Video barely changes (delta < 0.1) while audio changes significantly (delta > 0.05)
    h1 = h0.clone()
    h1[:, tags == 2, :] += 0.25
    mgr.record_step_state(h1, tags)
    h2 = h1.clone()
    h2[:, tags == 2, :] += 0.25
    mgr.record_step_state(h2, tags)
    assert mgr.decide_step_action(2) == "audio_micro_pass"

    # Layer-wise micro pass recomputes K/V for 1 layer and returns updated TA states
    norm1 = nn.LayerNorm(16)
    proj_k = nn.Linear(16, 16, bias=False)
    proj_v = nn.Linear(16, 16, bias=False)
    out_ta = mgr.run_audio_micro_pass_layer(
        h2[:, tags == 0, :],
        h2[:, tags != 0, :],
        norm1=norm1,
        to_k_vid_fn=proj_k,
        to_v_vid_fn=proj_v,
        ta_block_fn=lambda h_ta, k_vid, v_vid: h_ta + k_vid.mean(dim=1, keepdim=True) + v_vid.mean(dim=1, keepdim=True),
    )
    assert out_ta.shape == (1, 4, 16)


def test_dual_shift_12_and_3_alignment_and_turbo_lora_merge_unmerge() -> None:
    cfg = TurboLoraConfig(steps=8, video_shift=12.0, audio_shift=3.0)
    sched = build_aligned_turbo_schedules(cfg.steps, video_shift=cfg.video_shift, audio_shift=cfg.audio_shift)
    assert sched["video_sigmas"].shape == (9,)
    assert sched["audio_sigmas"].shape == (9,)
    assert sched["video_timesteps"].shape == (8,)
    assert sched["audio_timesteps"].shape == (8,)
    assert sched["video_sigmas"][0].item() == pytest.approx(1.0)
    assert sched["video_sigmas"][-1].item() == pytest.approx(0.0)
    assert sched["audio_sigmas"][-1].item() == pytest.approx(0.0)
    # Higher shift=12.0 keeps video sigmas strictly higher at intermediate steps than shift=3.0
    assert (sched["video_sigmas"][1:-1] > sched["audio_sigmas"][1:-1]).all()

    assert remap_lora_key("diffusion_model.blocks.0.attn.out_proj.lora_down.weight") == (
        "transformer_blocks.0.attn.to_out.0.lora_A.weight"
    )

    model = nn.Module()
    model.to_q = nn.Linear(8, 8, bias=False)
    orig_w = model.to_q.weight.detach().clone()

    lora_sd = {
        "to_q.lora_down.weight": torch.ones(2, 8) * 0.25,
        "to_q.lora_up.weight": torch.ones(8, 2) * 0.5,
        "to_q.alpha": torch.tensor(2.0),
    }
    loader = TurboLoraLoader()
    info = loader.merge_lora_weights(model, lora_sd, scale=1.0)
    assert info["merged_layers"] == 1
    assert not torch.allclose(model.to_q.weight, orig_w)

    restored = loader.unmerge_lora_weights(model)
    assert restored == 1
    assert torch.allclose(model.to_q.weight, orig_w, atol=1e-6)

    # Fused Comfy qkv_proj split + mlp.fc1 [gate;val]->[val;gate] + reversible runtime QuantizedLinear adapters
    from minimax_h3_foundry.quant.ptq_engine import PTQEngine, QuantConfig

    class _ToyFusedBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            eng = PTQEngine(QuantConfig(mode="int8_convrot", rotation_block_size=32))
            self.to_q = eng.quantize_linear(nn.Linear(32, 16, bias=False), name="to_q")
            self.to_k = eng.quantize_linear(nn.Linear(32, 16, bias=False), name="to_k")
            self.to_v = nn.Linear(32, 16, bias=False)
            self.proj = eng.quantize_linear(nn.Linear(32, 32, bias=False), name="proj")

    class _ToyTransformerForLoRA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            blk = _ToyFusedBlock()
            attn = nn.Module()
            attn.to_q, attn.to_k, attn.to_v = blk.to_q, blk.to_k, blk.to_v
            net = nn.ModuleList([nn.Module()])
            net[0].proj = blk.proj
            ff = nn.Module()
            ff.net = net
            tb = nn.Module()
            tb.attn, tb.ff = attn, ff
            self.transformer_blocks = nn.ModuleList([tb])

    t_model = _ToyTransformerForLoRA()
    tb0 = t_model.transformer_blocks[0]
    x_probe = torch.randn(1, 3, 32)
    with torch.no_grad():
        q_base = tb0.attn.to_q(x_probe)
        v_base = tb0.attn.to_v(x_probe)
        fc1_base = tb0.ff.net[0].proj(x_probe)

    a_qkv = torch.ones(2, 32) * 0.1
    b_qkv = torch.cat([torch.full((16, 2), 0.2), torch.full((16, 2), 0.4), torch.full((16, 2), 0.6)], dim=0)
    a_fc1 = torch.ones(2, 32) * 0.1
    b_fc1 = torch.cat([torch.full((16, 2), 1.0), torch.full((16, 2), 3.0)], dim=0)  # [gate; value]
    comfy_lora = {
        "diffusion_model.blocks.0.attn.qkv_proj.lora_down.weight": a_qkv,
        "diffusion_model.blocks.0.attn.qkv_proj.lora_up.weight": b_qkv,
        "diffusion_model.blocks.0.mlp.fc1.lora_down.weight": a_fc1,
        "diffusion_model.blocks.0.mlp.fc1.lora_up.weight": b_fc1,
    }
    lora_loader = TurboLoraLoader()
    m_info = lora_loader.merge_lora_weights(t_model, comfy_lora, qkv_layout="stacked", num_heads=2, head_dim=8)
    assert m_info["merged_layers"] == 4
    with torch.no_grad():
        q_merged = tb0.attn.to_q(x_probe)
        v_merged = tb0.attn.to_v(x_probe)
        fc1_merged = tb0.ff.net[0].proj(x_probe)
    assert not torch.allclose(q_merged, q_base)
    assert not torch.allclose(v_merged, v_base)
    # Swapped fc1 delta: first 16 rows got 3.0 (value), last 16 rows got 1.0 (gate)
    fc1_delta = fc1_merged - fc1_base
    assert fc1_delta[..., :16].abs().mean() > fc1_delta[..., 16:].abs().mean() * 2.0

    # Reversible unmerge clears both QuantizedLinear runtime adapters and nn.Linear deltas
    lora_loader.unmerge_lora_weights(t_model)
    with torch.no_grad():
        assert torch.allclose(tb0.attn.to_q(x_probe), q_base, atol=1e-6)
        assert torch.allclose(tb0.attn.to_v(x_probe), v_base, atol=1e-6)
        assert torch.allclose(tb0.ff.net[0].proj(x_probe), fc1_base, atol=1e-6)


class _DummyTriRoleDiT(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)
        self.aud_proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        x_vid: torch.Tensor,
        x_aud: torch.Tensor,
        t_vid: torch.Tensor,
        cond: object = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t_scale = (1.0 + t_vid.view(-1, 1, 1))
        v = self.to_out(F.silu(self.to_q(x_vid) * t_scale))
        a = self.aud_proj(x_aud) + 0.1 * v.mean(dim=1, keepdim=True)
        return v, a


def test_tri_role_shared_base_ddmd_toggling_and_train_step() -> None:
    torch.manual_seed(17)
    base_model = _DummyTriRoleDiT(dim=16)
    ref_model = copy.deepcopy(base_model)

    cfg = DDMDRCMConfig(
        nfe_grid=(4, 8),
        student_lora_rank=4,
        critic_lora_rank=2,
        ttur_ratio=2,
        vram_budget_gib=20.8,
    )
    grid = compute_nested_nfe_grid(20, (4, 8))
    assert grid[4] == [0, 5, 10, 15, 20]
    assert len(grid[8]) == 9 and grid[8][0] == 0 and grid[8][-1] == 20
    assert grid[8] == sorted(grid[8]) and len(set(grid[8])) == 9
    assert set(grid[4]).issubset(set(grid[8]))

    trainer = DDMDRCMTrainer(base_model, cfg)
    # Give student_b and critic_b distinct non-zero values to verify role isolation
    with torch.no_grad():
        for m in trainer.role_manager.lora_modules:
            m.student_b.fill_(0.05)
            m.critic_b.fill_(-0.08)

    x_vid = torch.randn(1, 6, 16)
    x_aud = torch.randn(1, 4, 16)
    t_vid = torch.tensor([0.5])

    # teacher_off MUST match frozen ref_model bit-for-bit (single shared base, zero extra weights)
    with trainer.role_manager.use_role("teacher_off"), torch.no_grad():
        v_t, a_t = base_model(x_vid, x_aud, t_vid)
        v_ref, a_ref = ref_model(x_vid, x_aud, t_vid)
    assert torch.allclose(v_t, v_ref, atol=1e-6)
    assert torch.allclose(a_t, a_ref, atol=1e-6)

    with trainer.role_manager.use_role("student"), torch.no_grad():
        v_s, _ = base_model(x_vid, x_aud, t_vid)
    with trainer.role_manager.use_role("critic"), torch.no_grad():
        v_c, _ = base_model(x_vid, x_aud, t_vid)
    assert not torch.allclose(v_s, v_t)
    assert not torch.allclose(v_c, v_s)

    # Frame cap guard (22..39f at 480p)
    with pytest.raises(ValueError, match="22..39"):
        trainer.validate_latent_batch({"num_frames": 124})

    # Finite-diff rCM and AV contrastive guidance checks
    rcm_val = compute_finite_diff_rcm_loss(lambda xv, tt: base_model(xv, x_aud, tt)[0], x_vid, t_vid)
    assert torch.isfinite(rcm_val)
    g_v, g_a = compute_av_contrastive_guidance(
        lambda xv, xa, c: base_model(xv, xa, t_vid, c),
        x_vid,
        x_aud,
        torch.roll(x_aud, 2, dims=1),
        None,
    )
    assert g_v.shape == x_vid.shape and g_a.shape == x_aud.shape

    # One full TTUR train_step on tiny dummy 22f latent batch
    batch = {
        "num_frames": 22,
        "num_latent_frames": 6,
        "x_vid": x_vid,
        "x_aud": x_aud,
        "t_vid": t_vid,
        "sigma_vid": torch.tensor([0.75]),
        "sigma_aud": torch.tensor([0.50]),
    }
    metrics = trainer.train_step(lambda m, xv, xa, tt, c: m(xv, xa, tt, c), batch)
    assert metrics["student_loss"] >= 0.0
    assert metrics["critic_loss"] >= 0.0
    assert metrics["rcm_loss"] >= 0.0


def test_sageattn2_unavailable_falls_back_to_dense_sdpa_not_sparse_veda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When sageattention is not installed, `sageattn2` must fall back to dense SDPA (never 75%-sparse VEDA)."""
    from minimax_h3_foundry.distill import sparse_cache as sc_mod

    monkeypatch.setattr(sc_mod, "has_sageattention", lambda: False)
    torch.manual_seed(23)
    bsz, heads, seq_len, head_dim = 1, 2, 260, 16
    tags = torch.zeros((seq_len,), dtype=torch.long)
    tags[:8] = 1
    tags[8:16] = 2

    q = torch.randn(bsz, heads, seq_len, head_dim)
    k = torch.randn(bsz, heads, seq_len, head_dim)
    v = torch.randn(bsz, heads, seq_len, head_dim)

    cfg = SparseAndCacheConfig(
        attention_backend="sageattn2",
        cache_mode="none",
        num_inference_steps=20,
        video_sparsity=0.75,
    )
    attn = VEDAModalityAwareAttention(cfg)
    out = attn(q, k, v, token_tags=tags)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    assert torch.allclose(out, ref, atol=1e-6)


def test_easycache_prevents_runaway_consecutive_skips_and_protects_final_steps() -> None:
    """EasyCache must use 0th-order hold, cap consecutive skips, and protect final refinement steps."""
    cfg = SparseAndCacheConfig(
        attention_backend="sdpa",
        cache_mode="easycache",
        num_inference_steps=20,
        video_cache_thresh=0.08,
        max_consecutive_skips=1,
        protect_final_steps=2,
    )
    mgr = DualSpectrumCacheManager(cfg)
    tags = torch.tensor([0, 0, 0, 2], dtype=torch.long)
    s0 = torch.tensor([[[10.0, 0.0], [10.0, 0.0], [10.0, 0.0], [1.0, 0.0]]])
    s1 = torch.tensor([[[10.3, 0.0], [10.3, 0.0], [10.3, 0.0], [1.0, 0.0]]])  # rel delta ~ 0.03 < 0.08
    mgr.record_step_state(s0, tags, action="full_compute")
    mgr.record_step_state(s1, tags, action="full_compute")

    # Step 2 can skip once, using 0th-order hold (equals s1, NOT extrapolated 10.6!)
    assert mgr.decide_step_action(2) == "full_skip"
    fc = mgr.forecast_hidden_states("cpu", torch.float32)
    assert torch.allclose(fc, s1)

    # After recording the skipped step, step 3 MUST force full_compute (no runaway consecutive skips!)
    mgr.record_step_state(fc, tags, action="full_skip")
    assert mgr.decide_step_action(3) == "full_compute"

    # Even right after a stable full_compute, final 2 steps (18, 19) MUST run full_compute
    mgr.record_step_state(s1 * 1.01, tags, action="full_compute")
    assert mgr.decide_step_action(18) == "full_compute"
    assert mgr.decide_step_action(19) == "full_compute"


