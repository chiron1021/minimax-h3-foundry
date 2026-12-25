"""Contract & regression tests for MiniMax-H3 geometry, AdaLN-MSVD/LUT, modality tags, and 20-NFE no-CFG."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

from minimax_h3_foundry.models.adaln_pruner import (
    AdaLNMSVDConfig,
    AdaLNMSVDProjection,
    compute_manifold_svd,
    measure_adaln_msvd_error,
    prune_adaln_to_lookup_table,
    prune_transformer_adaln_msvd,
    sample_temb_manifold,
)
from minimax_h3_foundry.models.checkpoint_io import (
    MINIMAX_H3_CONFIG,
    MINIMAX_H3_MODALITY_NUM,
    AdalnTableModulation,
    TimestepPassthrough,
    UnifiedCheckpointLoader,
    convert_minimax_h3_state_dict,
    dequantize_comfy_tensor,
    parse_comfy_quant_metadata,
    split_qkv_weight,
)
from minimax_h3_foundry.models.lifecycle_pipeline import (
    MINIMAX_H3_AUDIO_TAG,
    MINIMAX_H3_TEXT_TAG,
    MINIMAX_H3_VIDEO_TAG,
    LifecycleConfig,
    LifecyclePipeline,
    align_num_frames,
    audio_latent_num_frames,
    resolve_canvas_size,
    validate_single_pass_no_cfg,
    video_latent_num_frames,
)
from minimax_h3_foundry.models.text_encoder_adapter import (
    MIN_QWEN3VL_HIDDEN_LAYERS,
    MINIMAX_H3_TEXT_DIM,
    MINIMAX_H3_TEXT_ENCODER_LAYER,
    ConditioningAdapter,
    detect_qwen3vl_hidden_size,
    mc_ara_distillation_loss,
    validate_qwen3vl_layer_contract,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _TinyTimeProj(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        freqs = torch.linspace(1.0, 8.0, dim // 2, dtype=torch.float32)
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        angles = t.to(torch.float32).unsqueeze(-1) * self.freqs.unsqueeze(0)
        return torch.cat([angles.sin(), angles.cos()], dim=-1)


class _TinyTimeEmbedder(nn.Module):
    def __init__(self, in_dim: int = 16, embed_dim: int = 32) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(in_dim, embed_dim)
        self.linear_2 = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(torch.nn.functional.silu(self.linear_1(x)))


class _TinyAdaLNProj(nn.Module):
    def __init__(self, time_embed_dim: int = 32, hidden_size: int = 16) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.linear = nn.Linear(time_embed_dim, 6 * MINIMAX_H3_MODALITY_NUM * hidden_size)

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = self.linear(torch.nn.functional.silu(temb.float()).to(self.linear.weight.dtype))
        return out.view(-1, 6 * self.hidden_size).chunk(6, dim=-1)


class _TinyBlock(nn.Module):
    def __init__(self, time_embed_dim: int = 32, hidden_size: int = 16) -> None:
        super().__init__()
        self.adaln_proj = _TinyAdaLNProj(time_embed_dim, hidden_size)


class _TinyNormOut(nn.Module):
    def __init__(self, hidden_size: int = 16, time_embed_dim: int = 32) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=1e-5)
        self.linear = nn.Linear(time_embed_dim, 2 * hidden_size)


class _TinyTransformer(nn.Module):
    def __init__(self, num_blocks: int = 2, hidden_size: int = 16, time_embed_dim: int = 32) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": hidden_size})()
        self.time_proj = _TinyTimeProj(16)
        self.time_embedder = _TinyTimeEmbedder(16, time_embed_dim)
        self.transformer_blocks = nn.ModuleList(
            [_TinyBlock(time_embed_dim, hidden_size) for _ in range(num_blocks)]
        )
        self.norm_out = _TinyNormOut(hidden_size, time_embed_dim)

    def forward(self, hidden_states: torch.Tensor, *, timestep: torch.Tensor) -> torch.Tensor:
        temb = self.time_embedder(self.time_proj(timestep))
        acc = hidden_states
        for blk in self.transformer_blocks:
            shift_msa, scale_msa, *_ = blk.adaln_proj(temb)
            acc = acc + shift_msa[0:1].unsqueeze(0) + 0.0 * scale_msa[0:1].unsqueeze(0)
        t_idx = torch.zeros((acc.shape[1],), dtype=torch.long, device=acc.device)
        return self.norm_out(acc, temb, t_idx)


def test_modality_tags_and_reference_architecture_constants() -> None:
    assert MINIMAX_H3_MODALITY_NUM == 3
    assert (MINIMAX_H3_VIDEO_TAG, MINIMAX_H3_TEXT_TAG, MINIMAX_H3_AUDIO_TAG) == (0, 1, 2)
    assert MINIMAX_H3_CONFIG["hidden_size"] == 5376
    assert MINIMAX_H3_CONFIG["num_layers"] == 50
    assert MINIMAX_H3_CONFIG["num_attention_heads"] == 56
    assert MINIMAX_H3_CONFIG["attention_head_dim"] == 128
    assert MINIMAX_H3_CONFIG["ffn_dim"] == 14336
    assert MINIMAX_H3_CONFIG["text_dim"] == 5120
    assert MINIMAX_H3_CONFIG["time_embed_dim"] == 2688
    assert MINIMAX_H3_CONFIG["in_channels"] == 24
    assert MINIMAX_H3_CONFIG["audio_in_channels"] == 32


@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_adaln_table_modulation_shapes_and_interpolation(interp: str) -> None:
    hidden = 16
    num_t = 11
    table_2d = torch.randn(num_t, 6 * MINIMAX_H3_MODALITY_NUM * hidden, dtype=torch.float32)
    mod = AdalnTableModulation(table_2d, hidden_size=hidden, interpolation=interp)

    # Exact grid points at t = [0.0, 0.5, 1.0]
    t_query = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32)
    chunks = mod(t_query)
    assert len(chunks) == 6
    for c in chunks:
        assert c.shape == (3 * MINIMAX_H3_MODALITY_NUM, hidden)

    reconstructed = torch.cat(chunks, dim=-1).view(3, -1)
    assert torch.allclose(reconstructed[0], table_2d[0], atol=1e-4)
    assert torch.allclose(reconstructed[1], table_2d[5], atol=1e-4)
    assert torch.allclose(reconstructed[2], table_2d[10], atol=1e-4)

    # Off-grid continuous interpolation & 3D table shape + descending t_grid
    table_3d = table_2d.view(num_t, MINIMAX_H3_MODALITY_NUM, 6 * hidden)
    desc_grid = torch.linspace(1.0, 0.0, num_t)
    mod_3d = AdalnTableModulation(table_3d, hidden_size=hidden, t_grid=desc_grid, interpolation=interp)
    off_chunks = mod_3d(torch.tensor([0.23, 0.77]))
    assert len(off_chunks) == 6
    assert all(c.shape == (2 * MINIMAX_H3_MODALITY_NUM, hidden) and torch.isfinite(c).all() for c in off_chunks)


def test_comfy_adaln_t_table_conversion_and_qkv_layouts() -> None:
    hidden = 16
    sd = {
        "model.diffusion_model.adaln_t_table": torch.randn(5, 6 * 3 * hidden),
        "model.diffusion_model.blocks.0.attn.qkv_proj.weight": torch.arange(12 * 8, dtype=torch.float32).view(12, 8),
    }
    with pytest.raises(ValueError, match="allow_pruned_adaln=False"):
        convert_minimax_h3_state_dict(sd, qkv_layout="stacked", num_heads=2, head_dim=2, allow_pruned_adaln=False)

    converted, info = convert_minimax_h3_state_dict(
        sd, qkv_layout="stacked", num_heads=2, head_dim=2, allow_pruned_adaln=True
    )
    assert info["is_pruned_adaln"] is True
    assert info["adaln_t_table"].shape == (5, 6 * 3 * hidden)
    assert "transformer_blocks.0.attn.to_q.weight" in converted
    assert "transformer_blocks.0.attn.to_k.weight" in converted
    assert "transformer_blocks.0.attn.to_v.weight" in converted

    # Compare stacked vs interleaved QKV split
    w_qkv = torch.arange(12 * 4, dtype=torch.float32).view(12, 4)
    q_s, k_s, v_s = split_qkv_weight(w_qkv, qkv_layout="stacked", num_heads=2, head_dim=2)
    q_i, k_i, v_i = split_qkv_weight(w_qkv, qkv_layout="interleaved", num_heads=2, head_dim=2)
    assert q_s.shape == k_s.shape == v_s.shape == (4, 4)
    assert q_i.shape == k_i.shape == v_i.shape == (4, 4)
    assert not torch.equal(q_s, q_i)

    # Attach global adaln_t_table onto synthetic model
    model = _TinyTransformer(num_blocks=2, hidden_size=hidden)
    global_table = torch.randn(2, 5, 6 * 3 * hidden)
    UnifiedCheckpointLoader.attach_adaln_t_table(model, global_table)
    assert isinstance(model.time_embedder, TimestepPassthrough)
    assert all(isinstance(b.adaln_proj, AdalnTableModulation) for b in model.transformer_blocks)

    # Low-rank (T, 8) adaln_t_table + per-block adaln_proj.linear [out, 8] + forward_pre_hook timestep capture
    lr_rank = 8
    lr_table = torch.randn(9, lr_rank, dtype=torch.float32)
    lr_sd = {
        "transformer_blocks.0.adaln_proj.linear.weight": torch.randn(6 * 3 * hidden, lr_rank),
        "transformer_blocks.1.adaln_proj.linear.weight": torch.randn(6 * 3 * hidden, lr_rank),
        "norm_out.linear.weight": torch.randn(2 * hidden, lr_rank),
    }
    model_lr = _TinyTransformer(num_blocks=2, hidden_size=hidden, time_embed_dim=lr_rank)
    UnifiedCheckpointLoader.attach_adaln_t_table(model_lr, lr_table, state_dict=lr_sd, table_dtype=torch.float32)
    assert all(b.adaln_proj.is_low_rank is True for b in model_lr.transformer_blocks)
    assert model_lr.transformer_blocks[0].adaln_proj.linear.weight.shape == (6 * 3 * hidden, lr_rank)
    out_lr = model_lr(torch.randn(1, 4, hidden), timestep=torch.tensor([0.42]))
    assert out_lr.shape == (1, 4, hidden) and torch.isfinite(out_lr).all()
    assert model_lr.transformer_blocks[0].adaln_proj._captured_timestep is None

    # SwiGLU [gate; value] -> [value; gate] swap MUST also swap meta.weight_scale & weight_scale_2
    fc1_w = torch.cat([torch.ones(8, 4, dtype=torch.int8), torch.full((8, 4), 2, dtype=torch.int8)], dim=0)
    fc1_ws = torch.cat([torch.full((8, 1), 10.0), torch.full((8, 1), 20.0)], dim=0)
    fc1_cq = torch.tensor(list(b'{"format": "int8", "convrot": false}'), dtype=torch.uint8)
    sd_fc1 = {
        "blocks.0.mlp.fc1.weight": fc1_w,
        "blocks.0.mlp.fc1.weight_scale": fc1_ws,
        "blocks.0.mlp.fc1.comfy_quant": fc1_cq,
    }
    conv_fc1, info_fc1 = convert_minimax_h3_state_dict(sd_fc1, dequantize=False)
    w_swapped = conv_fc1["transformer_blocks.0.ff.net.0.proj.weight"]
    ws_swapped = info_fc1["comfy_quant_meta"]["transformer_blocks.0.ff.net.0.proj.weight"].weight_scale
    assert torch.equal(w_swapped[:8], torch.full((8, 4), 2, dtype=torch.int8))
    assert torch.equal(w_swapped[8:], torch.ones(8, 4, dtype=torch.int8))
    assert torch.equal(ws_swapped[:8], torch.full((8, 1), 20.0))
    assert torch.equal(ws_swapped[8:], torch.full((8, 1), 10.0))

    # int8_tensorwise embed_tokens dequantization (convrot=false -> zero Hadamard reversal)
    emb_q = torch.tensor([[10, -20, 30, 40], [-5, 15, -25, 35]], dtype=torch.int8)
    emb_ws = torch.tensor([0.5, 2.0], dtype=torch.float32)
    emb_cq = torch.tensor(list(b'{"format": "int8", "convrot": false}'), dtype=torch.uint8)
    emb_sd = {
        "model.language_model.embed_tokens.weight": emb_q,
        "model.language_model.embed_tokens.weight_scale": emb_ws,
        "model.language_model.embed_tokens.comfy_quant": emb_cq,
    }
    emb_meta = parse_comfy_quant_metadata(state_dict=emb_sd)["model.language_model.embed_tokens.weight"]
    assert emb_meta.format == "int8_tensorwise" and emb_meta.convrot is False
    emb_deq = dequantize_comfy_tensor(emb_q, emb_meta, target_dtype=torch.float32, reverse_convrot=True)
    assert torch.allclose(emb_deq, emb_q.float() * emb_ws[:, None], atol=1e-6)


def test_adaln_msvd_and_lut_pruning_shapes() -> None:
    torch.manual_seed(0)
    model = _TinyTransformer(num_blocks=2, hidden_size=16, time_embed_dim=32)
    t_all, phi = sample_temb_manifold(model.time_proj, model.time_embedder, num_samples=64)
    assert phi.shape[0] == 32
    assert t_all.numel() == phi.shape[1]

    u_r, _, svd_stats = compute_manifold_svd(phi, rank=12)
    assert u_r.shape == (32, 12)
    assert torch.allclose(u_r.T @ u_r, torch.eye(12), atol=1e-5)
    assert 0.9 <= svd_stats["kept_energy_ratio"] <= 1.0001

    # Full-rank basis (rank=32) should match original AdaLN linear near-exactly
    orig_lin = model.transformer_blocks[0].adaln_proj.linear
    u_full, _, _ = compute_manifold_svd(phi, rank=32)
    msvd_full = AdaLNMSVDProjection.from_linear(orig_lin, u_full, hidden_size=16)
    temb_probe = model.time_embedder(model.time_proj(torch.linspace(0.0, 1.0, 8)))
    errs = measure_adaln_msvd_error(orig_lin, msvd_full, temb_probe)
    assert errs["max_rel_l2"] < 1e-4

    stats = prune_transformer_adaln_msvd(model, cfg=AdaLNMSVDConfig(rank=12, num_grid_samples=64))
    assert stats["replaced_blocks"] == 2
    assert stats["compression_ratio"] > 1.0
    assert all(isinstance(b.adaln_proj, AdaLNMSVDProjection) for b in model.transformer_blocks)
    assert next(model.time_embedder.parameters()).dtype == torch.float32

    # LUT materialization + full forward pass using automatic forward_pre_hook timestep capture
    model_lut = _TinyTransformer(num_blocks=2, hidden_size=16, time_embed_dim=32)
    table, lut_stats = prune_adaln_to_lookup_table(model_lut, num_grid_points=21, attach=True)
    assert table.shape == (2, 21, 6 * MINIMAX_H3_MODALITY_NUM * 16)
    assert lut_stats["num_grid_points"] == 21
    assert isinstance(model_lut.time_embedder, TimestepPassthrough)
    out_lut = model_lut(torch.randn(1, 5, 16), timestep=torch.tensor([0.35]))
    assert out_lut.shape == (1, 5, 16) and torch.isfinite(out_lut).all()
    assert model_lut.transformer_blocks[0].adaln_proj._captured_timestep is None


@pytest.mark.parametrize("bad_layers", [1, 32, 49, 50])
def test_qwen3vl_rejects_50_or_fewer_layers(bad_layers: int) -> None:
    assert MIN_QWEN3VL_HIDDEN_LAYERS == 51
    assert MINIMAX_H3_TEXT_ENCODER_LAYER == 50
    with pytest.raises(ValueError, match="num_hidden_layers >= 51"):
        validate_qwen3vl_layer_contract(bad_layers)


@pytest.mark.parametrize("good_layers", [51, 52, 64])
def test_qwen3vl_accepts_51_or_more_layers(good_layers: int) -> None:
    validate_qwen3vl_layer_contract(good_layers)


def test_conditioning_adapter_dynamic_hidden_size_and_mc_ara_loss() -> None:
    assert detect_qwen3vl_hidden_size({"text_config": {"hidden_size": 2560}}) == 2560
    assert detect_qwen3vl_hidden_size({"text_config": {"hidden_size": 4096}}) == 4096
    assert detect_qwen3vl_hidden_size({"hidden_size": 5120}) == 5120

    adapter_4b = ConditioningAdapter(in_dim=2560, out_dim=MINIMAX_H3_TEXT_DIM, hidden_dim=128)
    out = adapter_4b(torch.randn(1, 6, 2560))
    assert out.shape == (1, 6, MINIMAX_H3_TEXT_DIM)

    pred = torch.randn(1, 5, 32)
    target = torch.randn(1, 5, 32)
    tags = torch.tensor([1, 1, 0, 2, 2])
    loss, metrics = mc_ara_distillation_loss(pred, target, token_tags=tags, acoustic_weight=3.0)
    assert torch.isfinite(loss)
    assert metrics["max_token_weight"] == pytest.approx(3.0)


def test_frame_and_audio_latent_alignment_and_canvas_geometry() -> None:
    aligned = align_num_frames(120, 17, 5)
    assert aligned == 124
    assert video_latent_num_frames(124, 17, 5) == 37
    assert audio_latent_num_frames(aligned, 24, 40) == 207
    # Unaligned 120 frames would produce 200 latents instead of 207 (~167-175 ms drift)
    assert audio_latent_num_frames(120, 24, 40) == 200

    h, w = resolve_canvas_size(16, 9, canvas_multiple=32, short_edge=768, max_pixels=768 * 1344)
    assert h % 32 == 0 and w % 32 == 0
    assert min(h, w) == 768
    assert h * w <= 768 * 1344

    h16, w16 = resolve_canvas_size(16, 9, canvas_multiple=32, short_edge=512, max_pixels=512 * 864)
    assert (h16, w16) == (512, 864)
    assert h16 * w16 <= 512 * 864


class _CountingDummyTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.nfe_calls = 0

    def forward(
        self,
        *,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.nfe_calls += 1
        return torch.zeros_like(hidden_states), torch.zeros_like(audio_hidden_states)


def test_20_nfe_single_pass_no_cfg_contract() -> None:
    with pytest.raises(ValueError, match="guidance-distilled"):
        LifecycleConfig(guidance_distilled_no_cfg=False)
    with pytest.raises(ValueError, match="guidance_scale"):
        LifecycleConfig(guidance_scale=3.5)
    with pytest.raises(ValueError, match="negative_prompt"):
        validate_single_pass_no_cfg(negative_prompt="blurry")
    with pytest.raises(ValueError, match="do_classifier_free_guidance"):
        validate_single_pass_no_cfg(do_classifier_free_guidance=True)

    dummy_dit = _CountingDummyTransformer()
    # Default allow_synthetic_fallback=False fails loudly when no text_encoder_fn or ckpt is provided
    pipe_strict = LifecyclePipeline(LifecycleConfig(num_inference_steps=20), transformer=dummy_dit, device="cpu")
    with pytest.raises(RuntimeError, match="Stage 1 failed"):
        pipe_strict.encode_conditions("a glass pours iced tea")

    cfg = LifecycleConfig(
        num_inference_steps=20,
        short_edge=64,
        max_pixels=64 * 64,
        stage1_offload_text_encoder=True,
        allow_synthetic_fallback=True,
    )
    pipe = LifecyclePipeline(cfg, transformer=dummy_dit, device="cpu")
    cond = pipe.encode_conditions("a glass pours iced tea")
    latents = pipe.denoise_latents(cond, num_frames=22, height=64, width=64)

    # Strictly 20 NFEs (1 pass per step), never 40 CFG passes!
    assert dummy_dit.nfe_calls == 20
    assert latents.metadata["nfe_executed"] == 20
    assert latents.metadata["guidance_distilled_no_cfg"] is True
    assert latents.num_frames == 22
    assert latents.num_audio_latents == audio_latent_num_frames(22, 24, 40)

    for yaml_path in sorted((PROJECT_ROOT / "configs" / "deploy").glob("*.yaml")):
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        lora = (data.get("acceleration") or {}).get("lora_checkpoint")
        if lora:
            steps = data["inference"]["num_inference_steps"]
            preset = (data.get("inference") or {}).get("schedule_preset", "default")
            if preset == "turbo8_6step_tail":
                assert steps == 6 and "8step" in str(lora).lower()
            elif preset == "turbo8_5step_tail":
                assert steps == 5 and "8step" in str(lora).lower()
            elif preset in ("turbo8_4step_tail", "turbo8_4step_tail_a", "turbo8_4step_tail_b"):
                assert steps == 4 and "8step" in str(lora).lower()
            elif preset == "turbo8_3step_tail":
                assert steps == 3 and "8step" in str(lora).lower()
            elif preset in ("turbo8_2v4a", "turbo8_2v4a_k5", "turbo8_2v4a_k6", "turbo8_3v4a"):
                assert steps == 4 and "8step" in str(lora).lower()
            elif preset in ("turbo4_ref2va_2v4a", "turbo4_ref2va_2v4a_k3", "turbo4_ref2va_3v4a"):
                assert steps == 4 and "4step" in str(lora).lower()
            elif preset == "turbo8_2v3a":
                assert steps == 3 and "8step" in str(lora).lower()
            else:
                assert steps in (4, 8)
        else:
            assert data["inference"]["num_inference_steps"] == 20
        assert data["inference"]["guidance_distilled_no_cfg"] is True
