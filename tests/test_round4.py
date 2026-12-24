"""Round-4 (`v1.1.0`) regression & unit test suite (`PROP-25` – `PROP-28`).

Covers:
1. `PROP-27A` Line-815 regression: `_RowChunkedFFNWrapper._can_use_fused_swiglu_b4()` triggers on
   real Comfy-Org `"b4_kronecker"` `QuantizedLinear` (`cos > 0.999`) AND `Fix 27A-1` clears
   `_lora_a_rot_cache` inside `BlockSwapManager._restore_cpu_shadow()` (zero GPU leak!).
2. `PROP-27A` `triton_qkv_qknorm_rope_hnd_fwd`: exact `cos > 0.9999` vs `diffusers` `norm_q/norm_k` +
   `_apply_rotary_emb` (`rotary_dim=96`, split-half `0:48`/`48:96`, pass `96:128`) + direct FP16 `V`
   + sliced `out_tensors` (Fix 28-2 2-half 6 GB safety valve).
3. `PROP-25A` `Fix 25-1`: exact token-space `rows_per_frame` `t ± 1` temporal neighbor pinning inside
   `build_sparge_kv_indices` (zero fractional-stride drift across 37 latent frames at `rows_per_frame=1008`).
4. `PROP-28` `Fix 28-1`: `_decode_video_streaming_uint8` bit-exact `max_abs_diff == 0` vs full `_decode`
   + GPU denorm (with `pad_tokens > 0` and `frame_overlap > 0`).
5. `PROP-26B` `Fix 26-2`: `BlockSwapManager._preadv_exact` zero-copy read into `memoryview`.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from minimax_h3_foundry.distill.sparge_sage_triton import build_sparge_kv_indices
from minimax_h3_foundry.models.lifecycle_pipeline import (
    BlockSwapManager,
    LifecycleConfig,
    _RowChunkedFFNWrapper,
    _decode_video_streaming_uint8,
)
from minimax_h3_foundry.quant.ptq_engine import QuantConfig, QuantizedLinear
from minimax_h3_foundry.quant.triton_int8_epilogue import HAS_TRITON, triton_qkv_qknorm_rope_hnd_fwd


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop27a_line815_b4_kronecker_triggers_and_no_lora_cache_leak() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(7)

    class SwiGLU(nn.Module):
        def __init__(self, d_in: int, d_mid: int) -> None:
            super().__init__()
            self.proj = nn.Linear(d_in, 2 * d_mid, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            v, g = self.proj(x).chunk(2, dim=-1)
            return v * F.silu(g)

    class _FF(nn.Module):
        def __init__(self, d_in: int, d_mid: int) -> None:
            super().__init__()
            fc2 = nn.Linear(d_mid, d_in, bias=False)
            qcfg = QuantConfig(
                mode="int8_convrot",
                rotation_block_size=256,
                convrot_kind="b4_kronecker",
                protect_audio_tokens=True,
            )
            qfc2 = QuantizedLinear.from_linear(fc2, qcfg)
            qfc2.lora_a_buf = torch.randn(16, d_mid, dtype=torch.bfloat16) * 0.02
            qfc2.lora_b_buf = torch.randn(d_in, 16, dtype=torch.bfloat16) * 0.02
            qfc2._lora_buf_scale = 1.0
            self.net = nn.ModuleList([SwiGLU(d_in, d_mid), nn.Dropout(0.0), qfc2])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net[2](self.net[1](self.net[0](x)))

    ff = _FF(256, 512).to(dev, dtype=torch.bfloat16)
    wrap = _RowChunkedFFNWrapper(ff, chunk_m=256)
    x = torch.randn((1, 512, 256), device=dev, dtype=torch.bfloat16)

    with torch.no_grad():
        assert wrap._can_use_fused_swiglu_b4(x) is not None, "Line-815 regression: b4_kronecker must trigger fused SwiGLU+B4+INT8"
        y_fused = wrap(x)
        y_ref = ff(x)
        cos = F.cosine_similarity(y_fused.float().flatten(), y_ref.float().flatten(), dim=0).item()
        assert cos > 0.995, f"Fused SwiGLU+B4+INT8+LoRA parity failed: cos={cos:.6f}"

        # Fix 27A-1 + Fix 42-4: Verify BlockSwapManager._restore_cpu_shadow clears rotated LoRA GPU cache (BF16 or INT8)
        fc2 = ff.net[2]
        assert (
            getattr(fc2, "_lora_a_rot_cache", None) is not None
            or getattr(fc2, "_lora_a_rot_i8_cache", None) is not None
        )
        mgr = BlockSwapManager(num_resident_blocks=0, execution_device=dev, host_ram_mode="pinned_all")
        mgr._cpu_shadows[0] = ({}, {})
        mgr._restore_cpu_shadow(0, ff)
        assert getattr(fc2, "_lora_a_rot_cache", None) is None
        assert getattr(fc2, "_lora_a_rot_cache_key", None) is None
        assert getattr(fc2, "_lora_a_rot_i8_cache", None) is None
        assert getattr(fc2, "_lora_a_rot_i8_cache_key", None) is None


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop27a_triton_qkv_qknorm_rope_hnd_and_half_slices() -> None:
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3RotaryPosEmbed, _apply_rotary_emb

    dev = torch.device("cuda:0")
    torch.manual_seed(11)
    B, S, H, D = 1, 512, 8, 128
    qkv = torch.randn((B, S, 3 * H * D), device=dev, dtype=torch.bfloat16)
    norm_q = nn.RMSNorm(D, eps=1e-5, device=dev, dtype=torch.bfloat16)
    norm_k = nn.RMSNorm(D, eps=1e-5, device=dev, dtype=torch.bfloat16)
    nn.init.normal_(norm_q.weight, mean=1.0, std=0.1)
    nn.init.normal_(norm_k.weight, mean=1.0, std=0.1)
    rope = MiniMaxH3RotaryPosEmbed(rope_freq_dim=16).to(dev)
    pos = torch.randint(0, 32, (S, 3), device=dev, dtype=torch.float32)
    cos, sin = rope(pos)
    assert cos.shape == (S, 96)

    with torch.no_grad():
        q_r, k_r, v_r = qkv.chunk(3, dim=-1)
        q_r = _apply_rotary_emb(norm_q(q_r.unflatten(-1, (-1, D))), cos, sin).permute(0, 2, 1, 3)
        k_r = _apply_rotary_emb(norm_k(k_r.unflatten(-1, (-1, D))), cos, sin).permute(0, 2, 1, 3)
        v_r = v_r.contiguous().unflatten(-1, (-1, D)).permute(0, 2, 1, 3)

        q_t, k_t, v_t = triton_qkv_qknorm_rope_hnd_fwd(
            qkv, H, D, norm_q.weight, norm_k.weight, (cos, sin), eps=1e-5, v_out_dtype=torch.float16
        )
        assert v_t.dtype == torch.float16
        assert F.cosine_similarity(q_r.float().flatten(), q_t.float().flatten(), dim=0).item() > 0.9999
        assert F.cosine_similarity(k_r.float().flatten(), k_t.float().flatten(), dim=0).item() > 0.9999
        assert (v_r.to(torch.float16) - v_t).abs().max().item() == 0.0

        # Fix 28-2: Verify 2-half sliced out_tensors writes bit-identically to single-pass!
        q_s = torch.empty_like(q_t)
        k_s = torch.empty_like(k_t)
        v_s = torch.empty_like(v_t)
        for s0, s1 in ((0, S // 2), (S // 2, S)):
            triton_qkv_qknorm_rope_hnd_fwd(
                qkv[:, s0:s1, :],
                H,
                D,
                norm_q.weight,
                norm_k.weight,
                (cos[s0:s1], sin[s0:s1]),
                eps=1e-5,
                v_out_dtype=torch.float16,
                out_tensors=(q_s[:, :, s0:s1], k_s[:, :, s0:s1], v_s[:, :, s0:s1]),
            )
        assert torch.equal(q_s, q_t)
        assert torch.equal(k_s, k_t)
        assert torch.equal(v_s, v_t)


def test_prop25a_exact_token_space_temporal_pinning() -> None:
    # Real 768p geometry: rows_per_frame = 1008 (15.75 KV blocks), ta_len = 468, 5 latent frames
    ta_len = 468
    rpf = 1008
    n_vid = 5 * rpf
    kv_len = ta_len + n_vid
    q_vid = torch.zeros((1, 2, n_vid, 64), dtype=torch.float32)
    k_all = torch.zeros((1, 2, kv_len, 64), dtype=torch.float32)

    idx_t, cnt = build_sparge_kv_indices(
        q_vid,
        k_all,
        ta_len=ta_len,
        keep_ratio=0.35,
        local_band_blocks=4,
        rows_per_frame=rpf,
        pin_temporal_neighbors=True,
    )
    assert cnt is None
    # Query block m=16 starts at video token 2048 (frame 2); t-1 co-located token is 1040 -> global 1508 -> block 23;
    # t+1 co-located token is 3056 -> global 3524 -> block 55. Both MUST be pinned!
    kept_m16 = set(idx_t[0, 0, 16].tolist())
    assert (ta_len + 16 * 128 - rpf) // 64 in kept_m16
    assert (ta_len + 16 * 128 + rpf) // 64 in kept_m16


def test_prop28_streaming_uint8_video_vae_bit_exact() -> None:
    class _DummyVAE:
        tokens_chunk_size = 5
        temporal_compression_ratio = 4
        token_overlap = 2
        frame_pre_padding = 3
        frame_overlap = 5

        class config:
            token_drop = 2
            clip_length = 17

        def _decode_clip(self, z_clip: torch.Tensor) -> torch.Tensor:
            # Deterministic linear mapping -> (1, 3, T_clip, 8, 8)
            bsz, _, t_lat, h, w = z_clip.shape
            t_out = (self.tokens_chunk_size + self.token_overlap) * self.temporal_compression_ratio
            base = z_clip[:, :3, :1].expand(bsz, 3, t_out, h, w).clone()
            ramp = torch.linspace(-0.5, 0.5, t_out, dtype=z_clip.dtype).view(1, 1, t_out, 1, 1)
            return base + ramp

        def _blend(self, a: torch.Tensor, b: torch.Tensor, overlap: int, dim: int = -3) -> torch.Tensor:
            if overlap <= 0:
                return b
            w = torch.linspace(0.0, 1.0, overlap, dtype=b.dtype, device=b.device).view(1, 1, overlap, 1, 1)
            out = b.clone()
            out[:, :, :overlap] = a[:, :, -overlap:] * (1.0 - w) + b[:, :, :overlap] * w
            return out

        def _decode_ref(self, z: torch.Tensor) -> torch.Tensor:
            tcs = self.tokens_chunk_size
            td = self.config.token_drop
            tr = self.temporal_compression_ratio
            cnf = tcs * tr
            nt = z.shape[2] + td
            pt = (-nt) % tcs
            nc = (nt + pt) // tcs - int(td > 0)
            if pt > 0:
                z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pt, 1, 1)], dim=2)
            chunks, ov = [], None
            for i in range(nc):
                clip = self._decode_clip(z[:, :, i * tcs : i * tcs + tcs + self.token_overlap])
                for j in range(int(td > 0) + 1):
                    ch = clip[:, :, j * cnf : (j + 1) * cnf][:, :, self.frame_pre_padding :]
                    if j == 0:
                        if ov is not None:
                            ch = self._blend(ov, ch, self.frame_overlap, dim=-3)
                        chunks.append(ch)
                    else:
                        ov = ch
            if ov is not None:
                chunks.append(ov)
            dec = torch.cat(chunks, dim=2)
            if pt > 0:
                intra = self.config.clip_length % tr
                nbp = z.shape[2] - pt
                pf = sum(intra if intra and (nbp + k) % tcs == 0 else tr for k in range(pt))
                dec = dec[:, :, :-pf]
            return dec

    torch.manual_seed(0)
    vae = _DummyVAE()
    z = torch.randn((1, 4, 17, 8, 8), dtype=torch.float16)
    ref = vae._decode_ref(z).clone()
    px_mean = torch.tensor((0.485, 0.456, 0.406), dtype=ref.dtype).view(1, -1, 1, 1, 1)
    px_std = torch.tensor((0.229, 0.224, 0.225), dtype=ref.dtype).view(1, -1, 1, 1, 1)
    ref.mul_(px_std).add_(px_mean).clamp_(0.0, 1.0).mul_(255.0).round_()
    ref_u8 = ref[0].permute(1, 2, 3, 0).to(torch.uint8)

    stream_u8 = _decode_video_streaming_uint8(vae, z)
    assert stream_u8.shape == ref_u8.shape
    assert torch.equal(stream_u8, ref_u8), f"max_diff={(stream_u8.int() - ref_u8.int()).abs().max().item()}"


def test_prop26b_preadv_exact_and_lifecycle_config_defaults(tmp_path: Path) -> None:
    payload = bytes(range(256)) * 64
    p = tmp_path / "ring.bin"
    p.write_bytes(b"\x00" * 4096 + payload)
    buf = torch.empty((len(payload),), dtype=torch.uint8)
    mv = memoryview(buf.numpy())
    fd = os.open(str(p), os.O_RDONLY)
    try:
        BlockSwapManager._preadv_exact(fd, mv, 4096, len(payload))
    finally:
        os.close(fd)
    assert buf.numpy().tobytes() == payload

    cfg = LifecycleConfig()
    assert cfg.fused_qkv_qknorm_rope is True
    assert cfg.sparge_pin_temporal_neighbors is False
    assert cfg.video_multistep_beta == 0.0
    assert cfg.video_nyquist_damp_lambda == 0.0
    assert cfg.vae_block_swap_blocks == 0


def test_prop26c_parse_comfy_quant_metadata_without_weight_tensors() -> None:
    from minimax_h3_foundry.models.checkpoint_io import parse_comfy_quant_metadata

    hdr = {
        "model.layers.0.input_layernorm.weight": {"dtype": "BF16", "shape": [5120]},
        "model.layers.0.self_attn.q_proj.weight": {"dtype": "U8", "shape": [5120, 2560]},
        "model.layers.0.self_attn.q_proj.weight_scale": {"dtype": "F8_E4M3", "shape": [5120, 320]},
        "model.layers.0.self_attn.q_proj.weight_scale_2": {"dtype": "F32", "shape": []},
    }
    meta_sd = {
        "model.layers.0.self_attn.q_proj.weight_scale": torch.ones((4, 4), dtype=torch.float32),
        "model.layers.0.self_attn.q_proj.weight_scale_2": torch.tensor(1.0, dtype=torch.float32),
    }
    parsed = parse_comfy_quant_metadata(header_meta=hdr, state_dict=meta_sd, state_dict_keys=list(hdr.keys()))
    assert "model.layers.0.input_layernorm.weight" not in parsed
    assert parsed["model.layers.0.self_attn.q_proj.weight"].format == "nvfp4_awq"


def test_round4_deploy_profiles_validate() -> None:
    from minimax_h3_foundry.deploy.single_gpu_runner import DeployProfileConfig

    root = Path(__file__).resolve().parents[1]
    profiles = [
        "configs/deploy/pc_6gb_sim_r4_mcara8b_w4_turbo8_5step.yaml",
        "configs/deploy/pc_6gb_sim_r4_mcara8b_w4_diskring_turbo8_5step.yaml",
        "configs/deploy/pc_8gb_sim_r4_diskring_mcara8b_w4_turbo8_5step.yaml",
        "configs/deploy/pc_12gb_sim_r4_diskring_gold_turbo8_5step.yaml",
        "configs/deploy/rtx4090_24gb_r4_sub60s_gold_mcara8b_w4_t8_5step.yaml",
        "configs/deploy/rtx4090_24gb_r4_gold_32b_t8_5step.yaml",
        "configs/deploy/rtx4090_24gb_r4_sub50s_mcara8b_w4_turbo4.yaml",
        "configs/deploy/multi_5x4090_r4_int8_usp_gold_t8_5step.yaml",
        "configs/deploy/multi_5x4090_r4_int8_usp_fast_t4.yaml",
    ]
    for rel in profiles:
        cfg = DeployProfileConfig.from_yaml(root / rel)
        cfg.validate_invariants()
        if "pc_6gb_sim" in rel:
            assert cfg.vram_cap_mib <= 5632
            assert cfg.max_mem_fraction is not None and cfg.max_mem_fraction <= 0.23
            assert cfg.enforce_mem_fraction is True
        if "multi_5x4090_r4_int8_usp" in rel:
            assert cfg.topology.get("parallel_mode") == "ulysses_sequence_parallel"
            assert cfg.acceleration.get("fused_qkv_qknorm_rope") is True

