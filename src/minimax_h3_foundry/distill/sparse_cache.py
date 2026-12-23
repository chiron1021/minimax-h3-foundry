"""Sparse Attention (`SageAttn2` + `VEDA` Modality-Aware) & Feature Caching (`Dual-Spectrum`).

Enforces all `SPEC.md` §5.1 & `subagent B` invariants:
- `attention_backend`: `sdpa | flash2 | sageattn2 | veda_modality_aware`.
- `cache_mode`: `none | easycache | magcache | taylorseer | dual_spectrum`.
- **Hard `ValueError` guard**: raises `ValueError` if `num_inference_steps <= 4` and
  `cache_mode != "none"` (unless `allow_unsafe_cache_on_fewstep=True`).
- `64/128` Tensor-Core tile alignment keeping `[Text | Audio]` borders **100% dense**.
- **Layer-wise K/V recompute ONLY**: NEVER caches 50-layer `K_vid / V_vid` (`46.68 GB` OOM!).
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

ATTENTION_BACKENDS: tuple[str, ...] = ("sdpa", "flash2", "sageattn2", "veda_modality_aware")
CACHE_MODES: tuple[str, ...] = ("none", "easycache", "magcache", "taylorseer", "dual_spectrum")


def has_sageattention() -> bool:
    return importlib.util.find_spec("sageattention") is not None


def has_flash_attn() -> bool:
    return importlib.util.find_spec("flash_attn") is not None


@dataclass
class SparseAndCacheConfig:
    """Validated configuration for sparse attention and step caching."""

    attention_backend: str = "veda_modality_aware"
    cache_mode: str = "none"
    num_inference_steps: int = 20
    allow_unsafe_cache_on_fewstep: bool = False
    video_sparsity: float = 0.75
    tile_align_text_audio: int = 64
    tile_align_video: int = 128
    block_size: int = 64
    video_cache_thresh: float = 0.08
    audio_cache_thresh: float = 0.04
    recompute_kv_layerwise: bool = True
    cache_kv_across_layers: bool = False

    def __post_init__(self) -> None:
        validate_sparse_cache_config(self)


def validate_sparse_cache_config(cfg: SparseAndCacheConfig) -> None:
    """Validate backend, cache mode, few-step cache conflict, and layerwise K/V invariant."""
    if cfg.attention_backend not in ATTENTION_BACKENDS:
        raise ValueError(
            f"Unsupported attention_backend {cfg.attention_backend!r}; expected one of {ATTENTION_BACKENDS}."
        )
    if cfg.cache_mode not in CACHE_MODES:
        raise ValueError(f"Unsupported cache_mode {cfg.cache_mode!r}; expected one of {CACHE_MODES}.")
    if cfg.num_inference_steps <= 4 and cfg.cache_mode != "none" and not cfg.allow_unsafe_cache_on_fewstep:
        raise ValueError(
            f"Cache mode {cfg.cache_mode!r} is incompatible with few-step denoising "
            f"(num_inference_steps={cfg.num_inference_steps} <= 4). Set cache_mode='none' or pass "
            "allow_unsafe_cache_on_fewstep=True for explicit ablation."
        )
    if cfg.cache_kv_across_layers or not cfg.recompute_kv_layerwise:
        raise ValueError(
            "Caching 50-layer K_vid/V_vid across layers causes 46.68 GB OOM; "
            "recompute_kv_layerwise=True and cache_kv_across_layers=False are mandatory."
        )
    if not 0.0 <= cfg.video_sparsity < 1.0:
        raise ValueError(f"video_sparsity must lie in [0, 1), got {cfg.video_sparsity}.")


@dataclass
class PackedModalityLayout:
    """64/128-aligned contiguous `[Text | Audio | Video]` layout with exact unpad/unsort."""

    packed_states: torch.Tensor
    packed_tags: torch.Tensor
    valid_mask: torch.Tensor
    inverse_perm: torch.Tensor
    text_slice: slice
    audio_slice: slice
    video_slice: slice
    text_audio_border_end: int
    orig_seq_len: int


def pack_modality_tile_aligned(
    hidden_states: torch.Tensor,
    token_tags: torch.Tensor,
    *,
    text_audio_align: int = 64,
    video_align: int = 128,
) -> PackedModalityLayout:
    """Stably pack rows into `[Text (pad->64) | Audio (pad->64) | Video (pad->128)]`.

    Preserves exact `[Text | Audio]` dense border isolation and allows lossless reconstruction
    of original row order via `unpack_modality_tile_aligned`.
    """
    bsz, seq_len, dim = hidden_states.shape
    tags = token_tags.to(device=hidden_states.device, dtype=torch.long)
    if tags.shape != (seq_len,):
        raise ValueError(f"Expected token_tags shape ({seq_len},), got {tuple(tags.shape)}")

    idx_txt = torch.nonzero(tags == 1, as_tuple=False).flatten()
    idx_aud = torch.nonzero(tags == 2, as_tuple=False).flatten()
    idx_vid = torch.nonzero(tags == 0, as_tuple=False).flatten()

    n_txt, n_aud, n_vid = idx_txt.numel(), idx_aud.numel(), idx_vid.numel()
    ta_raw = n_txt + n_aud
    ta_padded = ((ta_raw + text_audio_align - 1) // text_audio_align) * text_audio_align if ta_raw > 0 else 0
    vid_padded = ((n_vid + video_align - 1) // video_align) * video_align if n_vid > 0 else 0
    total_padded = ta_padded + vid_padded

    packed = hidden_states.new_zeros((bsz, total_padded, dim))
    packed_tags = torch.full((total_padded,), -1, dtype=torch.long, device=hidden_states.device)
    valid_mask = torch.zeros((total_padded,), dtype=torch.bool, device=hidden_states.device)

    # Place Text then Audio in [0 .. ta_raw), leaving [ta_raw .. ta_padded) padded
    if n_txt > 0:
        packed[:, :n_txt] = hidden_states.index_select(1, idx_txt)
        packed_tags[:n_txt] = 1
        valid_mask[:n_txt] = True
    if n_aud > 0:
        packed[:, n_txt:ta_raw] = hidden_states.index_select(1, idx_aud)
        packed_tags[n_txt:ta_raw] = 2
        valid_mask[n_txt:ta_raw] = True

    # Place Video in [ta_padded .. ta_padded + n_vid)
    if n_vid > 0:
        packed[:, ta_padded : ta_padded + n_vid] = hidden_states.index_select(1, idx_vid)
        packed_tags[ta_padded : ta_padded + n_vid] = 0
        valid_mask[ta_padded : ta_padded + n_vid] = True

    # Map original positions -> packed positions for lossless scatter-back
    inverse_perm = torch.empty((seq_len,), dtype=torch.long, device=hidden_states.device)
    if n_txt > 0:
        inverse_perm[idx_txt] = torch.arange(0, n_txt, device=hidden_states.device)
    if n_aud > 0:
        inverse_perm[idx_aud] = torch.arange(n_txt, ta_raw, device=hidden_states.device)
    if n_vid > 0:
        inverse_perm[idx_vid] = torch.arange(ta_padded, ta_padded + n_vid, device=hidden_states.device)

    return PackedModalityLayout(
        packed_states=packed,
        packed_tags=packed_tags,
        valid_mask=valid_mask,
        inverse_perm=inverse_perm,
        text_slice=slice(0, n_txt),
        audio_slice=slice(n_txt, ta_raw),
        video_slice=slice(ta_padded, ta_padded + n_vid),
        text_audio_border_end=ta_padded,
        orig_seq_len=seq_len,
    )


def unpack_modality_tile_aligned(packed_out: torch.Tensor, layout: PackedModalityLayout) -> torch.Tensor:
    """Restore original packed sequence row ordering from `PackedModalityLayout`."""
    return packed_out.index_select(1, layout.inverse_perm)


class VEDAModalityAwareAttention(nn.Module):
    """Two-zone modality-aware attention (`Zone A`: Video block-sparse, `Zone B`: 100% dense Audio/Text).

    - Zone B (`[Text, Audio]` queries against ALL valid keys, and ALL queries against `[Text, Audio]` keys)
      is NEVER pruned and always stays in full precision (`BF16`/`FP32`), protecting the 1.25% audio stream.
    - Zone A (`Video` queries against `Video` keys) applies `VEDA` pooled-tile importance + radial decay
      block sparsity (`video_sparsity`), dispatched via SageAttention2 when available or PyTorch SDPA.
    """

    def __init__(self, config: SparseAndCacheConfig | None = None) -> None:
        super().__init__()
        self.config = config or SparseAndCacheConfig()
        validate_sparse_cache_config(self.config)

    def select_topk_video_blocks(
        self,
        q_vid: torch.Tensor,
        k_vid: torch.Tensor,
        *,
        video_sparsity: float | None = None,
        block_size: int | None = None,
    ) -> torch.Tensor:
        """Select `(B, H, Q_blocks, keep_k)` Video key block indices (diagonal always included)."""
        sparsity = self.config.video_sparsity if video_sparsity is None else float(video_sparsity)
        blk = self.config.block_size if block_size is None else int(block_size)
        bsz, heads, n_vid, head_dim = q_vid.shape
        n_blk = max(1, (n_vid + blk - 1) // blk)

        if sparsity <= 0.0 or n_blk <= 2:
            return torch.arange(n_blk, device=q_vid.device).view(1, 1, 1, n_blk).expand(bsz, heads, n_blk, n_blk)

        pad_len = n_blk * blk - n_vid
        qp = F.pad(q_vid, (0, 0, 0, pad_len)) if pad_len > 0 else q_vid
        kp = F.pad(k_vid, (0, 0, 0, pad_len)) if pad_len > 0 else k_vid

        q_pool = qp.view(bsz, heads, n_blk, blk, head_dim).mean(dim=3)
        k_pool = kp.view(bsz, heads, n_blk, blk, head_dim).mean(dim=3)
        scores = torch.matmul(q_pool.float(), k_pool.float().transpose(-2, -1)) / math.sqrt(float(head_dim))

        idx = torch.arange(n_blk, device=q_vid.device)
        dist = (idx[:, None] - idx[None, :]).abs().float()
        radial_prior = torch.exp(-0.25 * dist)
        combined = scores + 2.0 * radial_prior.unsqueeze(0).unsqueeze(0)
        # Boost diagonal so self-block is guaranteed inside top-k without variable block counts
        diag = torch.eye(n_blk, dtype=torch.bool, device=q_vid.device).unsqueeze(0).unsqueeze(0)
        combined = combined.masked_fill(diag, 1e6)

        keep_k = max(1, int(round((1.0 - sparsity) * n_blk)))
        return combined.topk(k=keep_k, dim=-1).indices

    def build_block_mask(
        self,
        q_vid: torch.Tensor,
        k_vid: torch.Tensor,
        *,
        video_sparsity: float | None = None,
        block_size: int | None = None,
    ) -> torch.Tensor:
        """Compute `(B, H, Q_blocks, K_blocks)` boolean keep-mask for Video x Video attention."""
        bsz, heads, n_vid, _ = q_vid.shape
        blk = self.config.block_size if block_size is None else int(block_size)
        n_blk = max(1, (n_vid + blk - 1) // blk)
        topk_idx = self.select_topk_video_blocks(
            q_vid, k_vid, video_sparsity=video_sparsity, block_size=block_size
        )
        mask = torch.zeros((bsz, heads, n_blk, n_blk), dtype=torch.bool, device=q_vid.device)
        mask.scatter_(-1, topk_idx, True)
        diag_mask = torch.eye(n_blk, dtype=torch.bool, device=q_vid.device).unsqueeze(0).unsqueeze(0)
        return mask | diag_mask

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        token_tags: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute attention over `(B, H, S, D)` with dense Audio/Text & tiled block-sparse Video.

        Never materializes a global `(B, H, n_vid, s_pad)` 4D bool mask (`75+ GB` OOM):
        processes Video query tiles in small chunks gathering only kept `K/V` blocks.
        """
        backend = self.config.attention_backend
        if token_tags is None or backend == "sdpa":
            return F.scaled_dot_product_attention(query, key, value, is_causal=False)

        if backend == "sageattn2" and has_sageattention() and query.is_cuda:
            try:
                from sageattention import sageattn

                return sageattn(query, key, value, tensor_layout="HND", is_causal=False)
            except Exception:
                pass

        bsz, heads, seq_len, head_dim = query.shape
        q_seq = query.permute(0, 2, 1, 3).reshape(bsz, seq_len, heads * head_dim)
        k_seq = key.permute(0, 2, 1, 3).reshape(bsz, seq_len, heads * head_dim)
        v_seq = value.permute(0, 2, 1, 3).reshape(bsz, seq_len, heads * head_dim)

        q_lay = pack_modality_tile_aligned(
            q_seq,
            token_tags,
            text_audio_align=self.config.tile_align_text_audio,
            video_align=self.config.tile_align_video,
        )
        k_lay = pack_modality_tile_aligned(
            k_seq,
            token_tags,
            text_audio_align=self.config.tile_align_text_audio,
            video_align=self.config.tile_align_video,
        )
        v_lay = pack_modality_tile_aligned(
            v_seq,
            token_tags,
            text_audio_align=self.config.tile_align_text_audio,
            video_align=self.config.tile_align_video,
        )

        s_pad = q_lay.packed_states.shape[1]
        qp = q_lay.packed_states.view(bsz, s_pad, heads, head_dim).permute(0, 2, 1, 3)
        kp = k_lay.packed_states.view(bsz, s_pad, heads, head_dim).permute(0, 2, 1, 3)
        vp = v_lay.packed_states.view(bsz, s_pad, heads, head_dim).permute(0, 2, 1, 3)

        ta_end = q_lay.text_audio_border_end
        vid_slice = q_lay.video_slice
        valid_kv = k_lay.valid_mask  # (s_pad,)
        k_valid_all = kp[:, :, valid_kv]
        v_valid_all = vp[:, :, valid_kv]

        out_packed = qp.new_zeros(qp.shape)

        # Zone B1: [Text | Audio] queries attend 100% densely to ALL valid keys (no 4D mask needed!)
        ta_valid_len = int(valid_kv[:ta_end].sum().item()) if ta_end > 0 else 0
        if ta_valid_len > 0:
            q_ta = qp[:, :, :ta_valid_len]
            out_packed[:, :, :ta_valid_len] = F.scaled_dot_product_attention(
                q_ta.float(), k_valid_all.float(), v_valid_all.float(), is_causal=False
            ).to(qp.dtype)

        # Zone A + Zone B2: Tiled block-sparse SDPA over Video queries (zero 4D global mask!)
        n_vid = vid_slice.stop - vid_slice.start
        if n_vid > 0:
            q_vid = qp[:, :, vid_slice]
            k_vid = kp[:, :, vid_slice]
            v_vid = vp[:, :, vid_slice]
            blk = self.config.block_size
            n_blk = max(1, (n_vid + blk - 1) // blk)
            topk_idx = self.select_topk_video_blocks(q_vid, k_vid)  # (B, H, n_blk, keep_k)
            keep_k = topk_idx.shape[-1]

            pad_vid = n_blk * blk - n_vid
            q_vp = F.pad(q_vid, (0, 0, 0, pad_vid)) if pad_vid > 0 else q_vid
            k_vp = F.pad(k_vid, (0, 0, 0, pad_vid)) if pad_vid > 0 else k_vid
            v_vp = F.pad(v_vid, (0, 0, 0, pad_vid)) if pad_vid > 0 else v_vid

            q_blocks = q_vp.view(bsz, heads, n_blk, blk, head_dim)
            k_blocks = k_vp.view(bsz, heads, n_blk, blk, head_dim)
            v_blocks = v_vp.view(bsz, heads, n_blk, blk, head_dim)

            # Key validity per block (1 if real video token, 0 if trailing video padding)
            vid_tok_valid = torch.ones((n_blk * blk,), dtype=torch.bool, device=qp.device)
            if pad_vid > 0:
                vid_tok_valid[n_vid:] = False
            vid_blk_valid = vid_tok_valid.view(n_blk, blk)  # (n_blk, blk)

            k_ta = kp[:, :, :ta_valid_len] if ta_valid_len > 0 else None
            v_ta = vp[:, :, :ta_valid_len] if ta_valid_len > 0 else None

            out_vid_blocks = q_blocks.new_empty(q_blocks.shape)
            q_chunk = 4  # Bounded transient chunk (<= ~150-500 MiB even at 768p 124f!)
            for q0 in range(0, n_blk, q_chunk):
                q1 = min(n_blk, q0 + q_chunk)
                qc = q1 - q0
                idx_c = topk_idx[:, :, q0:q1, :]  # (B, H, qc, keep_k)
                gather_idx = idx_c.unsqueeze(-1).unsqueeze(-1).expand(bsz, heads, qc, keep_k, blk, head_dim)

                k_sel = torch.gather(
                    k_blocks.unsqueeze(2).expand(bsz, heads, qc, n_blk, blk, head_dim),
                    dim=3,
                    index=gather_idx,
                ).reshape(bsz, heads, qc, keep_k * blk, head_dim)
                v_sel = torch.gather(
                    v_blocks.unsqueeze(2).expand(bsz, heads, qc, n_blk, blk, head_dim),
                    dim=3,
                    index=gather_idx,
                ).reshape(bsz, heads, qc, keep_k * blk, head_dim)

                if k_ta is not None and v_ta is not None:
                    k_tile = torch.cat(
                        [k_ta.unsqueeze(2).expand(bsz, heads, qc, ta_valid_len, head_dim), k_sel], dim=3
                    )
                    v_tile = torch.cat(
                        [v_ta.unsqueeze(2).expand(bsz, heads, qc, ta_valid_len, head_dim), v_sel], dim=3
                    )
                else:
                    k_tile, v_tile = k_sel, v_sel

                q_tile = q_blocks[:, :, q0:q1]  # (B, H, qc, blk, head_dim)
                if pad_vid > 0:
                    sel_valid = vid_blk_valid[idx_c].reshape(bsz, heads, qc, keep_k * blk)
                    if ta_valid_len > 0:
                        ta_val = torch.ones((bsz, heads, qc, ta_valid_len), dtype=torch.bool, device=qp.device)
                        tile_mask = torch.cat([ta_val, sel_valid], dim=-1).unsqueeze(-2)  # (B, H, qc, 1, K_tile)
                    else:
                        tile_mask = sel_valid.unsqueeze(-2)
                    tile_out = F.scaled_dot_product_attention(
                        q_tile.reshape(bsz, heads * qc, blk, head_dim),
                        k_tile.reshape(bsz, heads * qc, -1, head_dim),
                        v_tile.reshape(bsz, heads * qc, -1, head_dim),
                        attn_mask=tile_mask.reshape(bsz, heads * qc, 1, -1),
                        is_causal=False,
                    )
                else:
                    tile_out = F.scaled_dot_product_attention(
                        q_tile.reshape(bsz, heads * qc, blk, head_dim),
                        k_tile.reshape(bsz, heads * qc, -1, head_dim),
                        v_tile.reshape(bsz, heads * qc, -1, head_dim),
                        is_causal=False,
                    )
                out_vid_blocks[:, :, q0:q1] = tile_out.view(bsz, heads, qc, blk, head_dim)

            out_packed[:, :, vid_slice] = out_vid_blocks.reshape(bsz, heads, n_blk * blk, head_dim)[:, :, :n_vid]

        out_seq = out_packed.permute(0, 2, 1, 3).reshape(bsz, s_pad, heads * head_dim)
        unpacked = unpack_modality_tile_aligned(out_seq, q_lay)
        return unpacked.view(bsz, seq_len, heads, head_dim).permute(0, 2, 1, 3).contiguous()


class DualSpectrumCacheManager:
    """Feature caching manager (`none | easycache | magcache | taylorseer | dual_spectrum`).

    Strictly enforces:
    - No caching on `num_inference_steps <= 4` unless explicitly overridden.
    - No 50-layer `K_vid / V_vid` caching (`46.68 GB` OOM): in `dual_spectrum` Audio Micro-Pass,
      video `K_vid, V_vid` are recomputed **layer-by-layer** from forecasted `h_vid` and freed immediately!
    """

    def __init__(self, config: SparseAndCacheConfig | None = None) -> None:
        self.config = config or SparseAndCacheConfig()
        validate_sparse_cache_config(self.config)
        self.history_states: list[torch.Tensor] = []
        self.history_residuals: list[torch.Tensor] = []
        self.last_vid_delta: float = float("inf")
        self.last_aud_delta: float = float("inf")

    def reset(self) -> None:
        self.history_states.clear()
        self.history_residuals.clear()
        self.last_vid_delta = float("inf")
        self.last_aud_delta = float("inf")

    def record_step_state(self, hidden_states: torch.Tensor, token_tags: torch.Tensor) -> tuple[float, float]:
        """Compute independent `delta_vid` (`shift=12.0`) and `delta_aud` (`shift=3.0`) monitors."""
        cur = hidden_states.detach().to("cpu", dtype=torch.float32)
        tags = token_tags.detach().to("cpu")
        if not self.history_states:
            self.history_states.append(cur)
            self.last_vid_delta = float("inf")
            self.last_aud_delta = float("inf")
            return self.last_vid_delta, self.last_aud_delta

        prev = self.history_states[-1]
        diff = cur - prev

        vid_mask = tags == 0
        aud_mask = tags == 2
        if bool(vid_mask.any()):
            self.last_vid_delta = float(
                (diff[:, vid_mask].norm() / prev[:, vid_mask].norm().clamp(min=1e-6)).item()
            )
        if bool(aud_mask.any()):
            self.last_aud_delta = float(
                (diff[:, aud_mask].norm() / prev[:, aud_mask].norm().clamp(min=1e-6)).item()
            )

        self.history_residuals.append(diff)
        self.history_states.append(cur)
        # Bound history window to at most 3 states (prevents unbounded RAM growth)
        if len(self.history_states) > 3:
            self.history_states.pop(0)
        if len(self.history_residuals) > 3:
            self.history_residuals.pop(0)

        return self.last_vid_delta, self.last_aud_delta

    def decide_step_action(self, step_idx: int) -> str:
        """Return `'full_compute'`, `'full_skip'`, or `'audio_micro_pass'`."""
        if self.config.cache_mode == "none" or step_idx < 2 or len(self.history_states) < 2:
            return "full_compute"

        vid_stable = self.last_vid_delta < self.config.video_cache_thresh
        aud_stable = self.last_aud_delta < self.config.audio_cache_thresh

        if self.config.cache_mode == "dual_spectrum":
            if vid_stable and aud_stable:
                return "full_skip"
            if vid_stable and not aud_stable:
                return "audio_micro_pass"
            return "full_compute"

        # EasyCache / MagCache / TaylorSeer single-threshold skip
        return "full_skip" if vid_stable else "full_compute"

    def forecast_hidden_states(self, device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
        """Forecast next hidden states from bounded `K<=3` history (`TaylorSeer`/`Spectrum`)."""
        if not self.history_states:
            raise RuntimeError("No cached hidden states available for forecast.")
        latest = self.history_states[-1].to(device=device, dtype=torch.float32)
        if len(self.history_residuals) >= 2 and self.config.cache_mode in ("taylorseer", "dual_spectrum"):
            d1 = self.history_residuals[-1].to(device=device, dtype=torch.float32)
            d0 = self.history_residuals[-2].to(device=device, dtype=torch.float32)
            # 2nd-order finite-diff Taylor extrapolation
            pred = latest + d1 + 0.5 * (d1 - d0)
        elif self.history_residuals:
            pred = latest + self.history_residuals[-1].to(device=device, dtype=torch.float32)
        else:
            pred = latest
        return pred.to(dtype=dtype)

    @torch.no_grad()
    def run_audio_micro_pass_layer(
        self,
        h_vid_forecast: torch.Tensor,
        h_ta: torch.Tensor,
        *,
        norm1: nn.Module,
        to_k_vid_fn: Callable[[torch.Tensor], torch.Tensor],
        to_v_vid_fn: Callable[[torch.Tensor], torch.Tensor],
        ta_block_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Execute Audio/Text Micro-Pass for ONE layer by recomputing `K_vid, V_vid` layer-by-layer.

        K_vid and V_vid are computed from forecasted `h_vid` strictly for this layer and
        discarded immediately on return — zero cross-layer K/V cache memory!
        """
        h_vid_norm = norm1(h_vid_forecast)
        k_vid_layer = to_k_vid_fn(h_vid_norm)
        v_vid_layer = to_v_vid_fn(h_vid_norm)
        updated_ta = ta_block_fn(h_ta, k_vid_layer, v_vid_layer)
        # Explicitly drop transient K_vid / V_vid references before returning
        del k_vid_layer, v_vid_layer, h_vid_norm
        return updated_ta
