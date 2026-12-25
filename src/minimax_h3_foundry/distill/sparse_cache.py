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
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

ATTENTION_BACKENDS: tuple[str, ...] = ("sdpa", "flash2", "sageattn2", "sparge_sage", "veda_modality_aware")
CACHE_MODES: tuple[str, ...] = ("none", "easycache", "magcache", "taylorseer", "dual_spectrum")

_ACTIVE_SPARGE_KEEP_RATIO: ContextVar[float | None] = ContextVar("_ACTIVE_SPARGE_KEEP_RATIO", default=None)
_TA_PREFIX_CACHE: dict[tuple[int, int, int, str], tuple[int, bool]] = {}


@contextmanager
def active_sparge_keep_ratio_context(keep_ratio: float | None) -> Iterator[None]:
    """Scoped per-step override for `SpargeSage-H3` `keep_ratio` (e.g. 0.70 on step 0, 0.45 on steps 1+)."""
    tok = _ACTIVE_SPARGE_KEEP_RATIO.set(keep_ratio)
    try:
        yield
    finally:
        _ACTIVE_SPARGE_KEEP_RATIO.reset(tok)


def _get_cached_ta_prefix(token_tags: torch.Tensor, device: torch.device) -> tuple[int, bool]:
    key = (id(token_tags), int(token_tags.data_ptr()), int(token_tags.numel()), str(device))
    cached = _TA_PREFIX_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_TA_PREFIX_CACHE) >= 8:
        _TA_PREFIX_CACHE.clear()
    tags_dev = token_tags.to(device=device, dtype=torch.long)
    ta_mask = tags_dev != 0
    ta_len = int(ta_mask.sum().item())
    is_prefix = (ta_len == 0) or bool(ta_mask[:ta_len].all().item())
    res = (ta_len, is_prefix)
    _TA_PREFIX_CACHE[key] = res
    return res


def has_sageattention() -> bool:
    return importlib.util.find_spec("sageattention") is not None


def has_flash_attn() -> bool:
    return importlib.util.find_spec("flash_attn") is not None


@lru_cache(maxsize=2)
def _get_flex_attention_fn(*, compiled: bool) -> Any:
    from torch.nn.attention.flex_attention import flex_attention

    if compiled:
        return torch.compile(flex_attention)
    return flex_attention


@dataclass
class SparseAndCacheConfig:
    """Validated configuration for sparse attention and step caching."""

    attention_backend: str = "veda_modality_aware"
    cache_mode: str = "none"
    num_inference_steps: int = 20
    allow_unsafe_cache_on_fewstep: bool = False
    video_sparsity: float = 0.75
    sparge_keep_ratio: float = 0.45
    sparge_step0_keep_ratio: float = 0.70
    sparge_local_band_blocks: int = 4
    sparge_rows_per_frame: int = 0
    sparge_pin_temporal_neighbors: bool = False
    sparge_use_fp8_pv: bool = False
    sparge_cdf_tau: float = 0.0
    tile_align_text_audio: int = 64
    tile_align_video: int = 128
    block_size: int = 64
    video_cache_thresh: float = 0.08
    audio_cache_thresh: float = 0.04
    max_consecutive_skips: int = 1
    protect_final_steps: int = 2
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
        *,
        out_buf: torch.Tensor | None = None,
        out_ta: torch.Tensor | None = None,
        skip_zone_b1: bool = False,
        reuse_q_as_out: bool = False,
        keep_ratio_mult: float = 1.0,
        free_v_after_quant: bool = False,
    ) -> torch.Tensor:
        """Execute attention over `(B, H, S, D)` with dense Audio/Text & BlockMask `flex_attention` Video.

        Never materializes a global `(B, H, n_vid, s_pad)` 4D bool mask (`75+ GB` OOM):
        uses `BlockMask.from_kv_blocks(...)` + `flex_attention` (`torch.compile` on CUDA).
        """
        backend = self.config.attention_backend
        if token_tags is None or backend == "sdpa":
            v_sdpa = value.to(query.dtype) if value.dtype != query.dtype else value
            return F.scaled_dot_product_attention(query, key, v_sdpa, is_causal=False)

        if backend == "sparge_sage":
            if has_sageattention() and query.is_cuda and query.shape[-1] in (64, 128):
                try:
                    from minimax_h3_foundry.distill.sparge_sage_triton import HAS_TRITON, sparge_sage_attn_h3

                    if HAS_TRITON:
                        ta_len, is_prefix = _get_cached_ta_prefix(token_tags, query.device)
                        if is_prefix:
                            eff_keep = _ACTIVE_SPARGE_KEEP_RATIO.get()
                            if eff_keep is None:
                                eff_keep = float(self.config.sparge_keep_ratio)
                            # Keep Step-0 global layout (eff_keep > 0.50) untouched; grade interior blocks on steps >= 1!
                            if float(eff_keep) <= 0.50 and abs(float(keep_ratio_mult) - 1.0) > 1e-6:
                                eff_keep = max(0.15, min(1.0, float(eff_keep) * float(keep_ratio_mult)))
                            return sparge_sage_attn_h3(
                                query,
                                key,
                                value,
                                ta_len=ta_len,
                                keep_ratio=float(eff_keep),
                                local_band_blocks=int(self.config.sparge_local_band_blocks),
                                rows_per_frame=int(self.config.sparge_rows_per_frame),
                                pin_temporal_neighbors=bool(self.config.sparge_pin_temporal_neighbors),
                                use_fp8_pv=bool(self.config.sparge_use_fp8_pv),
                                cdf_tau=float(self.config.sparge_cdf_tau),
                                out_buf=out_buf,
                                out_ta=out_ta,
                                skip_zone_b1=skip_zone_b1,
                                reuse_q_as_out=reuse_q_as_out,
                                free_v_after_quant=free_v_after_quant,
                            )
                except Exception as exc:
                    if not getattr(self, "_warned_sparge_fallback", False):
                        self._warned_sparge_fallback = True
                        warnings.warn(
                            f"SpargeSage-H3 failed ({type(exc).__name__}: {exc}); falling back to SageAttention2/SDPA.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
            backend = "sageattn2"

        if backend == "sageattn2":
            if has_sageattention() and query.is_cuda:
                try:
                    from sageattention import sageattn

                    tags_dev = token_tags.to(device=query.device, dtype=torch.long)
                    ta_mask = tags_dev != 0
                    vid_mask = tags_dev == 0
                    if bool(ta_mask.any()) and bool(vid_mask.any()):
                        # Fast zero-copy path when [Text | Audio] is a contiguous prefix (standard MiniMax-H3 layout)
                        ta_len = int(ta_mask.sum().item())
                        is_contiguous_prefix = bool(ta_mask[:ta_len].all().item())
                        out = query.new_empty(query.shape)
                        v_sdpa = value.to(query.dtype) if value.dtype != query.dtype else value
                        if is_contiguous_prefix:
                            if out_ta is not None:
                                out[:, :, :ta_len] = out_ta
                            else:
                                out[:, :, :ta_len] = F.scaled_dot_product_attention(
                                    query[:, :, :ta_len],
                                    key,
                                    v_sdpa,
                                    is_causal=False,
                                )
                            # sageattn mutates k in-place when smooth_k=True; safe after dense TA SDPA finishes
                            out[:, :, ta_len:] = sageattn(
                                query[:, :, ta_len:], key, value, tensor_layout="HND", is_causal=False
                            )
                        else:
                            out[:, :, ta_mask] = F.scaled_dot_product_attention(
                                query[:, :, ta_mask],
                                key,
                                v_sdpa,
                                is_causal=False,
                            )
                            out[:, :, vid_mask] = sageattn(
                                query[:, :, vid_mask], key, value, tensor_layout="HND", is_causal=False
                            )
                        return out
                    return sageattn(query, key, value, tensor_layout="HND", is_causal=False)
                except Exception as exc:
                    if not getattr(self, "_warned_sageattn_fallback", False):
                        self._warned_sageattn_fallback = True
                        warnings.warn(
                            f"SageAttention2 failed ({type(exc).__name__}: {exc}); falling back to dense SDPA.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
            # Dense FlashAttention/SDPA fallback when sageattention is unavailable; NEVER silently drop to sparse VEDA.
            v_sdpa = value.to(query.dtype) if value.dtype != query.dtype else value
            return F.scaled_dot_product_attention(query, key, v_sdpa, is_causal=False)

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
            if qp.is_cuda and qp.dtype in (torch.bfloat16, torch.float16):
                out_packed[:, :, :ta_valid_len] = F.scaled_dot_product_attention(
                    q_ta, k_valid_all, v_valid_all, is_causal=False
                )
            else:
                out_packed[:, :, :ta_valid_len] = F.scaled_dot_product_attention(
                    q_ta.float(), k_valid_all.float(), v_valid_all.float(), is_causal=False
                ).to(qp.dtype)

        # Zone A + Zone B2: Compiled FlexAttention BlockMask over Video queries (zero q_chunk loop / zero 4D mask!)
        n_vid = vid_slice.stop - vid_slice.start
        if n_vid > 0:
            from torch.nn.attention.flex_attention import BlockMask

            q_vid = qp[:, :, vid_slice]
            k_vid = kp[:, :, vid_slice]
            v_vid = vp[:, :, vid_slice]
            blk = self.config.block_size
            n_blk = max(1, (n_vid + blk - 1) // blk)
            topk_idx = self.select_topk_video_blocks(q_vid, k_vid)  # (B, H, n_blk, keep_k)

            pad_vid = n_blk * blk - n_vid
            q_vp = F.pad(q_vid, (0, 0, 0, pad_vid)) if pad_vid > 0 else q_vid
            k_vp = F.pad(k_vid, (0, 0, 0, pad_vid)) if pad_vid > 0 else k_vid
            v_vp = F.pad(v_vid, (0, 0, 0, pad_vid)) if pad_vid > 0 else v_vid

            ta_blk = (ta_valid_len + blk - 1) // blk if ta_valid_len > 0 else 0
            if ta_blk > 0:
                ta_pad = ta_blk * blk - ta_valid_len
                k_ta_src = kp[:, :, :ta_valid_len]
                v_ta_src = vp[:, :, :ta_valid_len]
                k_ta_blk = F.pad(k_ta_src, (0, 0, 0, ta_pad)) if ta_pad > 0 else k_ta_src
                v_ta_blk = F.pad(v_ta_src, (0, 0, 0, ta_pad)) if ta_pad > 0 else v_ta_src
                k_flex = torch.cat([k_ta_blk, k_vp], dim=2).contiguous()
                v_flex = torch.cat([v_ta_blk, v_vp], dim=2).contiguous()
            else:
                k_flex = k_vp.contiguous()
                v_flex = v_vp.contiguous()

            s_flex = (ta_blk + n_blk) * blk
            valid_flex = torch.zeros((s_flex,), dtype=torch.bool, device=qp.device)
            if ta_valid_len > 0:
                valid_flex[:ta_valid_len] = True
            valid_flex[ta_blk * blk : ta_blk * blk + n_vid] = True

            vid_cols = topk_idx.to(torch.int32) + ta_blk
            if ta_blk > 0:
                ta_cols = (
                    torch.arange(ta_blk, dtype=torch.int32, device=qp.device)
                    .view(1, 1, 1, ta_blk)
                    .expand(bsz, heads, n_blk, ta_blk)
                )
                keep_cols = torch.cat([ta_cols, vid_cols], dim=-1)
            else:
                keep_cols = vid_cols
            keep_cols = keep_cols.sort(dim=-1).values

            total_kv_blk = ta_blk + n_blk
            kv_num = torch.full((bsz, heads, n_blk), keep_cols.shape[-1], dtype=torch.int32, device=qp.device)
            kv_idx = torch.zeros((bsz, heads, n_blk, total_kv_blk), dtype=torch.int32, device=qp.device)
            kv_idx[..., : keep_cols.shape[-1]] = keep_cols

            blk_keep = torch.zeros((bsz, heads, n_blk, total_kv_blk), dtype=torch.bool, device=qp.device)
            blk_keep.scatter_(-1, keep_cols.long(), True)

            def _score_mod(
                score: torch.Tensor,
                b: torch.Tensor,
                h: torch.Tensor,
                q_idx: torch.Tensor,
                kv_idx_t: torch.Tensor,
            ) -> torch.Tensor:
                keep = blk_keep[b, h, q_idx // blk, kv_idx_t // blk] & valid_flex[kv_idx_t]
                return torch.where(keep, score, float("-inf"))

            block_mask = BlockMask.from_kv_blocks(
                kv_num,
                kv_idx,
                BLOCK_SIZE=(blk, blk),
                seq_lengths=(n_blk * blk, s_flex),
            )
            flex_fn = _get_flex_attention_fn(compiled=bool(qp.is_cuda))
            if qp.is_cuda:
                kernel_opts = {"BLOCK_M": blk, "BLOCK_N": blk} if blk in (64, 128) else None
                if kernel_opts is not None:
                    vid_out = flex_fn(
                        q_vp,
                        k_flex,
                        v_flex,
                        block_mask=block_mask,
                        score_mod=_score_mod,
                        kernel_options=kernel_opts,
                    )
                else:
                    vid_out = flex_fn(q_vp, k_flex, v_flex, block_mask=block_mask, score_mod=_score_mod)
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    vid_out = flex_fn(q_vp, k_flex, v_flex, block_mask=block_mask, score_mod=_score_mod)

            out_packed[:, :, vid_slice] = vid_out[:, :, :n_vid]
            del vid_out, q_vp, k_vp, v_vp, k_flex, v_flex, block_mask, blk_keep, kv_num, kv_idx, keep_cols, valid_flex

        del qp, kp, vp, k_valid_all, v_valid_all, k_lay, v_lay, q_seq, k_seq, v_seq
        out_seq = out_packed.permute(0, 2, 1, 3).reshape(bsz, s_pad, heads * head_dim)
        del out_packed
        unpacked = unpack_modality_tile_aligned(out_seq, q_lay)
        del out_seq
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
        self.accum_vid_delta: float = 0.0
        self.accum_aud_delta: float = 0.0
        self.consecutive_skips: int = 0
        self.steps_full_compute: int = 0
        self.steps_full_skip: int = 0
        self.steps_audio_micro_pass: int = 0

    def reset(self) -> None:
        self.history_states.clear()
        self.history_residuals.clear()
        self.last_vid_delta = float("inf")
        self.last_aud_delta = float("inf")
        self.accum_vid_delta = 0.0
        self.accum_aud_delta = 0.0
        self.consecutive_skips = 0
        self.steps_full_compute = 0
        self.steps_full_skip = 0
        self.steps_audio_micro_pass = 0

    def record_step_state(
        self,
        hidden_states: torch.Tensor,
        token_tags: torch.Tensor,
        *,
        action: str = "full_compute",
    ) -> tuple[float, float]:
        """Compute independent `delta_vid` (`shift=12.0`) and `delta_aud` (`shift=3.0`) monitors.

        Only true compute steps advance the velocity history; skipped steps accumulate drift budget
        instead of feeding synthetic extrapolated outputs back into `history_states`.
        """
        cur = hidden_states.detach().to("cpu", dtype=torch.float32)
        tags = token_tags.detach().to("cpu")

        if action == "full_skip":
            self.steps_full_skip += 1
            self.consecutive_skips += 1
            if math.isfinite(self.last_vid_delta):
                self.accum_vid_delta += max(self.last_vid_delta, 0.0)
            if math.isfinite(self.last_aud_delta):
                self.accum_aud_delta += max(self.last_aud_delta, 0.0)
            return self.last_vid_delta, self.last_aud_delta

        if action == "audio_micro_pass":
            self.steps_audio_micro_pass += 1
            self.consecutive_skips += 1
            if math.isfinite(self.last_vid_delta):
                self.accum_vid_delta += max(self.last_vid_delta, 0.0)
            if self.history_states:
                prev = self.history_states[-1]
                aud_mask = tags == 2
                if bool(aud_mask.any()):
                    aud_diff = cur[:, aud_mask] - prev[:, aud_mask]
                    self.last_aud_delta = float(
                        (aud_diff.norm() / prev[:, aud_mask].norm().clamp(min=1e-6)).item()
                    )
                    self.accum_aud_delta = 0.0
                    # Refresh cached audio slice in latest state with true micro-pass audio velocity
                    updated_latest = prev.clone()
                    updated_latest[:, aud_mask] = cur[:, aud_mask]
                    self.history_states[-1] = updated_latest
            return self.last_vid_delta, self.last_aud_delta

        self.steps_full_compute += 1
        self.consecutive_skips = 0
        self.accum_vid_delta = 0.0
        self.accum_aud_delta = 0.0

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

        # Protect final refinement steps on standard schedules (>=10 steps) so fine details & color never clip
        if (
            self.config.num_inference_steps >= 10
            and self.config.protect_final_steps > 0
            and step_idx >= self.config.num_inference_steps - self.config.protect_final_steps
        ):
            return "full_compute"

        max_skips = (
            max(2, self.config.max_consecutive_skips)
            if self.config.cache_mode in ("taylorseer", "dual_spectrum")
            else max(1, self.config.max_consecutive_skips)
        )
        # Enforce accumulated drift budget and consecutive-skip cap whenever trajectory delta is non-zero
        if self.last_vid_delta > 1e-6 and self.consecutive_skips >= max_skips:
            return "full_compute"

        vid_stable = (
            self.last_vid_delta < self.config.video_cache_thresh
            and (self.accum_vid_delta + self.last_vid_delta) < self.config.video_cache_thresh * 1.5
        )
        aud_stable = (
            self.last_aud_delta < self.config.audio_cache_thresh
            and (self.accum_aud_delta + self.last_aud_delta) < self.config.audio_cache_thresh * 1.5
        )

        if self.config.cache_mode == "dual_spectrum":
            if vid_stable and aud_stable:
                return "full_skip"
            if vid_stable and not aud_stable:
                return "audio_micro_pass"
            return "full_compute"

        # EasyCache / MagCache / TaylorSeer single-threshold skip
        return "full_skip" if vid_stable else "full_compute"

    def forecast_hidden_states(self, device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
        """Forecast next hidden states from bounded `K<=3` history (`EasyCache`=0th-order, `TaylorSeer`=damped)."""
        if not self.history_states:
            raise RuntimeError("No cached hidden states available for forecast.")
        latest = self.history_states[-1].to(device=device, dtype=torch.float32)
        if self.config.cache_mode in ("easycache", "magcache"):
            # Standard velocity reuse (0th-order hold) prevents linear-extrapolation highlight clipping
            return latest.to(dtype=dtype)

        if len(self.history_residuals) >= 2 and self.config.cache_mode in ("taylorseer", "dual_spectrum"):
            d1 = self.history_residuals[-1].to(device=device, dtype=torch.float32)
            d0 = self.history_residuals[-2].to(device=device, dtype=torch.float32)
            # Damped 2nd-order finite-diff Taylor extrapolation (decays cleanly across consecutive skips)
            damp = 0.5 ** max(self.consecutive_skips, 0)
            delta = damp * (d1 + 0.5 * (d1 - d0))
            max_norm = 0.25 * latest.norm().clamp(min=1e-6)
            d_norm = delta.norm()
            if float(d_norm.item()) > float(max_norm.item()):
                delta = delta * (max_norm / d_norm.clamp(min=1e-6))
            pred = latest + delta
        elif self.history_residuals:
            damp = 0.5 ** max(self.consecutive_skips, 0)
            pred = latest + damp * self.history_residuals[-1].to(device=device, dtype=torch.float32)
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
