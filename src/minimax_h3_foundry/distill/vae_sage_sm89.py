"""PROP-69A: Native SM89 CUDA `D=64` Dense ViT3D VAE Attention + Fused ConvRot-INT8 QKV Driver.

Compiles `csrc/vae_sage_sm89_d64.cu` once via `nvcc -ptx -> .version 8.7 -> Triton ptxas 12.8 -arch=sm_89`
(`Fix 69-1`) and exposes `@torch.library.custom_op("minimax_h3::vae_convrot_qkv_sm89_attn")` +
`@torch.library.custom_op("minimax_h3::vae_attn_sm89_d64")` for zero-graph-break `torch.compile(fullgraph=True)`.

Key memory/speed optimizations:
1. Single-pass `_vae_i32_qkv_rope_qint8_kvstats_kernel` (`BLOCK_M=128, D=64`) reads `acc_i32` ONCE,
   emits quantized `Q_int8_pad` + `Q_scale` directly from registers (never materializing `Q_fp16`!),
   and emits per-block `K_sum` + `V_sum/V_min/V_max` partials (eliminating separate K/V stats passes!).
2. Single-pass `_vae_kv_smooth_quant_d64_kernel` (`BLOCK_N=64, D=64`) applies exact OOB zero-mask (`Fix 69-1`)
   before per-block `K` amax and writes `K_int8_pad` + `V_fp8_blk` (`16`-col bijection, zero-padded tail).
3. `vae_sage_sm89_d64.cu` (`Q` in 8 regs, 3-stage 24 KB SMEM, 1 barrier/blk, 2 CTAs/SM, 0 spills)
   writes FP16 output directly in NHD `[B, S, H*64]` layout (eliminating `.transpose(1, 2).contiguous()`!).
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import re
import subprocess
from pathlib import Path

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


_CACHE_DIR = Path(os.environ.get("TORCH_EXTENSIONS_DIR", "/home/chikaitian/.cache/torch_extensions")) / "vae_sage_sm89_d64"
_CU_PATH = Path(__file__).resolve().parent.parent / "csrc" / "vae_sage_sm89_d64.cu"

_CU_LIB: ctypes.CDLL | None = None
_DEV_FUNCS: dict[int, dict[str, ctypes.c_void_p]] = {}
_DEV_MODS: dict[int, ctypes.c_void_p] = {}
_AVAIL_CACHE: bool | None = None
_VAE_ATTN_SCRATCH_CACHE: dict[tuple[int, int, int, int], dict[str, torch.Tensor]] = {}


def clear_vae_attn_scratch_cache() -> None:
    """Free reusable SM89 D=64 VAE attention scratch buffers between lifecycle stages."""
    _VAE_ATTN_SCRATCH_CACHE.clear()


def _get_vae_attn_scratch(
    dev: torch.device, bc: int, num_heads: int, seq_len: int, head_dim: int
) -> dict[str, torch.Tensor]:
    dev_idx = int(dev.index or 0)
    key = (dev_idx, bc, num_heads, seq_len)
    cached = _VAE_ATTN_SCRATCH_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_VAE_ATTN_SCRATCH_CACHE) >= 8:
        _VAE_ATTN_SCRATCH_CACHE.clear()
    n_q_blk = (seq_len + 127) // 128
    n_k_blk = (seq_len + 63) // 64
    bufs = {
        "q_i8": torch.empty((bc, num_heads, n_q_blk * 128, head_dim), dtype=torch.int8, device=dev),
        "q_sc": torch.empty((bc, num_heads, n_q_blk), dtype=torch.float32, device=dev),
        "k_fp16": torch.empty((bc, num_heads, seq_len, head_dim), dtype=torch.float16, device=dev),
        "v_fp16": torch.empty((bc, num_heads, seq_len, head_dim), dtype=torch.float16, device=dev),
        "k_sum": torch.empty((bc, num_heads, n_q_blk, head_dim), dtype=torch.float32, device=dev),
        "v_sum": torch.empty((bc, num_heads, n_q_blk, head_dim), dtype=torch.float32, device=dev),
        "v_min": torch.empty((bc, num_heads, n_q_blk, head_dim), dtype=torch.float32, device=dev),
        "v_max": torch.empty((bc, num_heads, n_q_blk, head_dim), dtype=torch.float32, device=dev),
        "v_mean": torch.empty((bc, num_heads, head_dim), dtype=torch.float32, device=dev),
        "v_scale": torch.empty((bc, num_heads, head_dim), dtype=torch.float32, device=dev),
        "k_i8": torch.empty((bc, num_heads, n_k_blk * 64, head_dim), dtype=torch.int8, device=dev),
        "k_sc": torch.empty((bc, num_heads, n_k_blk), dtype=torch.float32, device=dev),
        "v_fp8": torch.empty((bc, num_heads, n_k_blk, head_dim, 64), dtype=torch.float8_e4m3fn, device=dev),
    }
    _VAE_ATTN_SCRATCH_CACHE[key] = bufs
    return bufs


def _find_ptxas() -> str | None:
    if triton is not None:
        cand = Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "bin" / "ptxas"
        if cand.is_file():
            return str(cand)
    for p in ("/usr/local/cuda/bin/ptxas",):
        if Path(p).is_file():
            return p
    return None


def _find_nvcc() -> str | None:
    for p in ("/usr/local/cuda/bin/nvcc",):
        if Path(p).is_file():
            return p
    return None


def _compile_cubin() -> bytes:
    src = _CU_PATH.read_text(encoding="utf-8")
    src_hash = hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cubin_path = _CACHE_DIR / f"vae_sage_sm89_d64_{src_hash}.cubin"
    if cubin_path.is_file() and cubin_path.stat().st_size > 0:
        return cubin_path.read_bytes()

    nvcc = _find_nvcc()
    ptxas = _find_ptxas()
    if nvcc is None or ptxas is None:
        raise RuntimeError(f"Missing CUDA build tools: nvcc={nvcc}, ptxas={ptxas}")

    pid = os.getpid()
    ptx_path = _CACHE_DIR / f"vae_sage_sm89_d64_{src_hash}_{pid}.ptx"
    tmp_cubin = _CACHE_DIR / f"vae_sage_sm89_d64_{src_hash}_{pid}.cubin"
    try:
        subprocess.run(
            [nvcc, "-O3", "-arch=sm_89", "--use_fast_math", "-ptx", str(_CU_PATH), "-o", str(ptx_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        ptx_txt = ptx_path.read_text(encoding="utf-8")
        ptx_txt = re.sub(r"\.version\s+8\.\d+", ".version 8.7", ptx_txt, count=1)
        ptx_path.write_text(ptx_txt, encoding="utf-8")
        subprocess.run(
            [ptxas, "-O3", "-arch=sm_89", str(ptx_path), "-o", str(tmp_cubin)],
            check=True,
            capture_output=True,
            text=True,
        )
        os.replace(tmp_cubin, cubin_path)
        return cubin_path.read_bytes()
    finally:
        for p in (ptx_path, tmp_cubin):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass


def _get_cuda_driver() -> ctypes.CDLL:
    global _CU_LIB
    if _CU_LIB is None:
        lib = ctypes.CDLL("libcuda.so.1")
        lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        lib.cuModuleLoadData.restype = ctypes.c_int
        lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        lib.cuModuleGetFunction.restype = ctypes.c_int
        lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        lib.cuLaunchKernel.restype = ctypes.c_int
        _CU_LIB = lib
    return _CU_LIB


def _load_device_funcs(dev_idx: int) -> dict[str, ctypes.c_void_p]:
    cached = _DEV_FUNCS.get(dev_idx)
    if cached is not None:
        return cached
    cubin = _compile_cubin()
    lib = _get_cuda_driver()
    with torch.cuda.device(dev_idx):
        _ = torch.empty(1, device=f"cuda:{dev_idx}")
        mod = ctypes.c_void_p()
        rc = lib.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(cubin))
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData(vae_sage_sm89_d64) failed with CUDA driver error {rc}")
        funcs: dict[str, ctypes.c_void_p] = {}
        for name in ("vae_sage_sm89_d64_fwd_fp16", "vae_sage_sm89_d64_fwd_bf16"):
            fn = ctypes.c_void_p()
            rc = lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("ascii"))
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed with error {rc}")
            funcs[name] = fn
        _DEV_MODS[dev_idx] = mod
        _DEV_FUNCS[dev_idx] = funcs
        return funcs


def is_vae_sage_sm89_d64_available(device: torch.device | None = None) -> bool:
    """Return True iff SM89+ CUDA GPU and `vae_sage_sm89_d64.cubin` compiles/loads cleanly."""
    global _AVAIL_CACHE
    if os.environ.get("H3_DISABLE_SM89_VAE_ATTN", "0").strip().lower() in ("1", "true", "yes"):
        return False
    if not torch.cuda.is_available() or not HAS_TRITON:
        return False
    dev = device if (device is not None and device.type == "cuda") else torch.device("cuda", torch.cuda.current_device())
    major, minor = torch.cuda.get_device_capability(dev)
    if (major, minor) < (8, 9):
        return False
    if _AVAIL_CACHE is not None:
        return _AVAIL_CACHE
    try:
        _load_device_funcs(int(dev.index or 0))
        _AVAIL_CACHE = True
    except Exception:
        _AVAIL_CACHE = False
    return _AVAIL_CACHE


if HAS_TRITON:

    @triton.jit
    def _vae_i32_qkv_rope_qint8_kvstats_kernel(
        Acc_ptr,      # [B*S_pad, 3*H*64] int32
        XS_ptr,       # [B*S_pad] float32
        WS_ptr,       # [3*H*64] float32
        Bias_ptr,     # [3*H*64] float32 (dummy if not HAS_BIAS)
        Cos_ptr,      # [S, rot_dim]
        Sin_ptr,      # [S, rot_dim]
        Q_i8_ptr,     # [B, H, n_q_blk*128, 64] int8
        Q_sc_ptr,     # [B, H, n_q_blk] float32
        K_fp16_ptr,   # [B, H, S, 64] fp16
        V_fp16_ptr,   # [B, H, S, 64] fp16
        K_sum_ptr,    # [B, H, n_q_blk, 64] float32
        V_sum_ptr,    # [B, H, n_q_blk, 64] float32
        V_min_ptr,    # [B, H, n_q_blk, 64] float32
        V_max_ptr,    # [B, H, n_q_blk, 64] float32
        stride_acc_m,
        stride_cos_s,
        stride_sin_s,
        seq_len,
        n_q_blk,
        H,
        eps,
        sm_scale_log2,
        HAS_BIAS: tl.constexpr,
        HAS_ROPE: tl.constexpr,
        HALF_ROT: tl.constexpr,
        HALF_POW2: tl.constexpr,
        PASS_POW2: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Single-pass Int32 QKV -> QK-RMSNorm + 3D-RoPE -> Q_int8_pad + K/V fp16 + K/V block stats!"""
        blk_m = tl.program_id(0).to(tl.int64)
        off_h = tl.program_id(1).to(tl.int64)
        off_b = tl.program_id(2).to(tl.int64)

        offs_m = blk_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < seq_len
        flat_m = off_b * seq_len + offs_m
        xs = tl.load(XS_ptr + flat_m, mask=mask_m, other=0.0).to(tl.float32)[:, None]

        inner = H * HEAD_DIM
        q_col0 = off_h * HEAD_DIM
        k_col0 = inner + q_col0
        v_col0 = 2 * inner + q_col0
        acc_row_base = Acc_ptr + flat_m[:, None] * stride_acc_m

        bh = off_b * H + off_h
        offs_d = tl.arange(0, HEAD_DIM)
        stat_off = (bh * n_q_blk + blk_m) * HEAD_DIM + offs_d

        # 1. V [BLOCK_M, 64]: dequant + store V_fp16 + emit V_sum / V_min / V_max partials
        v_cols = v_col0 + offs_d
        v_ws = tl.load(WS_ptr + v_cols).to(tl.float32)[None, :]
        v_val = tl.load(acc_row_base + v_cols[None, :], mask=mask_m[:, None], other=0).to(tl.float32) * xs * v_ws
        if HAS_BIAS:
            v_val = v_val + tl.load(Bias_ptr + v_cols).to(tl.float32)[None, :]
        v_val = tl.where(mask_m[:, None], v_val, 0.0)
        kv_base = bh * seq_len * HEAD_DIM + offs_m[:, None] * HEAD_DIM + offs_d[None, :]
        tl.store(V_fp16_ptr + kv_base, v_val.to(tl.float16), mask=mask_m[:, None])
        tl.store(V_sum_ptr + stat_off, tl.sum(v_val, axis=0))
        tl.store(V_min_ptr + stat_off, tl.min(tl.where(mask_m[:, None], v_val, 1.0e30), axis=0))
        tl.store(V_max_ptr + stat_off, tl.max(tl.where(mask_m[:, None], v_val, -1.0e30), axis=0))

        # 2. Q & K: dequant + RMSNorm + optional 3D-RoPE
        if HAS_ROPE:
            offs_h = tl.arange(0, HALF_POW2)
            mask_h = offs_h < HALF_ROT
            mask_mh = mask_m[:, None] & mask_h[None, :]
            rot_end = 2 * HALF_ROT
            pass_len = HEAD_DIM - rot_end
            offs_p = tl.arange(0, PASS_POW2)
            mask_p = offs_p < pass_len
            mask_mp = mask_m[:, None] & mask_p[None, :]

            c_lo = tl.load(Cos_ptr + offs_m[:, None] * stride_cos_s + offs_h[None, :], mask=mask_mh, other=1.0).to(tl.float32)
            s_lo = tl.load(Sin_ptr + offs_m[:, None] * stride_sin_s + offs_h[None, :], mask=mask_mh, other=0.0).to(tl.float32)
            c_hi = tl.load(Cos_ptr + offs_m[:, None] * stride_cos_s + (HALF_ROT + offs_h)[None, :], mask=mask_mh, other=1.0).to(tl.float32)
            s_hi = tl.load(Sin_ptr + offs_m[:, None] * stride_sin_s + (HALF_ROT + offs_h)[None, :], mask=mask_mh, other=0.0).to(tl.float32)

            # Q
            q_lo = tl.load(acc_row_base + (q_col0 + offs_h)[None, :], mask=mask_mh, other=0).to(tl.float32) * xs
            q_hi = tl.load(acc_row_base + (q_col0 + HALF_ROT + offs_h)[None, :], mask=mask_mh, other=0).to(tl.float32) * xs
            q_lo = q_lo * tl.load(WS_ptr + q_col0 + offs_h, mask=mask_h, other=0.0).to(tl.float32)[None, :]
            q_hi = q_hi * tl.load(WS_ptr + q_col0 + HALF_ROT + offs_h, mask=mask_h, other=0.0).to(tl.float32)[None, :]
            if HAS_BIAS:
                q_lo = q_lo + tl.load(Bias_ptr + q_col0 + offs_h, mask=mask_h, other=0.0).to(tl.float32)[None, :]
                q_hi = q_hi + tl.load(Bias_ptr + q_col0 + HALF_ROT + offs_h, mask=mask_h, other=0.0).to(tl.float32)[None, :]
            if pass_len > 0:
                q_ps = tl.load(acc_row_base + (q_col0 + rot_end + offs_p)[None, :], mask=mask_mp, other=0).to(tl.float32) * xs
                q_ps = q_ps * tl.load(WS_ptr + q_col0 + rot_end + offs_p, mask=mask_p, other=0.0).to(tl.float32)[None, :]
                if HAS_BIAS:
                    q_ps = q_ps + tl.load(Bias_ptr + q_col0 + rot_end + offs_p, mask=mask_p, other=0.0).to(tl.float32)[None, :]
                q_ss = tl.sum(q_lo * q_lo, axis=1) + tl.sum(q_hi * q_hi, axis=1) + tl.sum(q_ps * q_ps, axis=1)
            else:
                q_ps = tl.zeros([BLOCK_M, PASS_POW2], dtype=tl.float32)
                q_ss = tl.sum(q_lo * q_lo, axis=1) + tl.sum(q_hi * q_hi, axis=1)
            q_rstd = tl.rsqrt(q_ss / HEAD_DIM + eps)[:, None]
            q_lo = q_lo * q_rstd
            q_hi = q_hi * q_rstd
            q_lo_r = tl.where(mask_mh, (q_lo * c_lo - q_hi * s_lo) * sm_scale_log2, 0.0)
            q_hi_r = tl.where(mask_mh, (q_hi * c_hi + q_lo * s_hi) * sm_scale_log2, 0.0)
            amax_q = tl.maximum(tl.max(tl.abs(q_lo_r)), tl.max(tl.abs(q_hi_r)))
            if pass_len > 0:
                q_ps_r = tl.where(mask_mp, q_ps * q_rstd * sm_scale_log2, 0.0)
                amax_q = tl.maximum(amax_q, tl.max(tl.abs(q_ps_r)))
            else:
                q_ps_r = q_ps
            q_sc = tl.maximum(amax_q / 127.0, 1e-12)
            q_inv = 1.0 / q_sc
            q_lo_q = q_lo_r * q_inv
            q_lo_q = tl.clamp(q_lo_q + 0.5 * tl.where(q_lo_q >= 0.0, 1.0, -1.0), -127.0, 127.0).to(tl.int8)
            q_hi_q = q_hi_r * q_inv
            q_hi_q = tl.clamp(q_hi_q + 0.5 * tl.where(q_hi_q >= 0.0, 1.0, -1.0), -127.0, 127.0).to(tl.int8)

            q_out_base = Q_i8_ptr + (bh * n_q_blk * BLOCK_M + offs_m[:, None]) * HEAD_DIM
            tl.store(q_out_base + offs_h[None, :], tl.where(mask_mh, q_lo_q, 0), mask=mask_h[None, :])
            tl.store(q_out_base + (HALF_ROT + offs_h)[None, :], tl.where(mask_mh, q_hi_q, 0), mask=mask_h[None, :])
            if pass_len > 0:
                q_ps_q = q_ps_r * q_inv
                q_ps_q = tl.clamp(q_ps_q + 0.5 * tl.where(q_ps_q >= 0.0, 1.0, -1.0), -127.0, 127.0).to(tl.int8)
                tl.store(q_out_base + (rot_end + offs_p)[None, :], tl.where(mask_mp, q_ps_q, 0), mask=mask_p[None, :])
            tl.store(Q_sc_ptr + bh * n_q_blk + blk_m, q_sc)

            # K
            k_lo = tl.load(acc_row_base + (k_col0 + offs_h)[None, :], mask=mask_mh, other=0).to(tl.float32) * xs
            k_hi = tl.load(acc_row_base + (k_col0 + HALF_ROT + offs_h)[None, :], mask=mask_mh, other=0).to(tl.float32) * xs
            k_lo = k_lo * tl.load(WS_ptr + k_col0 + offs_h, mask=mask_h, other=0.0).to(tl.float32)[None, :]
            k_hi = k_hi * tl.load(WS_ptr + k_col0 + HALF_ROT + offs_h, mask=mask_h, other=0.0).to(tl.float32)[None, :]
            if HAS_BIAS:
                k_lo = k_lo + tl.load(Bias_ptr + k_col0 + offs_h, mask=mask_h, other=0.0).to(tl.float32)[None, :]
                k_hi = k_hi + tl.load(Bias_ptr + k_col0 + HALF_ROT + offs_h, mask=mask_h, other=0.0).to(tl.float32)[None, :]
            if pass_len > 0:
                k_ps = tl.load(acc_row_base + (k_col0 + rot_end + offs_p)[None, :], mask=mask_mp, other=0).to(tl.float32) * xs
                k_ps = k_ps * tl.load(WS_ptr + k_col0 + rot_end + offs_p, mask=mask_p, other=0.0).to(tl.float32)[None, :]
                if HAS_BIAS:
                    k_ps = k_ps + tl.load(Bias_ptr + k_col0 + rot_end + offs_p, mask=mask_p, other=0.0).to(tl.float32)[None, :]
                k_ss = tl.sum(k_lo * k_lo, axis=1) + tl.sum(k_hi * k_hi, axis=1) + tl.sum(k_ps * k_ps, axis=1)
            else:
                k_ps = tl.zeros([BLOCK_M, PASS_POW2], dtype=tl.float32)
                k_ss = tl.sum(k_lo * k_lo, axis=1) + tl.sum(k_hi * k_hi, axis=1)
            k_rstd = tl.rsqrt(k_ss / HEAD_DIM + eps)[:, None]
            k_lo = k_lo * k_rstd
            k_hi = k_hi * k_rstd
            k_lo_r = tl.where(mask_mh, k_lo * c_lo - k_hi * s_lo, 0.0)
            k_hi_r = tl.where(mask_mh, k_hi * c_hi + k_lo * s_hi, 0.0)
            k_out_row = K_fp16_ptr + (bh * seq_len + offs_m[:, None]) * HEAD_DIM
            tl.store(k_out_row + offs_h[None, :], k_lo_r.to(tl.float16), mask=mask_mh)
            tl.store(k_out_row + (HALF_ROT + offs_h)[None, :], k_hi_r.to(tl.float16), mask=mask_mh)
            k_sum_base = K_sum_ptr + (bh * n_q_blk + blk_m) * HEAD_DIM
            tl.store(k_sum_base + offs_h, tl.sum(k_lo_r, axis=0), mask=mask_h)
            tl.store(k_sum_base + HALF_ROT + offs_h, tl.sum(k_hi_r, axis=0), mask=mask_h)
            if pass_len > 0:
                k_ps_r = tl.where(mask_mp, k_ps * k_rstd, 0.0)
                tl.store(k_out_row + (rot_end + offs_p)[None, :], k_ps_r.to(tl.float16), mask=mask_mp)
                tl.store(k_sum_base + rot_end + offs_p, tl.sum(k_ps_r, axis=0), mask=mask_p)
        else:
            q_cols = q_col0 + offs_d
            q_v = tl.load(acc_row_base + q_cols[None, :], mask=mask_m[:, None], other=0).to(tl.float32) * xs
            q_v = q_v * tl.load(WS_ptr + q_cols).to(tl.float32)[None, :]
            if HAS_BIAS:
                q_v = q_v + tl.load(Bias_ptr + q_cols).to(tl.float32)[None, :]
            q_rstd = tl.rsqrt(tl.sum(q_v * q_v, axis=1) / HEAD_DIM + eps)[:, None]
            q_v = tl.where(mask_m[:, None], q_v * q_rstd * sm_scale_log2, 0.0)
            q_sc = tl.maximum(tl.max(tl.abs(q_v)) / 127.0, 1e-12)
            q_q = q_v / q_sc
            q_q = tl.clamp(q_q + 0.5 * tl.where(q_q >= 0.0, 1.0, -1.0), -127.0, 127.0).to(tl.int8)
            q_out_base = Q_i8_ptr + (bh * n_q_blk * BLOCK_M + offs_m[:, None]) * HEAD_DIM + offs_d[None, :]
            tl.store(q_out_base, tl.where(mask_m[:, None], q_q, 0))
            tl.store(Q_sc_ptr + bh * n_q_blk + blk_m, q_sc)

            k_cols = k_col0 + offs_d
            k_v = tl.load(acc_row_base + k_cols[None, :], mask=mask_m[:, None], other=0).to(tl.float32) * xs
            k_v = k_v * tl.load(WS_ptr + k_cols).to(tl.float32)[None, :]
            if HAS_BIAS:
                k_v = k_v + tl.load(Bias_ptr + k_cols).to(tl.float32)[None, :]
            k_rstd = tl.rsqrt(tl.sum(k_v * k_v, axis=1) / HEAD_DIM + eps)[:, None]
            k_v = tl.where(mask_m[:, None], k_v * k_rstd, 0.0)
            tl.store(K_fp16_ptr + kv_base, k_v.to(tl.float16), mask=mask_m[:, None])
            tl.store(K_sum_ptr + stat_off, tl.sum(k_v, axis=0))

    @triton.jit
    def _vae_kv_smooth_quant_d64_kernel(
        K_fp16_ptr,   # [B, H, S, 64]
        V_fp16_ptr,   # [B, H, S, 64]
        K_mean_ptr,   # [B, H, 64]
        V_mean_ptr,   # [B, H, 64]
        V_scale_ptr,  # [B, H, 64]
        K_i8_ptr,     # [B, H, n_k_blk*64, 64] int8
        K_sc_ptr,     # [B, H, n_k_blk] float32
        V_fp8_ptr,    # [B, H, n_k_blk, 64, 64] float8e4nv (permuted 16-col bijection!)
        seq_len,
        n_k_blk,
        HEAD_DIM: tl.constexpr,
    ):
        """Fused single-pass smooth-K INT8 + smooth-V FP8-perm16 quantizer with exact OOB zero-mask (`Fix 69-1`)."""
        blk_n = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)

        offs_d = tl.arange(0, HEAD_DIM)
        offs_n = blk_n * 64 + tl.arange(0, 64)
        mask_n = offs_n < seq_len

        # 1. K: exact OOB zero-mask BEFORE per-block amax (Fix 69-1!)
        km = tl.load(K_mean_ptr + bh * HEAD_DIM + offs_d).to(tl.float32)[None, :]
        k_in = tl.load(
            K_fp16_ptr + (bh * seq_len + offs_n[:, None]) * HEAD_DIM + offs_d[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        k_sm = tl.where(mask_n[:, None], k_in - km, 0.0)
        k_sc = tl.maximum(tl.max(tl.abs(k_sm)) / 127.0, 1e-12)
        k_q = k_sm / k_sc
        k_q = tl.clamp(k_q + 0.5 * tl.where(k_q >= 0.0, 1.0, -1.0), -127.0, 127.0).to(tl.int8)
        tl.store(
            K_i8_ptr + (bh * n_k_blk * 64 + offs_n[:, None]) * HEAD_DIM + offs_d[None, :],
            tl.where(mask_n[:, None], k_q, 0),
        )
        tl.store(K_sc_ptr + bh * n_k_blk + blk_n, k_sc)

        # 2. V: 16-col bijection + zero-padded tail -> [B, H, n_k_blk, 64, 64] float8_e4m3fn
        j = tl.arange(0, 64)
        j16 = j & 15
        g16 = j & (~15)
        k_orig_in_blk = g16 + ((j16 & 1) | ((j16 & 2) << 2) | ((j16 & 12) >> 1))
        v_offs_n = blk_n * 64 + k_orig_in_blk
        v_mask_n = v_offs_n < seq_len

        vm = tl.load(V_mean_ptr + bh * HEAD_DIM + offs_d).to(tl.float32)[None, :]
        v_inv_sc = (1.0 / tl.load(V_scale_ptr + bh * HEAD_DIM + offs_d).to(tl.float32))[None, :]
        v_in = tl.load(
            V_fp16_ptr + (bh * seq_len + v_offs_n[:, None]) * HEAD_DIM + offs_d[None, :],
            mask=v_mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        v_q = tl.where(v_mask_n[:, None], (v_in - vm) * v_inv_sc, 0.0)
        v_q = tl.minimum(tl.maximum(v_q, -7.5), 7.5).to(tl.float8e4nv)
        v_t = tl.trans(v_q)  # [64, 64]
        tl.store(
            V_fp8_ptr + (bh * n_k_blk + blk_n) * (HEAD_DIM * 64) + offs_d[:, None] * 64 + j[None, :],
            v_t,
        )


def launch_vae_sage_sm89_d64_fwd(
    q_int8_pad: torch.Tensor,
    k_int8_pad: torch.Tensor,
    v_fp8_blk: torch.Tensor,
    v_mean: torch.Tensor,
    v_scale: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    out: torch.Tensor,
    *,
    qo_len: int,
    kv_len: int,
    out_layout: str = "nhd",
) -> None:
    """Launch native SM89 `D=64` dense VAE attention kernel (`out_layout` in `'nhd'`, `'hnd'`)."""
    b, h, q_pad, d = q_int8_pad.shape
    _, _, k_pad, _ = k_int8_pad.shape
    assert d == 64 and q_pad % 128 == 0 and k_pad % 64 == 0
    assert out.dtype in (torch.float16, torch.bfloat16)

    n_q_blk = q_pad // 128
    n_k_blk = k_pad // 64
    dev_idx = int(q_int8_pad.device.index or 0)
    funcs = _load_device_funcs(dev_idx)
    fn = funcs["vae_sage_sm89_d64_fwd_bf16" if out.dtype == torch.bfloat16 else "vae_sage_sm89_d64_fwd_fp16"]

    if out_layout == "nhd":
        # out shape: [B, S, H*64] or [B, S, H, 64]
        stride_oz = int(out.stride(0))
        stride_on = int(out.stride(1))
        stride_oh = 64 if out.ndim == 3 else int(out.stride(2))
    else:
        stride_oz = int(out.stride(0))
        stride_oh = int(out.stride(1))
        stride_on = int(out.stride(2))

    args = [
        ctypes.c_void_p(q_int8_pad.data_ptr()),
        ctypes.c_void_p(k_int8_pad.data_ptr()),
        ctypes.c_void_p(v_fp8_blk.data_ptr()),
        ctypes.c_void_p(v_mean.data_ptr()),
        ctypes.c_void_p(v_scale.data_ptr()),
        ctypes.c_void_p(q_scale.data_ptr()),
        ctypes.c_void_p(k_scale.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_int64(stride_oz),
        ctypes.c_int64(stride_oh),
        ctypes.c_int64(stride_on),
        ctypes.c_int32(int(qo_len)),
        ctypes.c_int32(int(kv_len)),
        ctypes.c_int32(int(n_q_blk)),
        ctypes.c_int32(int(n_k_blk)),
        ctypes.c_int32(int(h)),
    ]
    c_params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(q_int8_pad.device).cuda_stream))
    lib = _get_cuda_driver()
    rc = lib.cuLaunchKernel(fn, n_q_blk, h, b, 256, 1, 1, 0, stream_ptr, c_params, None)
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel(vae_sage_sm89_d64) failed with error {rc}")


def vae_convrot_qkv_sm89_attn_impl(
    hidden_states: torch.Tensor,
    norm1_w: torch.Tensor | None,
    qkv_w_q: torch.Tensor,
    qkv_w_scale: torch.Tensor,
    qkv_bias: torch.Tensor | None,
    cos_2d: torch.Tensor | None,
    sin_2d: torch.Tensor | None,
    num_heads: int,
    head_dim: int,
    norm1_eps: float,
    qk_eps: float,
    max_chunk_tokens: int = 25200,
    qx_prequant: torch.Tensor | None = None,
    xs_prequant: torch.Tensor | None = None,
) -> torch.Tensor:
    """PROP-69A + PROP-73B/C: `norm1 + ConvRot-INT8 to_qkv + QKNorm/3D-RoPE + SM89 D=64 v2 Attn -> NHD [B, S, H*64]`.

    Supports zero-copy pre-quantized `(qx_prequant, xs_prequant)` from block `i-1` (`Fix 73-2`) and
    L2-hot `b_step` chunking (`Fix 73-3`).
    """
    from minimax_h3_foundry.quant.vae_epilogue_sm89 import sm89_vae_rmsnorm_b4_int8

    bsz, seq_len, d_in = int(hidden_states.shape[0]), int(hidden_states.shape[1]), int(hidden_states.shape[2])
    assert head_dim == 64
    dev = hidden_states.device
    out_dtype = torch.float16 if hidden_states.dtype == torch.float32 else hidden_states.dtype

    has_rope = cos_2d is not None and sin_2d is not None
    if has_rope:
        assert cos_2d is not None and sin_2d is not None
        cos_c = cos_2d.contiguous()
        sin_c = sin_2d.contiguous()
        rot_dim = int(cos_c.shape[-1])
        half_rot = rot_dim // 2
        half_pow2 = max(16, 1 << (half_rot - 1).bit_length())
        pass_len = head_dim - rot_dim
        pass_pow2 = max(16, 1 << (pass_len - 1).bit_length()) if pass_len > 0 else 16
        stride_cos_s = cos_c.stride(0)
        stride_sin_s = sin_c.stride(0)
    else:
        cos_c = qkv_w_scale
        sin_c = qkv_w_scale
        half_rot = 16
        half_pow2 = 16
        pass_pow2 = 16
        stride_cos_s = 0
        stride_sin_s = 0

    sm_scale_log2 = (1.0 / math.sqrt(float(head_dim))) * 1.4426950408889634
    n_q_blk = (seq_len + 127) // 128
    n_k_blk = (seq_len + 63) // 64
    w_t = qkv_w_q.t()
    has_bias = qkv_bias is not None
    bias_ptr = qkv_bias if qkv_bias is not None else qkv_w_scale

    env_bstep = os.environ.get("MINIMAX_H3_VAE_BSTEP", "")
    if env_bstep.isdigit() and int(env_bstep) > 0:
        b_step = min(bsz, int(env_bstep))
    else:
        b_step = max(1, int(max_chunk_tokens) // max(1, seq_len))
    out_nhd = torch.empty((bsz, seq_len, num_heads * head_dim), dtype=out_dtype, device=dev)

    has_preq = (qx_prequant is not None) and (xs_prequant is not None) and (qx_prequant.numel() > 0)
    for b0 in range(0, bsz, b_step):
        b1 = min(b0 + b_step, bsz)
        bc = b1 - b0
        m_cur = bc * seq_len
        if has_preq:
            assert qx_prequant is not None and xs_prequant is not None
            r0 = b0 * seq_len
            m_pad = m_cur + ((-m_cur) % 8)
            if m_pad <= 16:
                m_pad = 24
            if r0 + m_pad <= int(qx_prequant.shape[0]):
                qx = qx_prequant[r0 : r0 + m_pad]
            else:
                qx = torch.nn.functional.pad(qx_prequant[r0 : r0 + m_cur], (0, 0, 0, m_pad - m_cur))
            xs = xs_prequant[r0 : r0 + m_cur]
        else:
            x_2d = hidden_states[b0:b1].reshape(m_cur, d_in)
            qx, xs = sm89_vae_rmsnorm_b4_int8(x_2d, norm1_w, eps=norm1_eps)
        acc_i32 = torch._int_mm(qx, w_t)
        if not has_preq:
            del qx

        bufs = _get_vae_attn_scratch(dev, bc, num_heads, seq_len, head_dim)
        q_i8 = bufs["q_i8"]
        q_sc = bufs["q_sc"]
        k_fp16 = bufs["k_fp16"]
        v_fp16 = bufs["v_fp16"]
        k_sum = bufs["k_sum"]
        v_sum = bufs["v_sum"]
        v_min = bufs["v_min"]
        v_max = bufs["v_max"]

        k_i8 = bufs["k_i8"]
        k_sc = bufs["k_sc"]
        v_fp8 = bufs["v_fp8"]

        use_sm89_qkv = False
        if head_dim == 64 and has_rope and half_rot == 24:
            from minimax_h3_foundry.distill.vae_qkv_sm89 import (
                is_vae_qkv_sm89_available,
                launch_vae_kv_reduce_smooth_quant_d64_sm89,
                launch_vae_qkv_rope_qint8_kvstats_sm89,
            )

            use_sm89_qkv = is_vae_qkv_sm89_available(dev)

        if use_sm89_qkv:
            # PROP-78A (Fix 78-1): Native SM89 CUDA QKV-RoPE + Fused KV-Reduce-Smooth-Quant (2.06x, -0.615 s/vid!)
            cos_f32 = cos_c if cos_c.dtype == torch.float32 else cos_c.float().contiguous()
            sin_f32 = sin_c if sin_c.dtype == torch.float32 else sin_c.float().contiguous()
            v_mean = bufs["v_mean"]
            v_scale = bufs["v_scale"]
            launch_vae_qkv_rope_qint8_kvstats_sm89(
                acc_i32,
                xs,
                qkv_w_scale,
                bias_ptr if has_bias else None,
                cos_f32,
                sin_f32,
                q_i8,
                q_sc,
                k_fp16,
                v_fp16,
                k_sum,
                v_sum,
                v_min,
                v_max,
                bc=bc,
                h_heads=num_heads,
                seq_len=seq_len,
                n_q_blk=n_q_blk,
                eps=float(qk_eps),
                sm_scale_log2=sm_scale_log2,
            )
            del acc_i32
            if not has_preq:
                del xs
            launch_vae_kv_reduce_smooth_quant_d64_sm89(
                k_fp16,
                v_fp16,
                k_sum,
                v_sum,
                v_min,
                v_max,
                v_mean,
                v_scale,
                k_i8,
                k_sc,
                v_fp8,
                bc=bc,
                h_heads=num_heads,
                seq_len=seq_len,
                n_q_blk=n_q_blk,
                n_k_blk=n_k_blk,
            )
        else:
            _vae_i32_qkv_rope_qint8_kvstats_kernel[(n_q_blk, num_heads, bc)](
                acc_i32,
                xs,
                qkv_w_scale,
                bias_ptr,
                cos_c,
                sin_c,
                q_i8,
                q_sc,
                k_fp16,
                v_fp16,
                k_sum,
                v_sum,
                v_min,
                v_max,
                acc_i32.stride(0),
                stride_cos_s,
                stride_sin_s,
                seq_len,
                n_q_blk,
                num_heads,
                float(qk_eps),
                sm_scale_log2,
                HAS_BIAS=has_bias,
                HAS_ROPE=has_rope,
                HALF_ROT=half_rot,
                HALF_POW2=half_pow2,
                PASS_POW2=pass_pow2,
                HEAD_DIM=head_dim,
                BLOCK_M=128,
                num_warps=8,
            )
            del acc_i32
            if not has_preq:
                del xs

            inv_s = 1.0 / float(seq_len)
            k_mean = (k_sum.sum(dim=2) * inv_s).contiguous()
            v_mean = (v_sum.sum(dim=2) * inv_s).contiguous()
            v_amax = torch.maximum(v_max.amax(dim=2) - v_mean, v_mean - v_min.amin(dim=2))
            v_scale = (v_amax / 7.5).clamp(min=1e-6).contiguous()
            del v_amax

            _vae_kv_smooth_quant_d64_kernel[(n_k_blk, bc * num_heads)](
                k_fp16,
                v_fp16,
                k_mean,
                v_mean,
                v_scale,
                k_i8,
                k_sc,
                v_fp8,
                seq_len,
                n_k_blk,
                HEAD_DIM=head_dim,
                num_warps=4,
            )
            del k_mean

        launch_vae_sage_sm89_d64_fwd(
            q_i8,
            k_i8,
            v_fp8,
            v_mean,
            v_scale,
            q_sc,
            k_sc,
            out_nhd[b0:b1],
            qo_len=seq_len,
            kv_len=seq_len,
            out_layout="nhd",
        )
        del v_mean, v_scale

    return out_nhd


def vae_attn_sm89_d64_hnd_impl(
    q_hnd: torch.Tensor,
    k_hnd: torch.Tensor,
    v_hnd: torch.Tensor,
) -> torch.Tensor:
    """Standalone SM89 `D=64` dense attention from `(B, H, S, 64)` FP16/BF16 -> NHD `[B, S, H*64]`."""
    from minimax_h3_foundry.distill.sparge_sage_triton import quant_q_per_block_int8_with_pool

    b, h, s, d = q_hnd.shape
    assert d == 64
    dev = q_hnd.device
    q_i8, q_sc, _ = quant_q_per_block_int8_with_pool(q_hnd, block_m=128, pad_to_block=True, return_pool=False)
    k_mean = k_hnd.float().mean(dim=2).contiguous()
    v_mean = v_hnd.float().mean(dim=2).contiguous()
    v_amax = torch.maximum(v_hnd.float().amax(dim=2) - v_mean, v_mean - v_hnd.float().amin(dim=2))
    v_scale = (v_amax / 7.5).clamp(min=1e-6).contiguous()
    n_k_blk = (s + 63) // 64
    k_i8 = torch.empty((b, h, n_k_blk * 64, d), dtype=torch.int8, device=dev)
    k_sc = torch.empty((b, h, n_k_blk), dtype=torch.float32, device=dev)
    v_fp8 = torch.empty((b, h, n_k_blk, d, 64), dtype=torch.float8_e4m3fn, device=dev)
    _vae_kv_smooth_quant_d64_kernel[(n_k_blk, b * h)](
        k_hnd.contiguous().to(torch.float16),
        v_hnd.contiguous().to(torch.float16),
        k_mean,
        v_mean,
        v_scale,
        k_i8,
        k_sc,
        v_fp8,
        s,
        n_k_blk,
        HEAD_DIM=d,
        num_warps=4,
    )
    out_nhd = torch.empty((b, s, h * d), dtype=q_hnd.dtype, device=dev)
    launch_vae_sage_sm89_d64_fwd(
        q_i8, k_i8, v_fp8, v_mean, v_scale, q_sc, k_sc, out_nhd, qo_len=s, kv_len=s, out_layout="nhd"
    )
    return out_nhd


# Register zero-graph-break custom ops for `torch.compile(fullgraph=True)` (`Fix 69-1`)
_HAS_VAE_SM89_CUSTOM_OPS = False
if hasattr(torch, "library") and hasattr(torch.library, "custom_op"):
    try:

        @torch.library.custom_op("minimax_h3::vae_convrot_qkv_sm89_attn", mutates_args=())
        def _vae_convrot_qkv_sm89_attn_op(
            hidden_states: torch.Tensor,
            norm1_w: torch.Tensor | None,
            qkv_w_q: torch.Tensor,
            qkv_w_scale: torch.Tensor,
            qkv_bias: torch.Tensor | None,
            cos_2d: torch.Tensor | None,
            sin_2d: torch.Tensor | None,
            num_heads: int,
            head_dim: int,
            norm1_eps: float,
            qk_eps: float,
            max_chunk_tokens: int,
        ) -> torch.Tensor:
            return vae_convrot_qkv_sm89_attn_impl(
                hidden_states,
                norm1_w,
                qkv_w_q,
                qkv_w_scale,
                qkv_bias,
                cos_2d,
                sin_2d,
                num_heads,
                head_dim,
                norm1_eps,
                qk_eps,
                max_chunk_tokens=max_chunk_tokens,
            )

        @_vae_convrot_qkv_sm89_attn_op.register_fake
        def _vae_convrot_qkv_sm89_attn_fake(
            hidden_states: torch.Tensor,
            norm1_w: torch.Tensor | None,
            qkv_w_q: torch.Tensor,
            qkv_w_scale: torch.Tensor,
            qkv_bias: torch.Tensor | None,
            cos_2d: torch.Tensor | None,
            sin_2d: torch.Tensor | None,
            num_heads: int,
            head_dim: int,
            norm1_eps: float,
            qk_eps: float,
            max_chunk_tokens: int,
        ) -> torch.Tensor:
            bsz, seq_len = hidden_states.shape[0], hidden_states.shape[1]
            out_dt = torch.float16 if hidden_states.dtype == torch.float32 else hidden_states.dtype
            return hidden_states.new_empty((bsz, seq_len, num_heads * head_dim), dtype=out_dt)

        @torch.library.custom_op("minimax_h3::vae_convrot_qkv_sm89_attn_prequant", mutates_args=())
        def _vae_convrot_qkv_sm89_attn_prequant_op(
            hidden_states: torch.Tensor,
            qx_prequant: torch.Tensor,
            xs_prequant: torch.Tensor,
            qkv_w_q: torch.Tensor,
            qkv_w_scale: torch.Tensor,
            qkv_bias: torch.Tensor | None,
            cos_2d: torch.Tensor | None,
            sin_2d: torch.Tensor | None,
            num_heads: int,
            head_dim: int,
            qk_eps: float,
            max_chunk_tokens: int,
        ) -> torch.Tensor:
            return vae_convrot_qkv_sm89_attn_impl(
                hidden_states,
                None,
                qkv_w_q,
                qkv_w_scale,
                qkv_bias,
                cos_2d,
                sin_2d,
                num_heads,
                head_dim,
                1e-5,
                qk_eps,
                max_chunk_tokens=max_chunk_tokens,
                qx_prequant=qx_prequant,
                xs_prequant=xs_prequant,
            )

        @_vae_convrot_qkv_sm89_attn_prequant_op.register_fake
        def _vae_convrot_qkv_sm89_attn_prequant_fake(
            hidden_states: torch.Tensor,
            qx_prequant: torch.Tensor,
            xs_prequant: torch.Tensor,
            qkv_w_q: torch.Tensor,
            qkv_w_scale: torch.Tensor,
            qkv_bias: torch.Tensor | None,
            cos_2d: torch.Tensor | None,
            sin_2d: torch.Tensor | None,
            num_heads: int,
            head_dim: int,
            qk_eps: float,
            max_chunk_tokens: int,
        ) -> torch.Tensor:
            bsz, seq_len = hidden_states.shape[0], hidden_states.shape[1]
            out_dt = torch.float16 if hidden_states.dtype == torch.float32 else hidden_states.dtype
            return hidden_states.new_empty((bsz, seq_len, num_heads * head_dim), dtype=out_dt)

        @torch.library.custom_op("minimax_h3::vae_attn_sm89_d64", mutates_args=())
        def _vae_attn_sm89_d64_op(
            q_hnd: torch.Tensor,
            k_hnd: torch.Tensor,
            v_hnd: torch.Tensor,
        ) -> torch.Tensor:
            return vae_attn_sm89_d64_hnd_impl(q_hnd, k_hnd, v_hnd)

        @_vae_attn_sm89_d64_op.register_fake
        def _vae_attn_sm89_d64_fake(
            q_hnd: torch.Tensor,
            k_hnd: torch.Tensor,
            v_hnd: torch.Tensor,
        ) -> torch.Tensor:
            return q_hnd.new_empty((q_hnd.shape[0], q_hnd.shape[2], q_hnd.shape[1] * q_hnd.shape[3]))

        _HAS_VAE_SM89_CUSTOM_OPS = True
    except Exception:
        _HAS_VAE_SM89_CUSTOM_OPS = False
