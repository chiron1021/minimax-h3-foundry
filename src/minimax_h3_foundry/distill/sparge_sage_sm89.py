"""PROP-65A: Native SM89 CUDA `mma.sync` `SpargeSage-H3` Driver (`QK-INT8` + `660.6 TFLOPS` `PV-FP8-E4M3-FP16acc`).

Compiles `csrc/sparge_sage_sm89.cu` once via:
  `/usr/local/cuda/bin/nvcc -O3 -arch=sm_89 --use_fast_math -ptx`
  -> bump `.version 8.x` to `.version 8.7`
  -> Triton's bundled `ptxas` (`CUDA 12.8`, full SM89 FP8-E4M3 `f16`-acc MMA support!)
  -> cached `.cubin` under `/home/chikaitian/.cache/torch_extensions/`
and launches directly on PyTorch's active CUDA stream via `libcuda.so.1` (`cuModuleLoadData` + `cuLaunchKernel`).

Also includes the ultra-fast Triton quantizer `_smooth_quant_v_fp8_blk64_perm16_kernel` that outputs
`V_fp8` directly in `[B, H_kv, n_k_blk, 128, 64]` with the exact zero-shuffle 16-column bijection
(`k_orig = (j & 1) | ((j & 2) << 2) | ((j & 12) >> 1)`) and zero-padded tail columns!
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


_CACHE_DIR = Path(os.environ.get("TORCH_EXTENSIONS_DIR", "/home/chikaitian/.cache/torch_extensions")) / "sparge_sage_sm89"
_CU_PATH = Path(__file__).resolve().parent.parent / "csrc" / "sparge_sage_sm89.cu"

_CU_LIB: ctypes.CDLL | None = None
_DEV_FUNCS: dict[int, dict[str, ctypes.c_void_p]] = {}
_DEV_MODS: dict[int, ctypes.c_void_p] = {}
_SM89_AVAIL_CACHE: bool | None = None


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
    cubin_path = _CACHE_DIR / f"sparge_sage_sm89_{src_hash}.cubin"
    if cubin_path.is_file() and cubin_path.stat().st_size > 0:
        return cubin_path.read_bytes()

    nvcc = _find_nvcc()
    ptxas = _find_ptxas()
    if nvcc is None or ptxas is None:
        raise RuntimeError(f"Missing CUDA build tools: nvcc={nvcc}, ptxas={ptxas}")

    pid = os.getpid()
    ptx_path = _CACHE_DIR / f"sparge_sage_sm89_{src_hash}_{pid}.ptx"
    tmp_cubin = _CACHE_DIR / f"sparge_sage_sm89_{src_hash}_{pid}.cubin"
    try:
        subprocess.run(
            [
                nvcc,
                "-O3",
                "-arch=sm_89",
                "--use_fast_math",
                "-ptx",
                str(_CU_PATH),
                "-o",
                str(ptx_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        ptx_txt = ptx_path.read_text(encoding="utf-8")
        # Bump `.version 8.x` -> `.version 8.7` so Triton's ptxas 12.8 assembles SM89 FP8-E4M3 f16-acc MMA!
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
        lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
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
    # Ensure PyTorch CUDA context is current on dev_idx
    with torch.cuda.device(dev_idx):
        _ = torch.empty(1, device=f"cuda:{dev_idx}")
        mod = ctypes.c_void_p()
        rc = lib.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(cubin))
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData failed with CUDA driver error {rc}")
        funcs: dict[str, ctypes.c_void_p] = {}
        for name in (
            "sparge_sage_sm89_fwd_bf16_fixed",
            "sparge_sage_sm89_fwd_bf16_ragged",
            "sparge_sage_sm89_fwd_fp16_fixed",
            "sparge_sage_sm89_fwd_fp16_ragged",
        ):
            fn = ctypes.c_void_p()
            rc = lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("ascii"))
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed with error {rc}")
            funcs[name] = fn
        _DEV_MODS[dev_idx] = mod
        _DEV_FUNCS[dev_idx] = funcs
        return funcs


def is_sparge_sage_sm89_available(device: torch.device | None = None) -> bool:
    """Return True iff running on SM89+ CUDA GPU and SM89 `.cubin` compiles/loads cleanly."""
    global _SM89_AVAIL_CACHE
    if os.environ.get("H3_DISABLE_SM89_SPARGE", "0").strip().lower() in ("1", "true", "yes"):
        return False
    if not torch.cuda.is_available() or not HAS_TRITON:
        return False
    dev = device if (device is not None and device.type == "cuda") else torch.device("cuda", torch.cuda.current_device())
    major, minor = torch.cuda.get_device_capability(dev)
    if (major, minor) < (8, 9):
        return False
    if _SM89_AVAIL_CACHE is not None:
        return _SM89_AVAIL_CACHE
    try:
        _load_device_funcs(int(dev.index or 0))
        _SM89_AVAIL_CACHE = True
    except Exception:
        _SM89_AVAIL_CACHE = False
    return _SM89_AVAIL_CACHE


if HAS_TRITON:

    @triton.jit
    def _v_stats_partial_kernel(
        V_in,
        Part_sum,
        Part_min,
        Part_max,
        stride_vz,
        stride_vh,
        stride_vn,
        stride_vd,
        kv_len,
        H_kv,
        n_splits,
        split_len,
        HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Parallel single-pass V min/max/sum across `n_splits` S-chunks per head (full 128-SM saturation!)."""
        sp_id = tl.program_id(0).to(tl.int64)
        off_bh = tl.program_id(1).to(tl.int64)
        off_z = off_bh // H_kv
        off_h = off_bh % H_kv
        offs_d = tl.arange(0, HEAD_DIM)
        v_base = V_in + off_z * stride_vz + off_h * stride_vh

        s_start = sp_id * split_len
        s_end = tl.minimum(s_start + split_len, kv_len)
        sum_v = tl.zeros([HEAD_DIM], dtype=tl.float32)
        min_v = tl.zeros([HEAD_DIM], dtype=tl.float32) + 1.0e30
        max_v = tl.zeros([HEAD_DIM], dtype=tl.float32) - 1.0e30
        for start_n in range(s_start, s_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < s_end
            ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
            vals = tl.load(ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
            sum_v += tl.sum(vals, axis=0)
            v_min_c = tl.where(mask_n[:, None], vals, 1.0e30)
            v_max_c = tl.where(mask_n[:, None], vals, -1.0e30)
            min_v = tl.minimum(min_v, tl.min(v_min_c, axis=0))
            max_v = tl.maximum(max_v, tl.max(v_max_c, axis=0))
        out_off = (off_bh * n_splits + sp_id) * HEAD_DIM + offs_d
        tl.store(Part_sum + out_off, sum_v)
        tl.store(Part_min + out_off, min_v)
        tl.store(Part_max + out_off, max_v)

    @triton.jit
    def _v_quant_fp8_blk64_perm16_kernel(
        V_in,
        V_mean_ptr,
        V_scale_ptr,
        V_out,
        stride_vz,
        stride_vh,
        stride_vn,
        stride_vd,
        kv_len,
        n_k_blk,
        H_kv,
        HEAD_DIM: tl.constexpr,
    ):
        """Parallel per-block (64 tokens) FP8-E4M3 quantizer -> `[B, H_kv, n_k_blk, 128, 64]` with 16-col bijection!

        Scales `(V - mean)` into `[-7.5, 7.5]` paired with `P * 128.0` in `[0, 128]`
        (`64 * 128 * 7.5 = 61,440 < 65,504`, zero FP16 overflow + 8× finer small-P resolution!).
        """
        blk_n = tl.program_id(0).to(tl.int64)
        off_bh = tl.program_id(1).to(tl.int64)
        off_z = off_bh // H_kv
        off_h = off_bh % H_kv

        offs_d = tl.arange(0, HEAD_DIM)
        j = tl.arange(0, 64)
        j16 = j & 15
        g16 = j & (~15)
        k_orig_in_blk = g16 + ((j16 & 1) | ((j16 & 2) << 2) | ((j16 & 12) >> 1))
        offs_n = blk_n * 64 + k_orig_in_blk
        mask_n = offs_n < kv_len

        mean_v = tl.load(V_mean_ptr + off_bh * HEAD_DIM + offs_d).to(tl.float32)
        inv_scale = 1.0 / tl.load(V_scale_ptr + off_bh * HEAD_DIM + offs_d).to(tl.float32)

        v_base = V_in + off_z * stride_vz + off_h * stride_vh
        ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        vals = tl.load(ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
        q = tl.where(mask_n[:, None], (vals - mean_v[None, :]) * inv_scale[None, :], 0.0)
        q = tl.minimum(tl.maximum(q, -7.5), 7.5).to(tl.float8e4nv)
        q_t = tl.trans(q)  # [128, 64]

        o_base = V_out + (off_bh * n_k_blk + blk_n) * (HEAD_DIM * 64)
        o_ptrs = o_base + offs_d[:, None] * 64 + j[None, :]
        tl.store(o_ptrs, q_t)


def smooth_quant_v_fp8_blk64_perm16(v_hnd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `V (B, H_kv, S, 128)` -> `[B, H_kv, n_k_blk, 128, 64]` `float8_e4m3fn` (16-col permuted, zero-padded)."""
    b, h_kv, kv_len, head_dim = v_hnd.shape
    assert head_dim == 128, f"SM89 SpargeSage requires head_dim==128, got {head_dim}"
    n_k_blk = (kv_len + 63) // 64
    # Single-pass parallel min/max/sum across 8 S-chunks per head: exact centered amax = max(max-mean, mean-min)!
    n_splits = 8 if kv_len >= 2048 else 1
    split_len = ((kv_len + n_splits - 1) // n_splits + 63) // 64 * 64
    part_sum = torch.empty((b * h_kv, n_splits, head_dim), dtype=torch.float32, device=v_hnd.device)
    part_min = torch.empty((b * h_kv, n_splits, head_dim), dtype=torch.float32, device=v_hnd.device)
    part_max = torch.empty((b * h_kv, n_splits, head_dim), dtype=torch.float32, device=v_hnd.device)
    _v_stats_partial_kernel[(n_splits, b * h_kv)](
        v_hnd,
        part_sum,
        part_min,
        part_max,
        v_hnd.stride(0),
        v_hnd.stride(1),
        v_hnd.stride(2),
        v_hnd.stride(3),
        kv_len,
        h_kv,
        n_splits,
        split_len,
        HEAD_DIM=head_dim,
        BLOCK_N=128,
        num_warps=4,
    )
    v_mean = (part_sum.sum(dim=1) / float(kv_len)).view(b, h_kv, head_dim).contiguous()
    v_min = part_min.amin(dim=1).view(b, h_kv, head_dim)
    v_max = part_max.amax(dim=1).view(b, h_kv, head_dim)
    amax_centered = torch.maximum(v_max - v_mean, v_mean - v_min)
    v_scale = (amax_centered / 7.5).clamp(min=1e-6).contiguous()
    del part_sum, part_min, part_max, v_min, v_max, amax_centered

    v_fp8 = torch.empty((b, h_kv, n_k_blk, head_dim, 64), dtype=torch.float8_e4m3fn, device=v_hnd.device)
    _v_quant_fp8_blk64_perm16_kernel[(n_k_blk, b * h_kv)](
        v_hnd,
        v_mean,
        v_scale,
        v_fp8,
        v_hnd.stride(0),
        v_hnd.stride(1),
        v_hnd.stride(2),
        v_hnd.stride(3),
        kv_len,
        n_k_blk,
        h_kv,
        HEAD_DIM=head_dim,
        num_warps=4,
    )
    return v_fp8, v_mean, v_scale


def launch_sparge_sage_sm89_fwd(
    q_int8_pad: torch.Tensor,
    k_int8_pad: torch.Tensor,
    v_fp8_blk: torch.Tensor,
    v_mean: torch.Tensor,
    v_scale: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_counts: torch.Tensor | None,
    out: torch.Tensor,
    *,
    qo_len: int,
    kv_len: int,
) -> None:
    """Launch native SM89 `QK-INT8 + PV-FP8-E4M3-FP16acc` kernel on PyTorch's current CUDA stream."""
    b, h_qo, q_pad, head_dim = q_int8_pad.shape
    _, h_kv, k_pad, _ = k_int8_pad.shape
    assert head_dim == 128
    assert q_pad % 128 == 0 and k_pad % 64 == 0
    assert out.dtype in (torch.bfloat16, torch.float16), f"Unsupported out dtype: {out.dtype}"
    assert out.stride(3) == 1

    n_q_blk = q_pad // 128
    n_k_blk = k_pad // 64
    keep_k = int(kv_indices.shape[-1])
    num_kv_groups = h_qo // h_kv
    use_ragged = kv_counts is not None

    dev_idx = int(q_int8_pad.device.index or 0)
    funcs = _load_device_funcs(dev_idx)
    out_tag = "bf16" if out.dtype == torch.bfloat16 else "fp16"
    mode_tag = "ragged" if use_ragged else "fixed"
    fn = funcs[f"sparge_sage_sm89_fwd_{out_tag}_{mode_tag}"]

    cnt_ptr = kv_counts.data_ptr() if kv_counts is not None else kv_indices.data_ptr()
    cnt_sz = int(kv_counts.stride(0)) if kv_counts is not None else 0
    cnt_sh = int(kv_counts.stride(1)) if kv_counts is not None else 0

    args = [
        ctypes.c_void_p(q_int8_pad.data_ptr()),
        ctypes.c_void_p(k_int8_pad.data_ptr()),
        ctypes.c_void_p(v_fp8_blk.data_ptr()),
        ctypes.c_void_p(v_mean.data_ptr()),
        ctypes.c_void_p(v_scale.data_ptr()),
        ctypes.c_void_p(q_scale.data_ptr()),
        ctypes.c_void_p(k_scale.data_ptr()),
        ctypes.c_void_p(kv_indices.data_ptr()),
        ctypes.c_void_p(cnt_ptr),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_int64(int(out.stride(0))),
        ctypes.c_int64(int(out.stride(1))),
        ctypes.c_int64(int(out.stride(2))),
        ctypes.c_int64(int(kv_indices.stride(0))),
        ctypes.c_int64(int(kv_indices.stride(1))),
        ctypes.c_int64(int(kv_indices.stride(2))),
        ctypes.c_int64(cnt_sz),
        ctypes.c_int64(cnt_sh),
        ctypes.c_int32(int(qo_len)),
        ctypes.c_int32(int(kv_len)),
        ctypes.c_int32(int(n_q_blk)),
        ctypes.c_int32(int(n_k_blk)),
        ctypes.c_int32(int(keep_k)),
        ctypes.c_int32(int(h_qo)),
        ctypes.c_int32(int(num_kv_groups)),
    ]
    c_params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])

    stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(q_int8_pad.device).cuda_stream))
    lib = _get_cuda_driver()
    rc = lib.cuLaunchKernel(
        fn,
        n_q_blk,
        h_qo,
        b,
        256,
        1,
        1,
        0,
        stream_ptr,
        c_params,
        None,
    )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel(sparge_sage_sm89_fwd_{out_tag}_{mode_tag}) failed with error {rc}")
