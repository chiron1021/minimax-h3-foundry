"""PROP-78A (Fix 78-1): Native SM89 CUDA ViT3D VAE QKV-RoPE-QInt8-KVStats + Fused KV-Reduce-Smooth-Quant Driver."""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any

import torch

_CU_SRC = Path(__file__).resolve().parent.parent / "csrc" / "vae_qkv_sm89.cu"
_CACHE_DIR = Path("/home/chikaitian/.cache/minimax_h3_foundry/sm89_cubin")

_CUDA_DRIVER: ctypes.CDLL | None = None
_LOADED_MODULES: dict[int, tuple[ctypes.c_void_p, dict[str, ctypes.c_void_p]]] = {}

_KERNEL_NAMES = (
    "vae_i32_qkv_rope_qint8_kvstats_sm89_b0",
    "vae_i32_qkv_rope_qint8_kvstats_sm89_b1",
    "vae_kv_reduce_smooth_quant_d64_sm89",
)


def _get_cuda_driver() -> ctypes.CDLL:
    global _CUDA_DRIVER
    if _CUDA_DRIVER is None:
        lib = ctypes.CDLL("libcuda.so.1")
        lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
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
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.cuLaunchKernel.restype = ctypes.c_int
        _CUDA_DRIVER = lib
    return _CUDA_DRIVER


def _find_nvcc() -> str:
    for cand in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-12.8/bin/nvcc", "nvcc"):
        if cand == "nvcc" or os.path.exists(cand):
            return cand
    return "nvcc"


def _find_ptxas() -> str:
    # Prefer Triton's bundled CUDA 12.8 ptxas for SM89 FP8 support
    try:
        import triton

        cand = Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "bin" / "ptxas"
        if cand.exists():
            return str(cand)
    except Exception:
        pass
    for cand in ("/usr/local/cuda/bin/ptxas", "/usr/local/cuda-12.8/bin/ptxas", "ptxas"):
        if cand == "ptxas" or os.path.exists(cand):
            return cand
    return "ptxas"


def _ensure_cubin() -> Path:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    src_bytes = _CU_SRC.read_bytes()
    h = hashlib.sha256(src_bytes).hexdigest()[:16]
    cubin_path = _CACHE_DIR / f"vae_qkv_sm89_{h}.cubin"
    if cubin_path.exists() and cubin_path.stat().st_size > 1024:
        return cubin_path

    ptx_path = _CACHE_DIR / f"vae_qkv_sm89_{h}.{os.getpid()}.ptx"
    tmp_cubin = _CACHE_DIR / f"vae_qkv_sm89_{h}.{os.getpid()}.cubin"
    nvcc = _find_nvcc()
    ptxas = _find_ptxas()
    try:
        subprocess.run(
            [nvcc, "-ptx", "-O3", "-arch=sm_89", "--use_fast_math", str(_CU_SRC), "-o", str(ptx_path)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        subprocess.run(
            [ptxas, "-O3", "-arch=sm_89", str(ptx_path), "-o", str(tmp_cubin)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        os.replace(tmp_cubin, cubin_path)
    finally:
        for p in (ptx_path, tmp_cubin):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass
    return cubin_path


def _load_device_funcs(device_idx: int) -> dict[str, ctypes.c_void_p]:
    cached = _LOADED_MODULES.get(device_idx)
    if cached is not None:
        return cached[1]
    torch.cuda.set_device(device_idx)
    _ = torch.empty(1, device=f"cuda:{device_idx}")
    cubin_bytes = _ensure_cubin().read_bytes()
    lib = _get_cuda_driver()
    mod = ctypes.c_void_p()
    rc = lib.cuModuleLoadData(ctypes.byref(mod), cubin_bytes)
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData(vae_qkv_sm89) failed with error {rc}")
    funcs: dict[str, ctypes.c_void_p] = {}
    for name in _KERNEL_NAMES:
        fn = ctypes.c_void_p()
        rc = lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"cuModuleGetFunction({name}) failed with error {rc}")
        funcs[name] = fn
    _LOADED_MODULES[device_idx] = (mod, funcs)
    return funcs


def is_vae_qkv_sm89_available(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available() or not _CU_SRC.exists():
        return False
    if os.environ.get("MINIMAX_H3_DISABLE_VAE_QKV_SM89", "0") == "1":
        return False
    dev = device if device is not None else torch.device("cuda")
    if dev.type != "cuda":
        return False
    return torch.cuda.get_device_capability(dev) >= (8, 9)


def _launch_3d(
    fn: ctypes.c_void_p,
    grid: tuple[int, int, int],
    block_x: int,
    args: list[Any],
    dev: torch.device,
) -> None:
    gx, gy, gz = grid
    if gx <= 0 or gy <= 0 or gz <= 0:
        return
    c_params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
    rc = _get_cuda_driver().cuLaunchKernel(
        fn, int(gx), int(gy), int(gz), int(block_x), 1, 1, 0, stream_ptr, c_params, None
    )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel(vae_qkv_sm89) failed with error {rc}")


def launch_vae_qkv_rope_qint8_kvstats_sm89(
    acc_i32: torch.Tensor,
    xs: torch.Tensor,
    ws: torch.Tensor,
    bias: torch.Tensor | None,
    cos_f: torch.Tensor,
    sin_f: torch.Tensor,
    q_i8: torch.Tensor,
    q_sc: torch.Tensor,
    k_fp16: torch.Tensor,
    v_fp16: torch.Tensor,
    k_sum: torch.Tensor,
    v_sum: torch.Tensor,
    v_min: torch.Tensor,
    v_max: torch.Tensor,
    *,
    bc: int,
    h_heads: int,
    seq_len: int,
    n_q_blk: int,
    eps: float,
    sm_scale_log2: float,
) -> None:
    dev = acc_i32.device
    funcs = _load_device_funcs(int(dev.index or 0))
    has_bias = bias is not None and bias.numel() > 0
    fn = funcs["vae_i32_qkv_rope_qint8_kvstats_sm89_b1" if has_bias else "vae_i32_qkv_rope_qint8_kvstats_sm89_b0"]

    args = [
        ctypes.c_uint64(acc_i32.data_ptr()),
        ctypes.c_uint64(xs.data_ptr()),
        ctypes.c_uint64(ws.data_ptr()),
        ctypes.c_uint64(bias.data_ptr() if has_bias else 0),
        ctypes.c_uint64(cos_f.data_ptr()),
        ctypes.c_uint64(sin_f.data_ptr()),
        ctypes.c_uint64(q_i8.data_ptr()),
        ctypes.c_uint64(q_sc.data_ptr()),
        ctypes.c_uint64(k_fp16.data_ptr()),
        ctypes.c_uint64(v_fp16.data_ptr()),
        ctypes.c_uint64(k_sum.data_ptr()),
        ctypes.c_uint64(v_sum.data_ptr()),
        ctypes.c_uint64(v_min.data_ptr()),
        ctypes.c_uint64(v_max.data_ptr()),
        ctypes.c_int64(int(acc_i32.stride(0))),
        ctypes.c_int64(int(cos_f.stride(0))),
        ctypes.c_int64(int(sin_f.stride(0))),
        ctypes.c_int32(int(seq_len)),
        ctypes.c_int32(int(n_q_blk)),
        ctypes.c_int32(int(h_heads)),
        ctypes.c_float(float(eps)),
        ctypes.c_float(float(sm_scale_log2)),
    ]
    _launch_3d(fn, (n_q_blk, h_heads, bc), 256, args, dev)


def launch_vae_kv_reduce_smooth_quant_d64_sm89(
    k_fp16: torch.Tensor,
    v_fp16: torch.Tensor,
    k_sum: torch.Tensor,
    v_sum: torch.Tensor,
    v_min: torch.Tensor,
    v_max: torch.Tensor,
    v_mean_out: torch.Tensor,
    v_scale_out: torch.Tensor,
    k_i8: torch.Tensor,
    k_sc: torch.Tensor,
    v_fp8: torch.Tensor,
    *,
    bc: int,
    h_heads: int,
    seq_len: int,
    n_q_blk: int,
    n_k_blk: int,
) -> None:
    dev = k_fp16.device
    funcs = _load_device_funcs(int(dev.index or 0))
    fn = funcs["vae_kv_reduce_smooth_quant_d64_sm89"]

    args = [
        ctypes.c_uint64(k_fp16.data_ptr()),
        ctypes.c_uint64(v_fp16.data_ptr()),
        ctypes.c_uint64(k_sum.data_ptr()),
        ctypes.c_uint64(v_sum.data_ptr()),
        ctypes.c_uint64(v_min.data_ptr()),
        ctypes.c_uint64(v_max.data_ptr()),
        ctypes.c_uint64(v_mean_out.data_ptr()),
        ctypes.c_uint64(v_scale_out.data_ptr()),
        ctypes.c_uint64(k_i8.data_ptr()),
        ctypes.c_uint64(k_sc.data_ptr()),
        ctypes.c_uint64(v_fp8.data_ptr()),
        ctypes.c_int32(int(seq_len)),
        ctypes.c_int32(int(n_q_blk)),
        ctypes.c_int32(int(n_k_blk)),
    ]
    _launch_3d(fn, (n_k_blk, bc * h_heads, 1), 128, args, dev)
