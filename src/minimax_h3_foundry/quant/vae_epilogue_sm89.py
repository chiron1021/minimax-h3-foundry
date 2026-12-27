"""PROP-73A & PROP-73B (Fix 73-1 / Fix 73-2): Native SM89 CUDA Single-Pass ViT3D VAE Epilogue Driver.

Provides zero-`rot_buf`, register-resident `B4^{⊗4}` CUDA kernels for:
1. `vae_i32_swiglu_b4_int8_sm89` (`K_mid = 8192`): replaces 2-kernel Triton `SwiGLU+B4+INT8` + `16.8 MiB` `rot_buf`.
2. `vae_res_scale1_norm2_b4_int8_sm89` (`K = 2048`): fuses `res = res + to_out * scale1` + `norm2 + B4 + INT8`.
3. `vae_i32_scale2_res_next_norm1_b4_int8_sm89` (`K = 2048`): fuses `res = res + (acc2*s2*w2_s + b2) * scale2`
   and optionally emits pre-quantized `(qx_qkv_next, xs_qkv_next)` for block `i + 1`.
4. `vae_rmsnorm_b4_int8_sm89` (`K = 2048`): single-pass FP32 `RMSNorm + B4 + INT8` for block `0`.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any

import torch

_CU_SRC = Path(__file__).resolve().parent.parent / "csrc" / "vae_epilogue_sm89.cu"
_CACHE_DIR = Path("/home/chikaitian/.cache/minimax_h3_foundry/sm89_cubin")

_CUDA_DRIVER: ctypes.CDLL | None = None
_LOADED_MODULES: dict[int, tuple[ctypes.c_void_p, dict[str, ctypes.c_void_p]]] = {}

_KERNEL_NAMES = (
    "vae_i32_swiglu_b4_int8_sm89_nb",
    "vae_i32_swiglu_b4_int8_sm89_b",
    "vae_res_scale1_norm2_b4_int8_sm89_fp16_nw0",
    "vae_res_scale1_norm2_b4_int8_sm89_fp16_nw1",
    "vae_res_scale1_norm2_b4_int8_sm89_bf16_nw0",
    "vae_res_scale1_norm2_b4_int8_sm89_bf16_nw1",
    "vae_i32_scale2_res_sm89_b0_nxt0_nw0",
    "vae_i32_scale2_res_sm89_b1_nxt0_nw0",
    "vae_i32_scale2_res_sm89_b0_nxt1_nw0",
    "vae_i32_scale2_res_sm89_b0_nxt1_nw1",
    "vae_i32_scale2_res_sm89_b1_nxt1_nw0",
    "vae_i32_scale2_res_sm89_b1_nxt1_nw1",
    "vae_rmsnorm_b4_int8_sm89_nw0",
    "vae_rmsnorm_b4_int8_sm89_nw1",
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


def _find_cuda_bin(name: str) -> str:
    for cand in (f"/usr/local/cuda/bin/{name}", f"/usr/local/cuda-12.8/bin/{name}", name):
        if cand == name or os.path.exists(cand):
            return cand
    return name


def _ensure_cubin() -> Path:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    src_bytes = _CU_SRC.read_bytes()
    h = hashlib.sha256(src_bytes).hexdigest()[:16]
    cubin_path = _CACHE_DIR / f"vae_epilogue_sm89_{h}.cubin"
    if cubin_path.exists() and cubin_path.stat().st_size > 1024:
        return cubin_path

    ptx_path = _CACHE_DIR / f"vae_epilogue_sm89_{h}.{os.getpid()}.ptx"
    tmp_cubin = _CACHE_DIR / f"vae_epilogue_sm89_{h}.{os.getpid()}.cubin"
    nvcc = _find_cuda_bin("nvcc")
    ptxas = _find_cuda_bin("ptxas")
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
        raise RuntimeError(f"cuModuleLoadData(vae_epilogue_sm89) failed with error {rc}")
    funcs: dict[str, ctypes.c_void_p] = {}
    for name in _KERNEL_NAMES:
        fn = ctypes.c_void_p()
        rc = lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"cuModuleGetFunction({name}) failed with error {rc}")
        funcs[name] = fn
    _LOADED_MODULES[device_idx] = (mod, funcs)
    return funcs


def is_vae_epilogue_sm89_available(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available() or not _CU_SRC.exists():
        return False
    if os.environ.get("MINIMAX_H3_DISABLE_VAE_EPILOGUE_SM89", "0") == "1":
        return False
    dev = device if device is not None else torch.device("cuda")
    if dev.type != "cuda":
        return False
    cap = torch.cuda.get_device_capability(dev)
    return cap >= (8, 9)


def _launch(fn: ctypes.c_void_p, grid_x: int, args: list[Any], dev: torch.device) -> None:
    if grid_x <= 0:
        return
    c_params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
    rc = _get_cuda_driver().cuLaunchKernel(fn, int(grid_x), 1, 1, 256, 1, 1, 0, stream_ptr, c_params, None)
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel(vae_epilogue_sm89) failed with error {rc}")


def sm89_vae_i32_swiglu_b4_int8(
    acc_i32: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    m_orig: int | None = None,
    q_out_buf: torch.Tensor | None = None,
    s_out_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PROP-73A (Fix 73-1): Single-pass register-resident `Int32 -> SwiGLU -> B4^{⊗4} -> INT8` (`K_mid = 8192`)."""
    m_pad, n_full = int(acc_i32.shape[0]), int(acc_i32.shape[1])
    k_mid = n_full // 2
    if k_mid != 8192 or not is_vae_epilogue_sm89_available(acc_i32.device):
        from minimax_h3_foundry.quant.triton_int8_epilogue import triton_int32_swiglu_b4_quant_int8

        return triton_int32_swiglu_b4_quant_int8(acc_i32, x_scale, w_scale, bias, m_orig=m_orig)

    m_valid = m_pad if m_orig is None else int(m_orig)
    dev = acc_i32.device
    dev_idx = int(dev.index or 0)
    xs = x_scale.reshape(-1).contiguous()
    ws = w_scale.reshape(-1).contiguous()
    has_bias = bias is not None
    b_ptr = bias.reshape(-1).contiguous() if has_bias else ws

    if q_out_buf is not None and q_out_buf.device == dev and q_out_buf.dtype == torch.int8 and q_out_buf.shape[0] >= m_pad and q_out_buf.shape[1] == k_mid:
        q_out = q_out_buf[:m_pad]
    else:
        q_out = torch.empty((m_pad, k_mid), dtype=torch.int8, device=dev)
    if s_out_buf is not None and s_out_buf.device == dev and s_out_buf.dtype == torch.float32 and s_out_buf.shape[0] >= m_pad:
        s_out = s_out_buf[:m_pad]
    else:
        s_out = torch.empty((m_pad,), dtype=torch.float32, device=dev)

    funcs = _load_device_funcs(dev_idx)
    fn = funcs["vae_i32_swiglu_b4_int8_sm89_b" if has_bias else "vae_i32_swiglu_b4_int8_sm89_nb"]
    args = [
        ctypes.c_void_p(acc_i32.data_ptr()),
        ctypes.c_void_p(xs.data_ptr()),
        ctypes.c_void_p(ws.data_ptr()),
        ctypes.c_void_p(b_ptr.data_ptr()),
        ctypes.c_void_p(q_out.data_ptr()),
        ctypes.c_void_p(s_out.data_ptr()),
        ctypes.c_int64(int(acc_i32.stride(0))),
        ctypes.c_int64(int(q_out.stride(0))),
        ctypes.c_int32(m_valid),
    ]
    _launch(fn, m_pad, args, dev)
    return q_out, s_out


def sm89_vae_res_scale1_norm2_b4_int8(
    res_in_2d: torch.Tensor,
    to_out_2d: torch.Tensor,
    scale1: torch.Tensor,
    norm2_w: torch.Tensor | None,
    res_out_2d: torch.Tensor,
    *,
    eps: float = 1e-5,
    q_out_buf: torch.Tensor | None = None,
    s_out_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PROP-73B: Single-pass `res_out = res_in + to_out * scale1` + `RMSNorm2 + B4^{⊗4} + INT8` (`K = 2048`)."""
    m_orig, k_in = int(res_in_2d.shape[0]), int(res_in_2d.shape[1])
    assert k_in == 2048 and res_in_2d.dtype == torch.float32 and res_out_2d.dtype == torch.float32
    assert to_out_2d.dtype in (torch.float16, torch.bfloat16)
    dev = res_in_2d.device
    dev_idx = int(dev.index or 0)

    m_pad = m_orig + ((-m_orig) % 8)
    if m_pad <= 16:
        m_pad = 24
    if q_out_buf is not None and q_out_buf.device == dev and q_out_buf.dtype == torch.int8 and q_out_buf.shape[0] >= m_pad and q_out_buf.shape[1] == k_in:
        q_out = q_out_buf[:m_pad]
    else:
        q_out = torch.empty((m_pad, k_in), dtype=torch.int8, device=dev)
    if s_out_buf is not None and s_out_buf.device == dev and s_out_buf.dtype == torch.float32 and s_out_buf.shape[0] >= m_pad:
        s_out = s_out_buf[:m_pad]
    else:
        s_out = torch.empty((m_pad,), dtype=torch.float32, device=dev)

    sc1 = scale1.reshape(-1).to(torch.float32).contiguous()
    has_nw = norm2_w is not None
    nw_t = norm2_w.reshape(-1).to(torch.float32).contiguous() if has_nw else sc1

    funcs = _load_device_funcs(dev_idx)
    dt_tag = "bf16" if to_out_2d.dtype == torch.bfloat16 else "fp16"
    nw_tag = "nw1" if has_nw else "nw0"
    fn = funcs[f"vae_res_scale1_norm2_b4_int8_sm89_{dt_tag}_{nw_tag}"]
    args = [
        ctypes.c_void_p(res_in_2d.data_ptr()),
        ctypes.c_void_p(to_out_2d.data_ptr()),
        ctypes.c_void_p(sc1.data_ptr()),
        ctypes.c_void_p(nw_t.data_ptr()),
        ctypes.c_void_p(res_out_2d.data_ptr()),
        ctypes.c_void_p(q_out.data_ptr()),
        ctypes.c_void_p(s_out.data_ptr()),
        ctypes.c_int64(int(res_in_2d.stride(0))),
        ctypes.c_int64(int(to_out_2d.stride(0))),
        ctypes.c_int64(int(res_out_2d.stride(0))),
        ctypes.c_int64(int(q_out.stride(0))),
        ctypes.c_int32(m_orig),
        ctypes.c_float(float(eps)),
    ]
    _launch(fn, m_pad, args, dev)
    return q_out, s_out


def sm89_vae_i32_scale2_res_next_norm1_b4_int8(
    res_in_2d: torch.Tensor,
    acc2_i32: torch.Tensor,
    x_scale2: torch.Tensor,
    w_scale2: torch.Tensor,
    bias2: torch.Tensor | None,
    scale2: torch.Tensor,
    res_out_2d: torch.Tensor,
    *,
    m_valid: int,
    next_norm1_w: torch.Tensor | None = None,
    q_next_out: torch.Tensor | None = None,
    s_next_out: torch.Tensor | None = None,
    next_eps: float = 1e-5,
) -> None:
    """PROP-73B: Single-pass `res_out = res_in + (acc2*s2*w2_s + b2) * scale2` + optional block `i+1` `norm1+B4+INT8`."""
    dev = res_in_2d.device
    dev_idx = int(dev.index or 0)
    xs2 = x_scale2.reshape(-1).contiguous()
    ws2 = w_scale2.reshape(-1).contiguous()
    has_bias = bias2 is not None
    b2 = bias2.reshape(-1).contiguous() if has_bias else ws2
    sc2 = scale2.reshape(-1).to(torch.float32).contiguous()

    has_next = (q_next_out is not None) and (s_next_out is not None)
    has_nw = has_next and (next_norm1_w is not None)
    nw_t = next_norm1_w.reshape(-1).to(torch.float32).contiguous() if (has_nw and next_norm1_w is not None) else sc2
    q_ptr = q_next_out.data_ptr() if (has_next and q_next_out is not None) else 0
    s_ptr = s_next_out.data_ptr() if (has_next and s_next_out is not None) else 0
    stride_qm = int(q_next_out.stride(0)) if (has_next and q_next_out is not None) else 2048
    grid_m = int(q_next_out.shape[0]) if (has_next and q_next_out is not None) else int(m_valid)

    b_tag = "b1" if has_bias else "b0"
    nxt_tag = "nxt1" if has_next else "nxt0"
    nw_tag = "nw1" if has_nw else "nw0"
    funcs = _load_device_funcs(dev_idx)
    fn = funcs[f"vae_i32_scale2_res_sm89_{b_tag}_{nxt_tag}_{nw_tag}"]
    args = [
        ctypes.c_void_p(res_in_2d.data_ptr()),
        ctypes.c_void_p(acc2_i32.data_ptr()),
        ctypes.c_void_p(xs2.data_ptr()),
        ctypes.c_void_p(ws2.data_ptr()),
        ctypes.c_void_p(b2.data_ptr()),
        ctypes.c_void_p(sc2.data_ptr()),
        ctypes.c_void_p(nw_t.data_ptr()),
        ctypes.c_void_p(res_out_2d.data_ptr()),
        ctypes.c_void_p(q_ptr),
        ctypes.c_void_p(s_ptr),
        ctypes.c_int64(int(res_in_2d.stride(0))),
        ctypes.c_int64(int(acc2_i32.stride(0))),
        ctypes.c_int64(int(res_out_2d.stride(0))),
        ctypes.c_int64(stride_qm),
        ctypes.c_int32(int(m_valid)),
        ctypes.c_float(float(next_eps)),
    ]
    _launch(fn, grid_m, args, dev)


def sm89_vae_rmsnorm_b4_int8(
    x_2d: torch.Tensor,
    norm_w: torch.Tensor | None,
    *,
    eps: float = 1e-5,
    extra_pad_rows: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PROP-73B: Single-pass FP32 `RMSNorm + B4^{⊗4} + INT8` (`K = 2048`, zero `rot_buf`)."""
    x_c = x_2d.contiguous()
    m_orig, k_in = int(x_c.shape[0]), int(x_c.shape[1])
    if k_in != 2048 or x_c.dtype != torch.float32 or not is_vae_epilogue_sm89_available(x_c.device):
        from minimax_h3_foundry.quant.triton_int8_epilogue import triton_fused_rmsnorm_b4_quant_int8

        return triton_fused_rmsnorm_b4_quant_int8(x_c, norm_w, eps)

    dev = x_c.device
    dev_idx = int(dev.index or 0)
    m_pad = max(m_orig + int(extra_pad_rows), m_orig + ((-m_orig) % 8))
    if m_pad <= 16:
        m_pad = 24
    q_out = torch.empty((m_pad, k_in), dtype=torch.int8, device=dev)
    s_out = torch.empty((m_pad,), dtype=torch.float32, device=dev)

    has_nw = norm_w is not None
    nw_t = norm_w.reshape(-1).to(torch.float32).contiguous() if has_nw else x_c
    funcs = _load_device_funcs(dev_idx)
    fn = funcs["vae_rmsnorm_b4_int8_sm89_nw1" if has_nw else "vae_rmsnorm_b4_int8_sm89_nw0"]
    args = [
        ctypes.c_void_p(x_c.data_ptr()),
        ctypes.c_void_p(nw_t.data_ptr()),
        ctypes.c_void_p(q_out.data_ptr()),
        ctypes.c_void_p(s_out.data_ptr()),
        ctypes.c_int64(int(x_c.stride(0))),
        ctypes.c_int64(int(q_out.stride(0))),
        ctypes.c_int32(m_orig),
        ctypes.c_float(float(eps)),
    ]
    _launch(fn, m_pad, args, dev)
    return q_out, s_out
