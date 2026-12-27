"""PROP-77A/B/C (Fix 77-1 / Fix 77-2 / Fix 77-3): Native SM89 CUDA Single-Pass DiT Epilogue Driver.

Provides zero-spill, full-FP32-precision, register-resident `B4^{⊗4}` CUDA kernels for:
1. `sm89_dit_i32_lora_swiglu_b4_int8` (`K_mid = 14336`): L2-hot `sub_m=512` cuBLAS BF16 LoRA + single-pass SwiGLU+B4+INT8.
2. `sm89_dit_hnd_b4_int8` (`H = 56, D = 128, K = 7168`): coalesced HND->NHD (`x_nhd`) + B4 + INT8 for `to_out`.
3. `sm89_dit_rmsnorm_adaln_b4_int8` (`K = 5376`): single-pass RMSNorm + non-contiguous AdaLN + `x_2d` + B4 + INT8.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any

import torch

_CU_SRC = Path(__file__).resolve().parent.parent / "csrc" / "dit_epilogue_sm89.cu"
_CACHE_DIR = Path("/home/chikaitian/.cache/minimax_h3_foundry/sm89_cubin")

_CUDA_DRIVER: ctypes.CDLL | None = None
_LOADED_MODULES: dict[int, tuple[ctypes.c_void_p, dict[str, ctypes.c_void_p]]] = {}

_KERNEL_NAMES = (
    "dit_i32_lora_swiglu_b4_int8_sm89_t896_l0_b0",
    "dit_i32_lora_swiglu_b4_int8_sm89_t896_l0_b1",
    "dit_i32_lora_swiglu_b4_int8_sm89_t896_l1_b0",
    "dit_i32_lora_swiglu_b4_int8_sm89_t896_l1_b1",
    "dit_i32_lora_swiglu_b4_int8_sm89_t448_l0_b0",
    "dit_i32_lora_swiglu_b4_int8_sm89_t448_l0_b1",
    "dit_i32_lora_swiglu_b4_int8_sm89_t448_l1_b0",
    "dit_i32_lora_swiglu_b4_int8_sm89_t448_l1_b1",
    "dit_hnd_b4_int8_sm89_bf16",
    "dit_hnd_b4_int8_sm89_fp16",
    "dit_rmsnorm_adaln_b4_int8_sm89_bf16_nw0_tbf16",
    "dit_rmsnorm_adaln_b4_int8_sm89_bf16_nw0_tfp32",
    "dit_rmsnorm_adaln_b4_int8_sm89_bf16_nw1_tbf16",
    "dit_rmsnorm_adaln_b4_int8_sm89_bf16_nw1_tfp32",
    "dit_rmsnorm_adaln_b4_int8_sm89_fp16_nw0_tbf16",
    "dit_rmsnorm_adaln_b4_int8_sm89_fp16_nw0_tfp32",
    "dit_rmsnorm_adaln_b4_int8_sm89_fp16_nw1_tbf16",
    "dit_rmsnorm_adaln_b4_int8_sm89_fp16_nw1_tfp32",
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
    cubin_path = _CACHE_DIR / f"dit_epilogue_sm89_{h}.cubin"
    if cubin_path.exists() and cubin_path.stat().st_size > 1024:
        return cubin_path

    ptx_path = _CACHE_DIR / f"dit_epilogue_sm89_{h}.{os.getpid()}.ptx"
    tmp_cubin = _CACHE_DIR / f"dit_epilogue_sm89_{h}.{os.getpid()}.cubin"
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
        raise RuntimeError(f"cuModuleLoadData(dit_epilogue_sm89) failed with error {rc}")
    funcs: dict[str, ctypes.c_void_p] = {}
    for name in _KERNEL_NAMES:
        fn = ctypes.c_void_p()
        rc = lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"cuModuleGetFunction({name}) failed with error {rc}")
        funcs[name] = fn
    _LOADED_MODULES[device_idx] = (mod, funcs)
    return funcs


def is_dit_epilogue_sm89_available(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available() or not _CU_SRC.exists():
        return False
    if os.environ.get("MINIMAX_H3_DISABLE_DIT_EPILOGUE_SM89", "0") == "1":
        return False
    dev = device if device is not None else torch.device("cuda")
    if dev.type != "cuda":
        return False
    return torch.cuda.get_device_capability(dev) >= (8, 9)


def _launch(fn: ctypes.c_void_p, grid_x: int, block_x: int, args: list[Any], dev: torch.device) -> None:
    if grid_x <= 0:
        return
    c_params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
    rc = _get_cuda_driver().cuLaunchKernel(
        fn, int(grid_x), 1, 1, int(block_x), 1, 1, 0, stream_ptr, c_params, None
    )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel(dit_epilogue_sm89) failed with error {rc}")


def sm89_dit_i32_lora_swiglu_b4_int8(
    acc_i32: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    lora_mid: torch.Tensor | None = None,
    lora_b: torch.Tensor | None = None,
    lora_scale: float = 1.0,
    m_orig: int | None = None,
    lora_512_buf: torch.Tensor | None = None,
    sub_m: int = 512,
    block_threads: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PROP-77A (Fix 77-1): L2-hot `sub_m=512` cuBLAS BF16 LoRA + single-pass SM89 CUDA SwiGLU+B4+INT8.

    Works for `K_mid = 14336` (`acc_i32` shape `[M_pad, 28672]`). Returns `(q_mid [M_pad, 14336], s_mid [M_pad])`.
    """
    dev = acc_i32.device
    dev_idx = int(dev.index or 0)
    m_pad = int(acc_i32.shape[0])
    k_full = int(acc_i32.shape[1])
    k_mid = k_full // 2
    assert k_mid == 14336, f"Expected K_mid=14336, got {k_mid}"
    m_valid = m_pad if m_orig is None else int(m_orig)

    if block_threads is None:
        env_t = os.environ.get("MINIMAX_H3_DIT_FC1_THREADS", "448")
        block_threads = 896 if env_t == "896" else 448
    t_tag = "t448" if block_threads == 448 else "t896"

    ws_f = w_scale.contiguous()
    if ws_f.dtype != torch.float32:
        ws_f = ws_f.float()
    xs_f = x_scale.contiguous()
    if xs_f.dtype != torch.float32:
        xs_f = xs_f.float()

    has_bias = bias is not None
    b_f = bias.contiguous().float() if (bias is not None and bias.dtype != torch.float32) else (bias.contiguous() if bias is not None else None)
    has_lora = lora_mid is not None and lora_b is not None and lora_mid.numel() > 0 and lora_b.numel() > 0

    q_out = torch.empty((m_pad, k_mid), dtype=torch.int8, device=dev)
    s_out = torch.empty((m_pad,), dtype=torch.float32, device=dev)

    funcs = _load_device_funcs(dev_idx)
    kname = f"dit_i32_lora_swiglu_b4_int8_sm89_{t_tag}_l{1 if has_lora else 0}_b{1 if has_bias else 0}"
    fn = funcs[kname]

    stride_am = int(acc_i32.stride(0))
    stride_qm = int(q_out.stride(0))

    if not has_lora:
        args = [
            ctypes.c_uint64(acc_i32.data_ptr()),
            ctypes.c_uint64(xs_f.data_ptr()),
            ctypes.c_uint64(ws_f.data_ptr()),
            ctypes.c_uint64(b_f.data_ptr() if b_f is not None else 0),
            ctypes.c_uint64(0),
            ctypes.c_uint64(q_out.data_ptr()),
            ctypes.c_uint64(s_out.data_ptr()),
            ctypes.c_int64(stride_am),
            ctypes.c_int64(0),
            ctypes.c_int64(stride_qm),
            ctypes.c_int32(m_valid),
            ctypes.c_float(float(lora_scale)),
        ]
        _launch(fn, m_pad, block_threads, args, dev)
        return q_out, s_out

    assert lora_mid is not None and lora_b is not None
    lm_bf16 = lora_mid if lora_mid.dtype == torch.bfloat16 else lora_mid.to(torch.bfloat16)
    lb_bf16 = lora_b if lora_b.dtype == torch.bfloat16 else lora_b.to(torch.bfloat16)
    lb_t = lb_bf16.t()  # Native transposed view for cuBLAS (Fix 77-1: 0 transpose copy!)

    step = max(64, int(sub_m))
    if lora_512_buf is None or lora_512_buf.shape[0] < min(step, m_pad) or lora_512_buf.shape[1] != k_full or lora_512_buf.dtype != torch.bfloat16:
        lora_512_buf = torch.empty((min(step, m_pad), k_full), dtype=torch.bfloat16, device=dev)

    stride_lm = int(lora_512_buf.stride(0))
    fn_nolora = funcs[f"dit_i32_lora_swiglu_b4_int8_sm89_{t_tag}_l0_b{1 if has_bias else 0}"]

    for sub_s in range(0, m_pad, step):
        sub_e = min(sub_s + step, m_pad)
        m_sub_pad = sub_e - sub_s
        m_sub_val = max(0, min(m_valid - sub_s, m_sub_pad))
        if m_sub_val > 0:
            l_view = lora_512_buf[:m_sub_val]
            torch.mm(lm_bf16[sub_s : sub_s + m_sub_val], lb_t, out=l_view)
            use_fn = fn
            l_ptr = l_view.data_ptr()
        else:
            use_fn = fn_nolora
            l_ptr = 0
        args = [
            ctypes.c_uint64(acc_i32.data_ptr() + sub_s * stride_am * 4),
            ctypes.c_uint64(xs_f.data_ptr() + sub_s * 4),
            ctypes.c_uint64(ws_f.data_ptr()),
            ctypes.c_uint64(b_f.data_ptr() if b_f is not None else 0),
            ctypes.c_uint64(l_ptr),
            ctypes.c_uint64(q_out.data_ptr() + sub_s * stride_qm),
            ctypes.c_uint64(s_out.data_ptr() + sub_s * 4),
            ctypes.c_int64(stride_am),
            ctypes.c_int64(stride_lm),
            ctypes.c_int64(stride_qm),
            ctypes.c_int32(m_sub_val),
            ctypes.c_float(float(lora_scale)),
        ]
        _launch(use_fn, m_sub_pad, block_threads, args, dev)

    return q_out, s_out


def sm89_dit_hnd_b4_int8(
    out_hnd: torch.Tensor,
    s_start: int,
    s_end: int,
    *,
    x_nhd_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PROP-77B (Fix 77-2): Single-pass coalesced HND->NHD (`x_nhd`) + B4^{⊗4} + INT8 for `to_out`.

    `out_hnd`: `[1, 56, S_total, 128]` (`bf16`/`fp16`, `stride(-1) == 1`).
    Returns `(x_nhd [m_cur, 7168], qx [m_pad, 7168] int8, xs [m_pad] float32)`.
    """
    assert out_hnd.ndim == 4 and out_hnd.shape[0] == 1 and out_hnd.shape[1] == 56 and out_hnd.shape[3] == 128
    assert out_hnd.stride(-1) == 1
    assert out_hnd.dtype in (torch.bfloat16, torch.float16)

    dev = out_hnd.device
    dev_idx = int(dev.index or 0)
    m_cur = int(s_end - s_start)
    m_pad = max(24, ((m_cur + 7) // 8) * 8)

    if x_nhd_buf is not None and x_nhd_buf.device == dev and x_nhd_buf.dtype == out_hnd.dtype and x_nhd_buf.shape[0] >= m_cur and x_nhd_buf.shape[1] == 7168:
        x_nhd = x_nhd_buf[:m_cur]
    else:
        x_nhd = torch.empty((m_cur, 7168), dtype=out_hnd.dtype, device=dev)

    qx = torch.empty((m_pad, 7168), dtype=torch.int8, device=dev)
    xs = torch.empty((m_pad,), dtype=torch.float32, device=dev)

    funcs = _load_device_funcs(dev_idx)
    fn = funcs["dit_hnd_b4_int8_sm89_bf16" if out_hnd.dtype == torch.bfloat16 else "dit_hnd_b4_int8_sm89_fp16"]

    args = [
        ctypes.c_uint64(out_hnd.data_ptr()),
        ctypes.c_uint64(x_nhd.data_ptr()),
        ctypes.c_uint64(qx.data_ptr()),
        ctypes.c_uint64(xs.data_ptr()),
        ctypes.c_int64(int(out_hnd.stride(1))),
        ctypes.c_int64(int(out_hnd.stride(2))),
        ctypes.c_int64(int(s_start)),
        ctypes.c_int64(int(x_nhd.stride(0))),
        ctypes.c_int64(int(qx.stride(0))),
        ctypes.c_int32(m_cur),
    ]
    _launch(fn, m_pad, 448, args, dev)
    return x_nhd, qx, xs


def sm89_dit_rmsnorm_adaln_b4_int8(
    x_3d: torch.Tensor,
    norm_weight: torch.Tensor | None,
    scale_tbl: torch.Tensor,
    shift_tbl: torch.Tensor,
    adaln_indices: torch.Tensor,
    *,
    eps: float = 1e-6,
    x_2d_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PROP-77C (Fix 77-3): Single-pass FP32 RMSNorm + non-contiguous AdaLN + `x_2d` + B4^{⊗4} + INT8 (`K = 5376`).

    `x_3d`: `[1, m_cur, 5376]` (`bf16`/`fp16`, `stride(-1) == 1`).
    Returns `(x_2d [m_cur, 5376], qx [m_pad, 5376] int8, xs [m_pad] float32)`.
    """
    x_in = x_3d[0] if x_3d.ndim == 3 else x_3d
    assert x_in.ndim == 2 and x_in.shape[1] == 5376 and x_in.stride(-1) == 1
    assert x_in.dtype in (torch.bfloat16, torch.float16)

    dev = x_in.device
    dev_idx = int(dev.index or 0)
    m_cur = int(x_in.shape[0])
    m_pad = max(24, ((m_cur + 7) // 8) * 8)

    if x_2d_buf is not None and x_2d_buf.device == dev and x_2d_buf.dtype == x_in.dtype and x_2d_buf.shape[0] >= m_cur and x_2d_buf.shape[1] == 5376:
        x_out = x_2d_buf[:m_cur]
    else:
        x_out = torch.empty((m_cur, 5376), dtype=x_in.dtype, device=dev)

    qx = torch.empty((m_pad, 5376), dtype=torch.int8, device=dev)
    xs = torch.empty((m_pad,), dtype=torch.float32, device=dev)

    sc_t = scale_tbl
    sh_t = shift_tbl
    if sc_t.ndim == 3:
        sc_t = sc_t.reshape(-1, sc_t.shape[-1])
    if sh_t.ndim == 3:
        sh_t = sh_t.reshape(-1, sh_t.shape[-1])
    if sc_t.dtype != sh_t.dtype or sc_t.dtype not in (torch.bfloat16, torch.float32):
        sc_t = sc_t.float()
        sh_t = sh_t.float()
    if sc_t.stride(-1) != 1:
        sc_t = sc_t.contiguous()
    if sh_t.stride(-1) != 1:
        sh_t = sh_t.contiguous()

    idx_i64 = adaln_indices if (adaln_indices.dtype == torch.int64 and adaln_indices.is_contiguous()) else adaln_indices.to(torch.int64).contiguous()

    nw_f: torch.Tensor | None = None
    if norm_weight is not None:
        nw_f = norm_weight if (norm_weight.dtype == torch.float32 and norm_weight.is_contiguous()) else norm_weight.float().contiguous()

    dt_tag = "bf16" if x_in.dtype == torch.bfloat16 else "fp16"
    nw_tag = "nw1" if nw_f is not None else "nw0"
    tb_tag = "tbf16" if sc_t.dtype == torch.bfloat16 else "tfp32"

    funcs = _load_device_funcs(dev_idx)
    fn = funcs[f"dit_rmsnorm_adaln_b4_int8_sm89_{dt_tag}_{nw_tag}_{tb_tag}"]

    args = [
        ctypes.c_uint64(x_in.data_ptr()),
        ctypes.c_uint64(nw_f.data_ptr() if nw_f is not None else 0),
        ctypes.c_uint64(sc_t.data_ptr()),
        ctypes.c_uint64(sh_t.data_ptr()),
        ctypes.c_uint64(idx_i64.data_ptr()),
        ctypes.c_uint64(x_out.data_ptr()),
        ctypes.c_uint64(qx.data_ptr()),
        ctypes.c_uint64(xs.data_ptr()),
        ctypes.c_int64(int(x_in.stride(0))),
        ctypes.c_int64(int(sc_t.stride(0))),
        ctypes.c_int64(int(sh_t.stride(0))),
        ctypes.c_int64(int(x_out.stride(0))),
        ctypes.c_int64(int(qx.stride(0))),
        ctypes.c_int32(m_cur),
        ctypes.c_float(float(eps)),
    ]
    _launch(fn, m_pad, 672, args, dev)
    return x_out, qx, xs
