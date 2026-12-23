"""Tier-1 & gated Tier-2 Audio & AV-Sync evaluation metrics for MiniMax-H3 Foundry.

Tier-1 (always enabled, self-contained):
  - audio_snr_db
  - audio_clip_ratio
  - audio_rms_db & silence-collapse guard (> -45 dBFS, clip_ratio < 0.01)
  - fad (Frechet Audio Distance over log-mel embeddings)
  - clap_score (mirror-cached CLAP text-audio alignment if present)
  - av_sync_offset_ms (audio onset-envelope vs video motion-energy cross-correlation)

Tier-2 (mirror-gated, never crashes Tier-1 when overseas weights are absent):
  - synchformer_offset_ms
  - lip_sync_conf (SyncNet)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from minimax_h3_foundry.utils.env_guard import enforce_home_env

SILENCE_COLLAPSE_RMS_DB_MIN = -45.0
CLIP_COLLAPSE_RATIO_MAX = 0.01
SYNCHFORMER_WEIGHT_DIR = Path("/home/chikaitian/.cache/synchformer")
SYNCNET_WEIGHT_DIR = Path("/home/chikaitian/.cache/syncnet")
CLAP_LOCAL_DIRS: tuple[Path, ...] = (
    Path("/home/chikaitian/.cache/modelscope/models/laion--clap-htsat-unfused/snapshots/master"),
    Path("/home/chikaitian/.cache/modelscope/hub/models/laion/clap-htsat-unfused"),
)
CLAP_LOCAL_DIR = CLAP_LOCAL_DIRS[0]


def _resample_if_needed(arr: np.ndarray, sr: int, target_sr: int) -> tuple[np.ndarray, int]:
    if sr != target_sr and len(arr) > 0:
        import math
        from scipy.signal import resample_poly

        g = math.gcd(int(sr), int(target_sr))
        arr = resample_poly(arr, int(target_sr) // g, int(sr) // g, axis=0).astype(np.float32)
        sr = int(target_sr)
    return arr.astype(np.float32, copy=False), int(sr)


def read_audio_wav(audio_path: Path | str, target_sr: int = 32000) -> tuple[np.ndarray, int]:
    """Load audio file as float32 array shape (N, C) normalized to [-1, 1].

    Uses Python stdlib `wave.open` first to avoid `libsndfile` (`soundfile`) kernel
    D-state hangs on ZFS hosts, falling back to `av` (PyAV) then `soundfile` only
    for non-PCM / compressed formats.
    """
    p = str(audio_path)
    # 1. Primary path: Python stdlib wave.open (zero libsndfile/C-lock risk)
    try:
        import wave

        with wave.open(p, "rb") as wf:
            sr = wf.getframerate()
            n_ch = max(1, wf.getnchannels())
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        elif sw == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            padded = np.zeros((b.shape[0], 4), dtype=np.uint8)
            padded[:, 1:] = b
            arr = (padded.view("<i4").reshape(-1).astype(np.float32)) / 2147483648.0
        elif sw == 1:
            arr = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
        else:
            raise ValueError(f"Unsupported PCM sample width {sw} bytes in {p}")
        arr = arr.reshape(-1, n_ch)
        return _resample_if_needed(arr, sr, target_sr)
    except Exception:
        pass

    # 2. Secondary fallback: PyAV (`av`) for compressed / float32-WAV / container streams
    try:
        import av  # type: ignore[import-not-found]

        chunks: list[np.ndarray] = []
        sr_out = target_sr
        with av.open(p) as container:
            stream = next((s for s in container.streams if s.type == "audio"), None)
            if stream is None:
                raise RuntimeError(f"No audio stream found in {p}")
            sr_out = int(stream.rate or target_sr)
            for frame in container.decode(stream):
                nd = frame.to_ndarray()
                # PyAV returns (C, N) for planar or (1, N*C) for packed
                if nd.ndim == 2 and nd.shape[0] <= 8 and nd.shape[1] > nd.shape[0]:
                    nd = nd.T
                elif nd.ndim == 2 and nd.shape[0] == 1 and stream.channels > 1:
                    nd = nd.reshape(-1, stream.channels)
                elif nd.ndim == 1:
                    nd = nd[:, None]
                if np.issubdtype(nd.dtype, np.integer):
                    info = np.iinfo(nd.dtype)
                    nd = nd.astype(np.float32) / float(max(abs(info.min), info.max))
                else:
                    nd = nd.astype(np.float32)
                chunks.append(nd)
        arr = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 1), dtype=np.float32)
        return _resample_if_needed(arr, sr_out, target_sr)
    except Exception:
        pass

    # 3. Last-resort fallback: soundfile
    import soundfile as sf

    data, sr = sf.read(p, dtype="float32", always_2d=True)
    return _resample_if_needed(data, int(sr), target_sr)


def _to_mono(waveform: np.ndarray) -> np.ndarray:
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        # Handle either (N, C) or (C, N) where C <= 8
        if arr.shape[1] <= 8 and arr.shape[0] > arr.shape[1]:
            return arr.mean(axis=1)
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            return arr.mean(axis=0)
        return arr.mean(axis=-1)
    return arr.reshape(-1)


def compute_audio_rms_db(waveform: np.ndarray, eps: float = 1e-12) -> float:
    """Compute RMS level in dBFS (0 dBFS = full-scale sine/square peak 1.0)."""
    mono = _to_mono(waveform)
    if mono.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(mono), dtype=np.float64)))
    return float(20.0 * np.log10(max(rms, eps)))


def compute_audio_clip_ratio(waveform: np.ndarray, threshold: float = 0.999) -> float:
    """Fraction of samples clipping at or beyond +/- threshold."""
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    return float(np.mean(np.abs(arr) >= threshold))


def compute_audio_snr_db(
    waveform: np.ndarray,
    reference_waveform: np.ndarray | None = None,
    eps: float = 1e-12,
) -> float:
    """Compute paired SNR (if reference provided) or frame-energy signal-to-floor SNR in dB."""
    sig = _to_mono(waveform).astype(np.float64)
    if sig.size == 0:
        return 0.0

    if reference_waveform is not None:
        ref = _to_mono(reference_waveform).astype(np.float64)
        n = min(len(sig), len(ref))
        if n == 0:
            return 0.0
        sig_n = sig[:n]
        ref_n = ref[:n]
        signal_pow = float(np.mean(ref_n ** 2))
        noise_pow = float(np.mean((sig_n - ref_n) ** 2))
        return float(10.0 * np.log10(max(signal_pow, eps) / max(noise_pow, eps)))

    # Reference-free frame-energy SNR: 90th-percentile active frame power vs 10th-percentile floor
    win = max(64, min(1024, len(sig) // 8))
    n_frames = max(1, len(sig) // win)
    trimmed = sig[: n_frames * win].reshape(n_frames, win)
    frame_pow = np.mean(trimmed ** 2, axis=1)
    if len(frame_pow) < 2:
        return 0.0
    sig_pow = float(np.percentile(frame_pow, 90))
    noise_pow = float(np.percentile(frame_pow, 10))
    return float(10.0 * np.log10(max(sig_pow, eps) / max(noise_pow, eps)))


def check_audio_collapse(
    waveform: np.ndarray,
    *,
    min_rms_db: float = SILENCE_COLLAPSE_RMS_DB_MIN,
    max_clip_ratio: float = CLIP_COLLAPSE_RATIO_MAX,
) -> dict[str, Any]:
    """Enforce SPEC §6.2 audio collapse guards (silence-collapse & clipping)."""
    rms_db = compute_audio_rms_db(waveform)
    clip_ratio = compute_audio_clip_ratio(waveform)
    silence_collapsed = rms_db <= min_rms_db
    clip_collapsed = clip_ratio >= max_clip_ratio
    return {
        "audio_rms_db": round(rms_db, 3),
        "audio_clip_ratio": round(clip_ratio, 6),
        "silence_collapsed": bool(silence_collapsed),
        "clip_collapsed": bool(clip_collapsed),
        "passed": bool((not silence_collapsed) and (not clip_collapsed)),
    }


def extract_log_mel_embedding(
    waveform: np.ndarray,
    sample_rate: int = 32000,
    n_mels: int = 64,
    n_fft: int = 1024,
    hop_length: int = 320,
) -> np.ndarray:
    """Self-contained NumPy/SciPy log-mel summary embedding (64-d mean + std = 128-d) for FAD."""
    mono = _to_mono(waveform)
    if len(mono) < n_fft:
        mono = np.pad(mono, (0, n_fft - len(mono)))
    from scipy.signal import stft

    _, _, Zxx = stft(mono, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop_length, boundary=None)
    power = np.abs(Zxx) ** 2  # (F, T)
    n_freqs = power.shape[0]
    # Triangular mel filterbank approximation over linear bins
    f_min, f_max = 50.0, float(sample_rate) / 2.0
    mel_min = 2595.0 * np.log10(1.0 + f_min / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + f_max / 700.0)
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz_pts / sample_rate).astype(int)
    bins = np.clip(bins, 0, n_freqs - 1)
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = np.linspace(0.0, 1.0, center - left, endpoint=False)
        if right > center:
            fb[m - 1, center:right] = np.linspace(1.0, 0.0, right - center, endpoint=False)
        fb[m - 1, center] = max(fb[m - 1, center], 1.0)
    mel_spec = np.log10(np.maximum(fb @ power, 1e-8))
    return np.concatenate([mel_spec.mean(axis=1), mel_spec.std(axis=1)], axis=0).astype(np.float64)


def compute_fad(
    embeddings_candidate: np.ndarray,
    embeddings_reference: np.ndarray,
) -> float:
    """Compute Frechet Audio Distance (FAD) between two (N, D) audio embedding sets."""
    x = np.asarray(embeddings_reference, dtype=np.float64)
    y = np.asarray(embeddings_candidate, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError(f"FAD embedding shape mismatch: ref={x.shape}, cand={y.shape}")
    if x.shape[0] < 2 or y.shape[0] < 2:
        # Fallback to L2 mean distance when N==1 (e.g. single-sample smoke)
        return float(np.linalg.norm(x.mean(axis=0) - y.mean(axis=0)))

    mu1, s1 = np.mean(x, axis=0), np.cov(x, rowvar=False)
    mu2, s2 = np.mean(y, axis=0), np.cov(y, rowvar=False)
    s1 = 0.5 * (s1 + s1.T)
    s2 = 0.5 * (s2 + s2.T)
    ev1, q1 = np.linalg.eigh(s1)
    s1_half = (q1 * np.sqrt(np.clip(ev1, 0.0, None))[None, :]) @ q1.T
    prod = 0.5 * ((s1_half @ s2 @ s1_half) + (s1_half @ s2 @ s1_half).T)
    tr_covmean = float(np.sum(np.sqrt(np.clip(np.linalg.eigvalsh(prod), 0.0, None))))
    diff = mu1 - mu2
    return max(0.0, float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2.0 * tr_covmean))


def compute_av_sync_offset_ms(
    video_frames: np.ndarray,
    audio_waveform: np.ndarray,
    *,
    fps: int = 24,
    sample_rate: int = 32000,
    max_lag_ms: float = 500.0,
) -> dict[str, float]:
    """Compute audio-visual onset-envelope / motion-energy cross-correlation offset (ms).

    Positive offset means audio lags visual motion; negative means audio leads visual motion.
    Returns av_sync_offset_ms, av_sync_abs_offset_ms, and av_sync_corr.
    """
    nf = len(video_frames)
    mono = _to_mono(audio_waveform)
    if nf < 3 or len(mono) < max(64, sample_rate // fps):
        return {"av_sync_offset_ms": 0.0, "av_sync_abs_offset_ms": 0.0, "av_sync_corr": 0.0}

    # 1. Visual motion energy at video frame rate (T-1 -> padded to T)
    vf = video_frames.astype(np.float32) / 255.0
    motion = np.abs(vf[1:] - vf[:-1]).mean(axis=(1, 2, 3))
    motion_env = np.concatenate([[motion[0]], motion], axis=0)
    # Emphasize motion transients (positive temporal derivative)
    motion_onset = np.maximum(0.0, np.diff(motion_env, prepend=motion_env[0])) + 0.3 * motion_env

    # 2. Audio onset envelope aligned to exact video frame grid
    samples_per_frame = max(1, int(round(float(sample_rate) / float(fps))))
    usable = min(nf * samples_per_frame, len(mono))
    n_grid = usable // samples_per_frame
    if n_grid < 3:
        return {"av_sync_offset_ms": 0.0, "av_sync_abs_offset_ms": 0.0, "av_sync_corr": 0.0}

    frame_audio = mono[: n_grid * samples_per_frame].reshape(n_grid, samples_per_frame)
    aud_rms = np.sqrt(np.mean(frame_audio ** 2, axis=1) + 1e-12)
    aud_onset = np.maximum(0.0, np.diff(aud_rms, prepend=aud_rms[0])) + 0.3 * aud_rms

    # Resample both curves to 100 Hz (10 ms resolution) for sub-frame lag precision
    target_hz = 100.0
    dur_s = float(n_grid) / float(fps)
    n_hi = max(10, int(round(dur_s * target_hz)))
    t_lo = np.linspace(0.0, dur_s, n_grid, endpoint=False)
    t_hi = np.linspace(0.0, dur_s, n_hi, endpoint=False)
    v_hi = np.interp(t_hi, t_lo, motion_onset[:n_grid])
    a_hi = np.interp(t_hi, t_lo, aud_onset[:n_grid])

    v_std = float(np.std(v_hi))
    a_std = float(np.std(a_hi))
    if v_std < 1e-9 or a_std < 1e-9:
        return {"av_sync_offset_ms": 0.0, "av_sync_abs_offset_ms": 0.0, "av_sync_corr": 0.0}

    v_z = (v_hi - np.mean(v_hi)) / v_std
    a_z = (a_hi - np.mean(a_hi)) / a_std
    max_lag_bins = min(n_hi // 2, int(round((max_lag_ms / 1000.0) * target_hz)))
    best_lag = 0
    best_corr = -1.0
    for lag in range(-max_lag_bins, max_lag_bins + 1):
        if lag >= 0:
            v_slice = v_z[: n_hi - lag]
            a_slice = a_z[lag:]
        else:
            v_slice = v_z[-lag:]
            a_slice = a_z[: n_hi + lag]
        if len(v_slice) < 3:
            continue
        corr = float(np.mean(v_slice * a_slice))
        if corr > best_corr:
            best_corr = corr
            best_lag = lag

    offset_ms = float(best_lag) * (1000.0 / target_hz)
    return {
        "av_sync_offset_ms": round(offset_ms, 2),
        "av_sync_abs_offset_ms": round(abs(offset_ms), 2),
        "av_sync_corr": round(best_corr, 4),
    }


def check_tier2_audio_weights() -> dict[str, tuple[bool, str]]:
    """Gate Synchformer and SyncNet on local cache presence (no unapproved overseas pulls)."""
    out: dict[str, tuple[bool, str]] = {}
    for name, path in [("synchformer", SYNCHFORMER_WEIGHT_DIR), ("syncnet", SYNCNET_WEIGHT_DIR)]:
        if not path.exists():
            out[name] = (False, f"Tier-2 weight dir missing ({path})")
        else:
            files = list(path.glob("*.pt")) + list(path.glob("*.safetensors")) + list(path.glob("*.pth"))
            out[name] = (len(files) > 0, "ok" if files else f"No checkpoint files in {path}")
    return out


@dataclass
class AudioAVEvalConfig:
    device: str = "cpu"
    sample_rate: int = 32000
    fps: int = 24
    enable_tier2: bool = False
    local_files_only: bool = True


class AudioAVEvaluator:
    """Evaluates Tier-1 audio quality, collapse guards, FAD, CLAP, and AV-sync offset."""

    def __init__(self, config: AudioAVEvalConfig | None = None) -> None:
        enforce_home_env()
        self.cfg = config or AudioAVEvalConfig()
        self._clap_mod: Any = None
        self._clap_proc: Any = None
        self._clap_checked = False
        self._warnings: list[str] = []

    def _lazy_init_clap(self) -> None:
        if self._clap_checked:
            return
        self._clap_checked = True
        try:
            from transformers import ClapModel, ClapProcessor

            src = next((str(p) for p in CLAP_LOCAL_DIRS if p.exists()), "laion/clap-htsat-unfused")
            self._clap_proc = ClapProcessor.from_pretrained(src, local_files_only=self.cfg.local_files_only)
            self._clap_mod = ClapModel.from_pretrained(src, local_files_only=self.cfg.local_files_only).to(self.cfg.device).eval()
        except Exception as exc:
            self._warnings.append(f"clap_score unavailable (local_files_only={self.cfg.local_files_only}): {exc}")

    def compute_clap_score(self, waveform: np.ndarray, prompt: str, sample_rate: int = 32000) -> float | None:
        self._lazy_init_clap()
        if self._clap_mod is None or self._clap_proc is None or not prompt.strip():
            return None
        import torch
        import torch.nn.functional as F
        from scipy.signal import resample_poly
        import math

        mono = _to_mono(waveform)
        target_sr = 48000
        if sample_rate != target_sr and len(mono) > 0:
            g = math.gcd(sample_rate, target_sr)
            mono = resample_poly(mono, target_sr // g, sample_rate // g).astype(np.float32)

        with torch.inference_mode():
            inp = self._clap_proc(text=[prompt], audio=[mono], sampling_rate=target_sr, return_tensors="pt", padding=True).to(self.cfg.device)
            out = self._clap_mod(**inp)
            a_emb = F.normalize(out.audio_embeds.float(), dim=-1)
            t_emb = F.normalize(out.text_embeds.float(), dim=-1)
            return round(float((a_emb @ t_emb.T).squeeze().item()), 5)

    def evaluate_sample(
        self,
        *,
        audio_path: Path | str | None = None,
        waveform: np.ndarray | None = None,
        sample_rate: int | None = None,
        video_frames: np.ndarray | None = None,
        prompt: str = "",
        reference_waveform: np.ndarray | None = None,
    ) -> dict[str, Any]:
        sr = int(sample_rate if sample_rate is not None else self.cfg.sample_rate)
        if waveform is None:
            if audio_path is None:
                raise ValueError("Provide either audio_path or waveform.")
            waveform, sr = read_audio_wav(audio_path, target_sr=sr)

        collapse = check_audio_collapse(waveform)
        snr_db = compute_audio_snr_db(waveform, reference_waveform=reference_waveform)
        mel_emb = extract_log_mel_embedding(waveform, sample_rate=sr)
        clap_val = self.compute_clap_score(waveform, prompt=prompt, sample_rate=sr)

        sync_res = {"av_sync_offset_ms": 0.0, "av_sync_abs_offset_ms": 0.0, "av_sync_corr": 0.0}
        if video_frames is not None:
            sync_res = compute_av_sync_offset_ms(video_frames, waveform, fps=self.cfg.fps, sample_rate=sr)

        tier2_status: dict[str, Any] = {"synchformer_offset_ms": None, "lip_sync_conf": None, "tier2_status": "disabled"}
        if self.cfg.enable_tier2:
            t2_checks = check_tier2_audio_weights()
            tier2_status["tier2_status"] = {k: reason for k, (_, reason) in t2_checks.items()}

        return {
            "audio_snr_db": round(snr_db, 4),
            "audio_clip_ratio": collapse["audio_clip_ratio"],
            "audio_rms_db": collapse["audio_rms_db"],
            "audio_collapse_passed": collapse["passed"],
            "clap_score": clap_val,
            "av_sync_offset_ms": sync_res["av_sync_offset_ms"],
            "av_sync_abs_offset_ms": sync_res["av_sync_abs_offset_ms"],
            "av_sync_corr": sync_res["av_sync_corr"],
            "log_mel_embedding": mel_emb.tolist(),
            **tier2_status,
            "audio_warnings": list(self._warnings),
        }
