"""Small, shared audio helpers (read, write, mono, resample) used by DSP and evaluation.

soundfile is imported lazily inside the I/O functions, so the pure-array helpers work
without it. We deliberately avoid torchaudio/FFmpeg here: both caused DLL problems on Windows.
"""
from __future__ import annotations

from math import gcd
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.signal import resample_poly


def to_mono(y: np.ndarray) -> np.ndarray:
    """Return float32 mono. Accepts (samples,) or soundfile-style (samples, channels)."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 2:
        y = y.mean(axis=1)
    return y


def resample(y: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Polyphase resampling to sr_out (float32). No-op if the rates already match."""
    y = np.asarray(y, dtype=np.float32)
    if int(sr_in) == int(sr_out):
        return y
    g = gcd(int(sr_in), int(sr_out))
    return resample_poly(y, int(sr_out) // g, int(sr_in) // g).astype(np.float32)


def load_audio(path, target_sr: Optional[int] = None) -> tuple[np.ndarray, int]:
    """Read a wav as float32 mono; optionally resample. Returns (samples, sample_rate)."""
    import soundfile as sf

    y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    y = to_mono(y)
    if target_sr is not None and int(sr) != int(target_sr):
        y = resample(y, sr, target_sr)
        sr = int(target_sr)
    return y, int(sr)


def save_audio(path, y: np.ndarray, sr: int) -> Path:
    """Write float audio as 16-bit PCM wav (clipped to [-1, 1]). Creates parent folders."""
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(np.asarray(y, dtype=np.float32), -1.0, 1.0), int(sr), subtype="PCM_16")
    return path
