"""ALWAYS-ON standardization, applied identically to EVERY condition (reference, baseline, proposed).

Steps: mono -> remove DC offset -> resample to config.STANDARD_SAMPLE_RATE -> peak-normalize.

This is NOT part of our contribution. If only the proposed condition received it, any gain could come
from loudness or sample-rate differences instead of the DSP correction. It changes no timing,
pitch or spectral shape beyond what resampling does.

Known limitation: peak normalization lets one loud click set the gain for the whole clip. If TORGO
clips show this, switch to RMS normalization for ALL conditions and record the change in the log.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from python_service import audio_io, config


def remove_dc(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    return (y - y.mean()).astype(np.float32)


def peak_normalize(y: np.ndarray, target_dbfs: float = config.STANDARD_PEAK_DBFS) -> np.ndarray:
    """Scale so the largest absolute sample sits at target_dbfs. Silent audio is returned unchanged."""
    y = np.asarray(y, dtype=np.float32)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak < 1e-8:
        return y
    target = 10.0 ** (target_dbfs / 20.0)
    return (y * (target / peak)).astype(np.float32)


def standardize_array(
    y: np.ndarray,
    sr: int,
    target_sr: int = config.STANDARD_SAMPLE_RATE,
    peak_dbfs: float = config.STANDARD_PEAK_DBFS,
) -> tuple[np.ndarray, int]:
    """Standardize an in-memory signal. Returns (float32 mono samples, target_sr)."""
    y = audio_io.to_mono(y)
    if y.size == 0:
        raise ValueError("Cannot standardize an empty audio signal.")
    y = remove_dc(y)
    y = audio_io.resample(y, sr, target_sr)
    y = peak_normalize(y, peak_dbfs)
    return y, int(target_sr)


def standardize_file(
    in_path,
    out_path,
    target_sr: int = config.STANDARD_SAMPLE_RATE,
    peak_dbfs: float = config.STANDARD_PEAK_DBFS,
) -> Path:
    y, sr = audio_io.load_audio(in_path)
    y, sr = standardize_array(y, sr, target_sr, peak_dbfs)
    return audio_io.save_audio(out_path, y, sr)


def standardize_many(paths: Iterable, out_dir, **kwargs) -> list[Path]:
    """Standardize several files into out_dir, keeping their file names."""
    out_dir = Path(out_dir)
    return [standardize_file(p, out_dir / Path(p).name, **kwargs) for p in paths]
