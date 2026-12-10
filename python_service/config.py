"""Central configuration: paths, seeds, engine choice. Nothing else hard-codes these."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TORGO_RAW = DATA / "torgo_raw"
# Layout (never overwrite results of another configuration):
#   processed_dsp/<dsp_config>/<speaker>/<utt>.wav
#   voice_profiles/<engine>/<speaker>__<dsp_config>.pkl
#   synthesized/<engine>/<condition>/seed<seed>/<speaker>/<prompt>.wav
PROCESSED_DSP = DATA / "processed_dsp"
VOICE_PROFILES = DATA / "voice_profiles"
SYNTHESIZED = DATA / "synthesized"
RESULTS = ROOT / "results"          # CSV/plots for the paper (tracked in Git)
SUBSET_MANIFEST = DATA / "subset_manifest.json"

# Generation is stochastic: run every experiment once per seed, report mean +/- std.
SEEDS = [0, 1, 2]

# Which engine is used when none is requested: "xtts" (A) or "modular" (B).
# Override per run: set VC_ENGINE, pass --engine, or send ?engine= to the API.
DEFAULT_ENGINE = os.getenv("VC_ENGINE", "xtts")

# All metrics are computed at this rate, whatever rate the engine outputs.
EVAL_SAMPLE_RATE = 16000

# Always-on standardization (dsp/standardize.py), applied identically to EVERY condition.
STANDARD_SAMPLE_RATE = 22050
STANDARD_PEAK_DBFS = -1.0

# faster-whisper model used for WER. "base.en" is a sensible CPU default; keep it fixed
# across all conditions and engines (changing it changes every WER number).
WHISPER_MODEL = "base.en"


def ensure_dirs() -> None:
    for p in (TORGO_RAW, PROCESSED_DSP, VOICE_PROFILES, SYNTHESIZED, RESULTS):
        p.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
