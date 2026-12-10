"""Interactive CLI for live voice-cloning demos.

Usage:
    python demo.py M03
    python demo.py control_sample.wav
    python demo.py clip1.wav clip2.wav --seed 42
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# Silence noisy `[transformers] Model config: bos_token_id...` warnings
# without touching Hugging Face / tqdm progress bars.
logging.getLogger("transformers").setLevel(logging.ERROR)
try:
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
except ImportError:
    pass

from python_service.cloning import get_engine
from python_service.cloning.base import VoiceEngine, VoiceProfile
from python_service.dsp.standardize import standardize_many

# Standard project folders
RAW_DIR = Path("data/torgo_raw")
STD_DIR = Path("data/torgo_standardized")
OUT_DIR = Path("data/synthesized")


def resolve_inputs(inputs: list[str]) -> tuple[str, list[Path]]:
    """Turn CLI arguments (paths, filenames, or speaker prefixes) into .wav paths."""
    clips: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_file():
            # Case 1: Full or relative path to an existing .wav file
            clips.append(p)
        elif (RAW_DIR / item).is_file():
            # Case 2: Just a filename living inside data/torgo_raw/
            clips.append(RAW_DIR / item)
        else:
            # Case 3: Speaker prefix like "M03" -> matches data/torgo_raw/M03_*.wav
            matches = sorted(RAW_DIR.glob(f"{item}_*.wav"))
            if matches:
                clips.extend(matches)
            else:
                raise FileNotFoundError(
                    f"Could not find audio file or speaker prefix: '{item}'"
                )

    # Use the first input's stem (e.g. "M03" or "control_sample") to label outputs
    label = Path(inputs[0]).stem
    return label, clips


def load_or_build_profile(
    eng: VoiceEngine,
    inputs: list[str],
    cache: dict[str, VoiceProfile],
) -> tuple[str, VoiceProfile]:
    """Standardize reference audio and build (or reuse) an XTTS voice profile."""
    label, raw_clips = resolve_inputs(inputs)

    # If we already built this speaker's profile in this session, reuse it instantly
    if label in cache:
        print(f"Switched to cached profile '{label}' (0.0s).\n")
        return label, cache[label]

    print(f"Reference clips ({len(raw_clips)}): {[c.name for c in raw_clips]}")

    # Step 1: Always-on audio standardization (mono, DC removal, 22,050 Hz, -1 dBFS)
    STD_DIR.mkdir(parents=True, exist_ok=True)
    std_clips = standardize_many(raw_clips, STD_DIR)
    print(f"Standardized -> {STD_DIR}\\ (mono, 22.05 kHz, DC-removed, peak-normalized)")

    # Step 2: Extract speaker conditioning latents (loads XTTS-v2 on the very first call)
    print("Building voice profile...")
    t0 = time.perf_counter()
    profile = eng.create_profile(std_clips, f"demo_{label}")
    print(f"Profile '{label}' ready in {time.perf_counter() - t0:.1f}s.\n")

    cache[label] = profile
    return label, profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive voice cloning demo.")
    parser.add_argument(
        "audio",
        nargs="+",
        help="Path to .wav file(s), filename in data/torgo_raw/, or speaker prefix (e.g. M03, MC01).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Create the engine handle once; the heavy XTTS model loads lazily on first profile build
    eng = get_engine("xtts")
    profile_cache: dict[str, VoiceProfile] = {}
    clip_counters: dict[str, int] = {}

    try:
        active_label, active_profile = load_or_build_profile(eng, args.audio, profile_cache)
    except FileNotFoundError as exc:
        sys.exit(str(exc))

    print("Commands: type a sentence to synthesize | '/switch <speaker_or_wav>' | 'q' to quit\n")

    while True:
        try:
            text = input(f"[{active_label}] Enter sentence: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not text or text.lower() in {"q", "quit", "exit"}:
            break

        # Switch speaker profiles without reloading the XTTS-v2 model
        if text.lower().startswith("/switch "):
            new_targets = text.split()[1:]
            if not new_targets:
                print("Usage: /switch MC01  (or /switch control_sample.wav)\n")
                continue
            try:
                active_label, active_profile = load_or_build_profile(
                    eng, new_targets, profile_cache
                )
            except FileNotFoundError as exc:
                print(f"Error: {exc}\n")
            continue

        # Synthesize the sentence using the active speaker's cached profile
        count = clip_counters.get(active_label, 0) + 1
        clip_counters[active_label] = count
        out_path = OUT_DIR / f"demo_{active_label}_{count:02d}.wav"

        t_synth = time.perf_counter()
        saved = eng.synthesize(text, active_profile, out_path, seed=args.seed)
        elapsed = time.perf_counter() - t_synth
        print(f"Saved: {saved}  ({elapsed:.1f}s)\n")


if __name__ == "__main__":
    main()