"""The fixed measuring stick: identical for every engine, DSP config and condition.

Implemented now (Phase 1):
  * WER   : faster-whisper transcribes the cloned audio; our own transparent edit-distance WER
            compares it with the intended text (also reports substitutions/deletions/insertions).
  * Speaker similarity : cosine similarity of Resemblyzer embeddings (clone vs the patient's
            ORIGINAL recording(s)).
Planned later: PER, prosody/timing descriptors, UTMOS, MCD (see the metric plan).

Interpretation reminders
  * Similarity is a GUARD RAIL, not an improvement score. Matching the dysarthric original perfectly
    means the slur was copied. Always report it together with WER.
  * Whisper leans on language context and may "guess" smeared words, which can hide differences.
    Use full sentences, keep the Whisper model fixed, and consider PER later.
  * Keep prompts free of digits/abbreviations: Whisper may write "2" where the prompt says "two".
  * Clones shorter than ~2 s give unreliable speaker embeddings.

CLI:  python -m python_service.evaluation.metrics --wav clone.wav --text "the intended sentence" \
          --ref-wav original1.wav original2.wav [--csv results/scores.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from python_service import audio_io, config

# ----------------------------------------------------------------------------- text / WER

_APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'"})


def normalize_text(text: str) -> str:
    """Lowercase, drop punctuation (keep apostrophes inside words), collapse whitespace."""
    t = text.lower().translate(_APOSTROPHES)
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    t = re.sub(r"(?<![a-z0-9])'|'(?![a-z0-9])", "", t)  # apostrophes only between letters
    return re.sub(r"\s+", " ", t).strip()


def word_error_rate(reference: str, hypothesis: str) -> dict:
    """WER = (S + D + I) / number of reference words, via Levenshtein alignment.

    Written out explicitly (instead of calling a library) so it can be explained and checked
    by hand in a viva. Tests cross-check it against jiwer when jiwer is installed.
    """
    ref = normalize_text(reference).split()
    hyp = normalize_text(hypothesis).split()
    if not ref:
        raise ValueError("Reference text is empty after normalization.")
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    i, j, subs, dels, ins = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] != hyp[j - 1]:
                subs += 1
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return {
        "wer": (subs + dels + ins) / n,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "ref_words": n,
    }


# ----------------------------------------------------------------------------- ASR

_WHISPER: Optional[tuple] = None  # (model_name, model)


def _get_whisper(model_name: str):
    global _WHISPER
    if _WHISPER is None or _WHISPER[0] != model_name:
        from faster_whisper import WhisperModel

        _WHISPER = (model_name, WhisperModel(model_name, device="cpu", compute_type="int8"))
    return _WHISPER[1]


def transcribe(wav_path, model_name: str = config.WHISPER_MODEL) -> str:
    """Transcribe with greedy-ish, deterministic settings. We decode the audio ourselves
    (soundfile + scipy) instead of letting the ASR library call FFmpeg."""
    y, _ = audio_io.load_audio(wav_path, target_sr=config.EVAL_SAMPLE_RATE)
    segments, _info = _get_whisper(model_name).transcribe(
        y,
        language="en",
        beam_size=5,
        temperature=0.0,
        condition_on_previous_text=False,
    )
    return " ".join(seg.text.strip() for seg in segments).strip()


# ----------------------------------------------------------------------------- speaker similarity

_ENCODER = None


def _get_encoder():
    global _ENCODER
    if _ENCODER is None:
        from resemblyzer import VoiceEncoder

        _ENCODER = VoiceEncoder(device="cpu")
    return _ENCODER


def speaker_embedding(wav_paths: Iterable) -> np.ndarray:
    """Unit-length Resemblyzer embedding of one or several recordings (averaged if several)."""
    from resemblyzer import preprocess_wav

    wavs = []
    for p in wav_paths:
        y, sr = audio_io.load_audio(p)
        wavs.append(preprocess_wav(y, source_sr=sr))
    if not wavs:
        raise ValueError("No reference recordings given.")
    enc = _get_encoder()
    emb = enc.embed_speaker(wavs) if len(wavs) > 1 else enc.embed_utterance(wavs[0])
    return emb / np.linalg.norm(emb)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def speaker_similarity(clone_wav, reference_wavs: Iterable) -> float:
    """Cosine similarity between the clone and the speaker's ORIGINAL recording(s). Range about -1..1."""
    return cosine(speaker_embedding([clone_wav]), speaker_embedding(reference_wavs))


# ----------------------------------------------------------------------------- one-call scoring

def score_clone(
    clone_wav,
    text: str,
    reference_wavs: Iterable,
    whisper_model: str = config.WHISPER_MODEL,
) -> dict:
    """Score one cloned utterance. `text` is what the engine was asked to say."""
    hypothesis = transcribe(clone_wav, whisper_model)
    row = {"clone_wav": str(clone_wav), "text": text, "hypothesis": hypothesis}
    row.update(word_error_rate(text, hypothesis))
    row["speaker_similarity"] = speaker_similarity(clone_wav, list(reference_wavs))
    y, sr = audio_io.load_audio(clone_wav)
    row["duration_s"] = len(y) / sr
    row["whisper_model"] = whisper_model
    return row


def append_row(row: dict, csv_path) -> Path:
    """Append one result row to a CSV (header written on first use). Add your own columns
    (engine, speaker, condition, dsp_config, seed) to `row` before calling."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)
    return csv_path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Score one cloned utterance (WER + speaker similarity).")
    ap.add_argument("--wav", required=True, help="cloned/synthesized wav to score")
    ap.add_argument("--text", required=True, help="the text the engine was asked to say")
    ap.add_argument("--ref-wav", required=True, nargs="+", help="original recording(s) of the speaker")
    ap.add_argument("--whisper-model", default=config.WHISPER_MODEL)
    ap.add_argument("--csv", default=None, help="optionally append the row to this CSV")
    args = ap.parse_args(argv)
    row = score_clone(args.wav, args.text, args.ref_wav, args.whisper_model)
    if args.csv:
        append_row(row, args.csv)
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
