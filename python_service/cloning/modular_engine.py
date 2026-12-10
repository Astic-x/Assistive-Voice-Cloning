"""Engine B: modular stack = speaker encoder -> synthesizer -> vocoder. Needs requirements-modular.txt.

STATUS: the speaker-encoder half (Resemblyzer, 256-d vector) is written but untested here.
The synthesizer + vocoder half is an OPEN DECISION (day-1 bake-off). Candidates:
  * Real-Time-Voice-Cloning pretrained models (Jia et al. style: encoder + Tacotron + vocoder;
    note its default vocoder is not HiFi-GAN, so state the real vocoder in the paper), or
  * another Coqui zero-shot model that accepts a speaker reference.
Implement `_speak()` for the chosen one; nothing else in the project needs to change.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .base import VoiceEngine, VoiceProfile


class ModularEngine(VoiceEngine):
    name = "modular"
    output_sample_rate = 22050

    def __init__(self):
        self._encoder = None

    def _load_encoder(self):
        if self._encoder is None:
            from resemblyzer import VoiceEncoder

            self._encoder = VoiceEncoder(device="cpu")
        return self._encoder

    def create_profile(self, reference_wavs: list[Path], profile_id: str) -> VoiceProfile:
        from resemblyzer import preprocess_wav

        encoder = self._load_encoder()
        wavs = [preprocess_wav(Path(p)) for p in reference_wavs]
        embedding = encoder.embed_speaker(wavs)  # averaged, L2-normalised 256-d vector
        return VoiceProfile(
            engine=self.name,
            payload={"embedding": embedding},
            meta={"profile_id": profile_id, "references": [str(p) for p in reference_wavs]},
        )

    def synthesize(self, text, profile, out_path, seed: Optional[int] = None) -> Path:
        self._check(profile)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        return self._speak(text, profile.payload["embedding"], out_path, seed)

    def _speak(self, text: str, embedding, out_path: Path, seed: Optional[int]) -> Path:
        raise NotImplementedError(
            "Engine B synthesizer + vocoder not chosen yet. Implement _speak() "
            "in modular_engine.py after the bake-off."
        )
