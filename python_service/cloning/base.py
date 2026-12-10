"""The ONE interface the rest of the project uses to talk to a voice-cloning model.

DSP, evaluation, the API and the experiments only ever call create_profile() and
synthesize(). Which model sits behind them (engine A or B) is a config switch.
"""
from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class VoiceProfile:
    """A stored voice identity. `payload` is engine-specific and opaque to callers
    (XTTS: conditioning latents; modular: a speaker-embedding vector)."""

    engine: str
    payload: Any
    meta: dict = field(default_factory=dict)  # profile_id, reference files, dsp_config, ...


class EngineMismatchError(RuntimeError):
    pass


class VoiceEngine(ABC):
    name: str = ""
    output_sample_rate: int = 22050

    @abstractmethod
    def create_profile(self, reference_wavs: list[Path], profile_id: str) -> VoiceProfile:
        """Build a voice profile from one or more (already DSP-processed) reference wavs."""

    @abstractmethod
    def synthesize(
        self, text: str, profile: VoiceProfile, out_path: Path, seed: Optional[int] = None
    ) -> Path:
        """Speak `text` in the profile's voice, write a wav to out_path, return out_path."""

    # ---- shared helpers (same for every engine) ----
    def _check(self, profile: VoiceProfile) -> None:
        if profile.engine != self.name:
            raise EngineMismatchError(
                f"Profile '{profile.meta.get('profile_id')}' was made with engine "
                f"'{profile.engine}', but the active engine is '{self.name}'. "
                f"Re-create the profile with this engine (it only needs the reference wavs)."
            )

    def profile_path(self, directory: Path, profile_id: str) -> Path:
        return Path(directory) / self.name / f"{profile_id}.pkl"

    def save_profile(self, profile: VoiceProfile, directory: Path) -> Path:
        self._check(profile)
        path = self.profile_path(directory, profile.meta["profile_id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(profile, f)  # our own files only; never load profiles from strangers
        return path

    def load_profile(self, directory: Path, profile_id: str) -> VoiceProfile:
        with open(self.profile_path(directory, profile_id), "rb") as f:
            profile = pickle.load(f)
        self._check(profile)
        return profile

    def get_or_create_profile(
        self, reference_wavs: list[Path], profile_id: str, directory: Path
    ) -> VoiceProfile:
        """Reuse a cached profile for THIS engine, else build and save it (embeddings are computed once)."""
        path = self.profile_path(directory, profile_id)
        if path.exists():
            return self.load_profile(directory, profile_id)
        profile = self.create_profile(reference_wavs, profile_id)
        self.save_profile(profile, directory)
        return profile
