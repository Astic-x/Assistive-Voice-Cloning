"""Engine A: XTTS-v2 (end-to-end zero-shot). Needs requirements-xtts.txt.

STATUS: written from the documented coqui-tts API but NOT yet run on the team's
machines. Day-1 task: run it on one reference clip and fix anything that differs.
Note: XTTS-v2 weights have a non-commercial licence; fine for the project, cite it in the paper.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .base import VoiceEngine, VoiceProfile


class XttsEngine(VoiceEngine):
    name = "xtts"
    output_sample_rate = 24000
    MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"

    def __init__(self, language: str = "en", device: Optional[str] = None):
        self.language = language
        self._device = device
        self._device_name = None  # set when the model is loaded
        self._model = None  # loaded on first use (slow, big)

    def _load(self):
        if self._model is None:
            import soundfile as sf
            import torch
            import torchaudio
            
            # Windows fallback: avoid torchcodec/FFmpeg-shared DLL crashes when loading WAVs.
            _orig_load = torchaudio.load

            def _safe_load(path, *args, **kwargs):
                try:
                    return _orig_load(path, *args, **kwargs)
                except RuntimeError:
                    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
                    return torch.from_numpy(data.T.copy()), sr

            torchaudio.load = _safe_load
            from TTS.api import TTS  # provided by the coqui-tts package

            device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._device_name = device
            self._model = TTS(self.MODEL).to(device).synthesizer.tts_model
        return self._model

    def create_profile(self, reference_wavs: list[Path], profile_id: str) -> VoiceProfile:
        model = self._load()
        gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
            audio_path=[str(p) for p in reference_wavs]
        )
        return VoiceProfile(
            engine=self.name,
            # Stored as CPU numpy so a profile made on a Kaggle GPU loads on a CPU-only laptop
            # (pickled CUDA tensors cannot be unpickled without CUDA).
            payload={
                "gpt_cond_latent": gpt_cond_latent.detach().cpu().numpy(),
                "speaker_embedding": speaker_embedding.detach().cpu().numpy(),
            },
            meta={"profile_id": profile_id, "references": [str(p) for p in reference_wavs]},
        )

    def synthesize(self, text, profile, out_path, seed=None) -> Path:
        import soundfile as sf
        import torch

        self._check(profile)
        model = self._load()
        if seed is not None:
            torch.manual_seed(seed)
        # numpy -> tensors on whichever device THIS machine is using
        gpt_cond_latent = torch.from_numpy(profile.payload["gpt_cond_latent"]).to(self._device_name)
        speaker_embedding = torch.from_numpy(profile.payload["speaker_embedding"]).to(self._device_name)
        out = model.inference(text, self.language, gpt_cond_latent, speaker_embedding)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        wav = out["wav"]
        wav = wav.cpu().numpy() if hasattr(wav, "cpu") else wav
        sf.write(str(out_path), wav, self.output_sample_rate)
        return out_path
