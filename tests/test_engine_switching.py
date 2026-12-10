"""Checks the engine interface and switching without any real model installed."""
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from python_service.cloning import VoiceEngine, VoiceProfile, get_engine, register_engine
from python_service.cloning.base import EngineMismatchError


class _Dummy(VoiceEngine):
    output_sample_rate = 16000

    def create_profile(self, reference_wavs, profile_id):
        return VoiceProfile(self.name, {"v": np.arange(4.0)}, {"profile_id": profile_id})

    def synthesize(self, text, profile, out_path, seed=None):
        self._check(profile)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pcm = (np.sin(np.linspace(0, 100, 1600)) * 3000).astype("<i2")
        with wave.open(str(out_path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.output_sample_rate)
            w.writeframes(pcm.tobytes())
        return out_path


class _A(_Dummy):
    name = "dummy_a"


class _B(_Dummy):
    name = "dummy_b"


class EngineSwitching(unittest.TestCase):
    def setUp(self):
        register_engine("dummy_a", _A)
        register_engine("dummy_b", _B)
        self.tmp = Path(tempfile.mkdtemp())

    def test_same_code_runs_on_both_engines(self):
        for name in ("dummy_a", "dummy_b"):
            engine = get_engine(name)
            profile = engine.get_or_create_profile([], "spk1__none", self.tmp / "profiles")
            out = engine.synthesize("hello", profile, self.tmp / name / "out.wav", seed=0)
            self.assertTrue(out.exists())

    def test_profiles_are_stored_per_engine(self):
        for name in ("dummy_a", "dummy_b"):
            get_engine(name).get_or_create_profile([], "spk1__none", self.tmp / "profiles")
        self.assertTrue((self.tmp / "profiles" / "dummy_a" / "spk1__none.pkl").exists())
        self.assertTrue((self.tmp / "profiles" / "dummy_b" / "spk1__none.pkl").exists())

    def test_profile_cached_and_reused(self):
        e = get_engine("dummy_a")
        p1 = e.get_or_create_profile([], "spk2", self.tmp / "profiles")
        p2 = e.get_or_create_profile([], "spk2", self.tmp / "profiles")
        self.assertTrue(np.array_equal(p1.payload["v"], p2.payload["v"]))

    def test_wrong_engine_profile_is_rejected_clearly(self):
        pa = get_engine("dummy_a").create_profile([], "spk3")
        with self.assertRaises(EngineMismatchError):
            get_engine("dummy_b").synthesize("hi", pa, self.tmp / "x.wav")

    def test_unknown_engine_error_lists_options(self):
        with self.assertRaises(ValueError) as cm:
            get_engine("nope")
        self.assertIn("xtts", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
