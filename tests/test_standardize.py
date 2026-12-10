import tempfile
import unittest
from pathlib import Path

import numpy as np

from python_service import audio_io
from python_service.dsp import standardize


def _tone(sr, seconds=1.0, freq=440.0, amp=0.2, dc=0.1):
    t = np.arange(int(sr * seconds)) / sr
    return (amp * np.sin(2 * np.pi * freq * t) + dc).astype(np.float32)


class StandardizeArray(unittest.TestCase):
    def test_output_rate_length_and_dtype(self):
        y, sr = standardize.standardize_array(_tone(16000), 16000, target_sr=22050)
        self.assertEqual(sr, 22050)
        self.assertEqual(y.dtype, np.float32)
        self.assertAlmostEqual(len(y) / sr, 1.0, places=2)

    def test_dc_removed_and_peak_set(self):
        y, _ = standardize.standardize_array(_tone(16000), 16000, target_sr=16000, peak_dbfs=-1.0)
        self.assertLess(abs(float(y.mean())), 1e-3)
        self.assertAlmostEqual(float(np.max(np.abs(y))), 10 ** (-1.0 / 20), places=3)

    def test_stereo_is_mixed_to_mono(self):
        mono = _tone(16000)
        stereo = np.stack([mono, mono], axis=1)
        y, _ = standardize.standardize_array(stereo, 16000, target_sr=16000)
        self.assertEqual(y.ndim, 1)

    def test_loudness_independent(self):
        quiet, _ = standardize.standardize_array(_tone(16000, amp=0.01, dc=0), 16000, 16000)
        loud, _ = standardize.standardize_array(_tone(16000, amp=0.9, dc=0), 16000, 16000)
        self.assertAlmostEqual(float(np.max(np.abs(quiet))), float(np.max(np.abs(loud))), places=3)

    def test_silence_is_not_amplified_to_nan(self):
        y, _ = standardize.standardize_array(np.zeros(1600, dtype=np.float32), 16000, 16000)
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertEqual(float(np.max(np.abs(y))), 0.0)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            standardize.standardize_array(np.zeros(0, dtype=np.float32), 16000)

    def test_does_not_change_timing(self):
        # Standardization must not alter duration (that is the DSP stage's job, not ours).
        y, sr = standardize.standardize_array(_tone(16000, seconds=2.0), 16000)
        self.assertAlmostEqual(len(y) / sr, 2.0, places=2)


class StandardizeFile(unittest.TestCase):
    def setUp(self):
        try:
            import soundfile  # noqa: F401
        except ImportError:
            self.skipTest("soundfile not installed")

    def test_roundtrip(self):
        tmp = Path(tempfile.mkdtemp())
        audio_io.save_audio(tmp / "in.wav", _tone(16000, dc=0), 16000)
        out = standardize.standardize_file(tmp / "in.wav", tmp / "out" / "in.wav")
        y, sr = audio_io.load_audio(out)
        self.assertEqual(sr, 22050)
        self.assertAlmostEqual(len(y) / sr, 1.0, places=2)


if __name__ == "__main__":
    unittest.main()
