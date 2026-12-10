import tempfile
import unittest
from pathlib import Path

import numpy as np

from python_service.evaluation import metrics


class NormalizeText(unittest.TestCase):
    def test_case_punctuation_whitespace(self):
        self.assertEqual(metrics.normalize_text("  Hello,   WORLD! "), "hello world")

    def test_apostrophes_kept_inside_words_only(self):
        self.assertEqual(metrics.normalize_text("Don't 'quote' it"), "don't quote it")
        self.assertEqual(metrics.normalize_text("It\u2019s fine"), "it's fine")


class WordErrorRate(unittest.TestCase):
    def test_perfect(self):
        r = metrics.word_error_rate("the cat sat", "The cat sat.")
        self.assertEqual(r["wer"], 0.0)

    def test_one_substitution(self):
        r = metrics.word_error_rate("the cat sat", "the hat sat")
        self.assertAlmostEqual(r["wer"], 1 / 3)
        self.assertEqual((r["substitutions"], r["deletions"], r["insertions"]), (1, 0, 0))

    def test_deletion_and_insertion(self):
        self.assertEqual(metrics.word_error_rate("a b c d", "a b d")["deletions"], 1)
        self.assertEqual(metrics.word_error_rate("a b c", "a b x c")["insertions"], 1)

    def test_empty_hypothesis_is_all_deletions(self):
        r = metrics.word_error_rate("a b c", "")
        self.assertEqual((r["wer"], r["deletions"]), (1.0, 3))

    def test_wer_can_exceed_one(self):
        self.assertGreater(metrics.word_error_rate("a", "x y z")["wer"], 1.0)

    def test_empty_reference_raises(self):
        with self.assertRaises(ValueError):
            metrics.word_error_rate("...", "anything")

    def test_matches_jiwer_when_installed(self):
        try:
            import jiwer
        except ImportError:
            self.skipTest("jiwer not installed")
        pairs = [
            ("hello this is a test of the system", "hello this is test of a system"),
            ("one two three four five", "one three five"),
            ("a b", "c d e f"),
        ]
        for ref, hyp in pairs:
            self.assertAlmostEqual(metrics.word_error_rate(ref, hyp)["wer"], jiwer.wer(ref, hyp))


class Cosine(unittest.TestCase):
    def test_identical_orthogonal_opposite(self):
        a = np.array([1.0, 2.0, 3.0])
        self.assertAlmostEqual(metrics.cosine(a, a), 1.0)
        self.assertAlmostEqual(metrics.cosine(np.array([1.0, 0]), np.array([0, 1.0])), 0.0)
        self.assertAlmostEqual(metrics.cosine(a, -a), -1.0)


class AppendRow(unittest.TestCase):
    def test_header_written_once(self):
        p = Path(tempfile.mkdtemp()) / "r.csv"
        metrics.append_row({"a": 1, "b": 2}, p)
        metrics.append_row({"a": 3, "b": 4}, p)
        lines = p.read_text().strip().splitlines()
        self.assertEqual(lines, ["a,b", "1,2", "3,4"])


if __name__ == "__main__":
    unittest.main()
