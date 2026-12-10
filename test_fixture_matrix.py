"""The onset fixture matrix: every consonant type at a low, middle and high F0 puts the
oto beat within 30 ms of the true vowel onset, so a short note starts on its vowel."""

from pathlib import Path
import json
import tempfile
import unittest

from audio_analysis import analyze
import fixture_matrix as fm
import synthetic_voice as sv
from voicebank import make_oto


class FixtureMatrixTests(unittest.TestCase):
    def test_every_case_lands_the_vowel_on_the_beat(self):
        with tempfile.TemporaryDirectory() as temp:
            for case in fm.CASES:
                for f0 in fm.F0S:
                    with self.subTest(case=case, f0=f0):
                        alias, audio, consonant, vowel = fm.build(case, f0)
                        path = sv.write(Path(temp) / f"{case}-{f0}.wav", audio)
                        row = analyze(path, alias)
                        oto = make_oto({**row, "alias": alias})
                        beat = (oto.offset_ms + oto.preutterance_ms) / 1000
                        self.assertLessEqual(abs(vowel - beat), 0.030)
                        if consonant is not None:
                            # The consonant is kept: the sample starts no later than 30 ms into it.
                            self.assertLessEqual(oto.offset_ms / 1000, consonant + 0.030)

    def test_generate_writes_truth_for_each_file(self):
        with tempfile.TemporaryDirectory() as temp:
            fm.generate(Path(temp))
            truth = json.loads((Path(temp) / "truth.json").read_text(encoding="utf-8"))
            self.assertEqual(len(truth), len(fm.CASES) * len(fm.F0S) + 6)
            for name in truth:
                self.assertTrue((Path(temp) / name).is_file())


if __name__ == "__main__":
    unittest.main()
