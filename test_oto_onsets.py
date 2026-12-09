"""Regression cases for CV onset estimation with known synthetic landmarks."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import signal

from audio_analysis import analyze
import synthetic_voice as sv
from voicebank import make_oto


class OtoOnsetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "fixture.wav"
        rng = np.random.default_rng(368)
        self.time = sv.timeline(2.4)
        self.audio = sv.take(2.4, 251, rng, "a", start=0.720, end=2.1)
        self.audio += sv.fan(len(self.time), rng, 0.0018)
        band = signal.butter(5, (2300, 6800), fs=sv.RATE, btype="bandpass", output="sos")
        self.hiss = signal.sosfilt(band, rng.standard_normal(len(self.time)))
        self.hiss /= np.std(self.hiss)

    def stop(self, start, aspiration_db):
        attack = 0.09 * self.hiss * sv.envelope(self.time, start, start + 0.007, 0.0009, 0.003)
        aspirated = 0.12 * 10 ** (aspiration_db / 20) * self.hiss
        aspirated *= sv.envelope(self.time, start + 0.007, 0.730, 0.010, 0.009)
        return attack + aspirated

    def measure(self, alias):
        row = analyze(sv.write(self.path, self.audio), alias)
        return row, make_oto({**row, "alias": alias})

    def test_preserves_burst_with_weak_aspiration(self):
        for alias, aspiration in (("か", -53), ("きゃ", -56)):
            with self.subTest(alias=alias):
                self.audio += self.stop(0.628, aspiration)
                row, oto = self.measure(alias)
                self.assertAlmostEqual(0.628, row["consonant_onset_s"], delta=0.025)
                self.assertLess(oto.offset_ms, 628)
                self.assertGreater(oto.preutterance_ms, 90)
                self.audio -= self.stop(0.628, aspiration)

    def test_does_not_bridge_unrelated_high_band_chirp(self):
        self.audio += sv.bird_chirps(self.time, (0.662,), peak=0.075, length=0.026, high=4900, low=3800)
        row, oto = self.measure("か")
        self.assertGreaterEqual(row["consonant_onset_s"], 0.702)
        self.assertGreater(oto.offset_ms, 688)

    def test_ignores_a_separate_bass_hit_before_a_real_stop(self):
        hit_time = self.time - 0.632
        self.audio += 0.30 * np.exp(-(hit_time / 0.010) ** 2) * np.sin(2 * np.pi * 138 * hit_time)
        self.audio += self.stop(0.678, -34)
        row, oto = self.measure("きゃ")
        self.assertAlmostEqual(row["consonant_onset_s"], 0.678, delta=0.020)
        self.assertGreater(oto.offset_ms, 632)
        self.assertLess(oto.offset_ms, 678)

    def test_flags_plosive_label_with_no_detected_onset(self):
        # A strong vowel attack alone cannot validate the spelling of a take.
        fast = sv.envelope(self.time, 0.720, 2.1, 0.005, 0.2)
        rng = np.random.default_rng(271)
        self.audio = sv.place(2.4, 0.720, sv.vowel(1.38, 250, rng)) * fast
        row, _ = self.measure("ぱ")
        self.assertEqual(row["consonant_onset_s"], row["vowel_onset_s"])
        self.assertIn("consonant_onset_uncertain", row["flags"])


if __name__ == "__main__":
    unittest.main()
