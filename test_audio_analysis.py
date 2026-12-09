"""Offline regression checks for pitch, CV landmarks and breath handling."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import signal
from scipy.io import wavfile

from audio_analysis import analyze, family, pitch_contour


class AnalysisTests(unittest.TestCase):
    rate = 44100

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rng = np.random.default_rng(42)
        self.time = np.arange(3 * self.rate) / self.rate

    def write(self, name, audio):
        path = Path(self.temp.name) / name
        wavfile.write(path, self.rate, np.round(32768 * audio).astype(np.int16))
        return path

    def voice(self, frequency, start=0.60, end=2.35, scale=0.05):
        ramp = np.clip((self.time - start) / 0.055, 0, 1)
        fade = np.clip((end - self.time) / 0.22, 0, 1)
        phase = 2 * np.pi * frequency * self.time
        return scale * ramp * fade * (
            np.sin(phase) + 0.45 * np.sin(2 * phase) + 0.3 * np.sin(3 * phase) + 0.16 * np.sin(5 * phase)
        )

    def test_measures_vowel_at_recorded_pitch(self):
        noise = 0.001 * self.rng.normal(size=len(self.time))
        path = self.write("あ.wav", self.voice(247) + noise)
        row = analyze(path, "あ")
        self.assertEqual((44100, 1, 16), (row["sample_rate_hz"], row["channel_count"], row["bit_depth"]))
        self.assertEqual(0, row["clipped_frames"])
        self.assertEqual("B3", row["closest_note"])
        self.assertAlmostEqual(247, row["median_f0_hz"], delta=1)
        self.assertAlmostEqual(-100, row["cents_from_c4"], delta=7)
        self.assertAlmostEqual(0.61, row["vowel_onset_s"], delta=0.05)
        self.assertGreater(row["stable_end_s"], 2.1)
        self.assertGreater(row["snr_db"], 24)
        self.assertNotIn("pitch_instability", row["flags"])

    def test_does_not_track_louder_low_frequency_background(self):
        phase = 2 * np.pi * 86 * self.time
        rumble = 0.085 * np.sin(phase) + 0.015 * np.sin(2 * phase)
        noise = 0.001 * self.rng.normal(size=len(self.time))
        path = self.write("ろ.wav", self.voice(261, scale=0.035) + rumble + noise)
        row = analyze(path, "ろ")
        self.assertAlmostEqual(261, row["median_f0_hz"], delta=2)
        self.assertAlmostEqual(0.61, row["vowel_onset_s"], delta=0.09)
        self.assertGreater(row["useful_end_s"], 2.20)
        times, f0 = pitch_contour(path, "ろ")
        self.assertEqual(0, np.count_nonzero(f0[times < 0.40]))

    def test_accepts_an_independently_supported_low_voice(self):
        noise = 0.001 * self.rng.normal(size=len(self.time))
        path = self.write("う.wav", self.voice(113) + noise)
        row = analyze(path, "う")
        self.assertAlmostEqual(113, row["median_f0_hz"], delta=2)

    def test_preserves_fricative_and_reports_external_chirp(self):
        noise = 0.001 * self.rng.normal(size=len(self.time))
        sh = signal.sosfilt(signal.butter(4, 2400, btype="highpass", fs=self.rate, output="sos"), self.rng.normal(size=len(self.time)))
        sh *= 0.028 * ((self.time >= 0.43) & (self.time < 0.61))
        chirp = 0.012 * signal.chirp(self.time, f0=2000, f1=5500, t1=3)
        chirp *= (self.time >= 2.62) & (self.time < 2.72)
        path = self.write("さ.wav", self.voice(252) + sh + noise + chirp)
        row = analyze(path, "さ")
        self.assertAlmostEqual(0.43, row["consonant_onset_s"], delta=0.06)
        self.assertGreater(row["vowel_onset_s"] - row["consonant_onset_s"], 0.12)
        self.assertTrue(any(a["kind"] == "possible_chirp" and a["location"] == "after_release" for a in row["artifacts"]))

    def test_breath_has_no_pitch_fields(self):
        noise = 0.001 * self.rng.normal(size=len(self.time))
        breath = signal.sosfilt(signal.butter(2, 4800, fs=self.rate, output="sos"), self.rng.normal(size=len(self.time)))
        breath *= 0.054 * np.maximum(0, np.sin(np.pi * np.clip(self.time - 0.45, 0, 1)))
        row = analyze(self.write("息.wav", breath + noise), "息")
        self.assertTrue(row["is_breath"])
        self.assertIsNone(row["median_f0_hz"])
        self.assertIsNone(row["vowel_onset_s"])
        self.assertGreater(row["useful_end_s"] - row["consonant_onset_s"], 0.6)

    def test_shape_uses_normalized_kana(self):
        for alias, expected in (("じゃ", "palatalized_affricate"), ("ひぇ", "fricative"),
                                ("すぃ", "fricative"), ("うぃ", "approximant"), ("を", "vowel"),
                                ("ん", "moraic_nasal"), ("息", "breath")):
            with self.subTest(alias=alias):
                self.assertEqual(family(alias), expected)


if __name__ == "__main__":
    unittest.main()
