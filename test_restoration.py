import tempfile
from pathlib import Path
import unittest

import numpy as np
from scipy.io import wavfile

from restoration import restore


class RestorationTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.source = Path(work.name) / "recorded.wav"
        self.destination = Path(work.name) / "rendered.wav"
        self.sr = 44100
        self.t = np.arange(self.sr * 3) / self.sr
        self.rng = np.random.default_rng(41)
        self.timing = {
            "consonant_onset_s": 0.65,
            "vowel_onset_s": 0.83,
            "stable_start_s": 0.98,
            "stable_end_s": 1.68,
            "useful_end_s": 1.94,
            "release_start_s": 1.68,
            "speech_end_s": 2.13,
            "noise_windows_s": [[0.08, 0.48], [2.39, 2.87]],
        }

    def make_voice(self):
        t = self.t
        room = 0.007 * np.sin(2 * np.pi * 128 * t) + 0.002 * self.rng.normal(size=len(t))
        consonant = 0.035 * self.rng.normal(size=len(t)) * ((t > 0.65) & (t < 0.83))
        envelope = np.clip((t - 0.83) / 0.10, 0, 1) * np.clip((2.13 - t) / 0.40, 0, 1)
        voice = 0.18 * np.sin(2 * np.pi * 247 * t) + 0.08 * np.sin(2 * np.pi * 741 * t)
        return room + consonant + envelope * voice

    def write(self, voice):
        wavfile.write(self.source, self.sr, np.round(voice * 32768).astype(np.int16))

    def test_stationary_noise_reduction_keeps_articulation(self):
        self.write(self.make_voice())
        metrics = restore(self.source, self.destination, self.timing)
        self.assertIn("stationary noise reduction", metrics["actions"], metrics)
        self.assertGreater(metrics["restoration_snr_after_db"] - metrics["restoration_snr_before_db"], 1.2)
        sr, original = wavfile.read(self.source)
        rate, rendered = wavfile.read(self.destination)
        self.assertEqual((rate, len(rendered)), (sr, len(original)))
        protected = (self.t > 0.65) & (self.t < 0.91)
        protected |= (self.t >= 1.68) & (self.t <= 2.13)
        np.testing.assert_array_equal(original[protected], rendered[protected])

    def test_low_frequency_fallback(self):
        variable = 0.009 * np.sin(2 * np.pi * 64 * self.t)
        variable *= 1.2 + 0.76 * np.sin(2 * np.pi * 8 * self.t)
        noise = 0.002 * self.rng.normal(size=len(self.t))
        envelope = np.clip((self.t - 0.83) / 0.10, 0, 1) * np.clip((2.13 - self.t) / 0.4, 0, 1)
        voice = 0.21 * np.sin(2 * np.pi * 247 * self.t) * envelope
        self.write(variable + noise + voice)
        metrics = restore(self.source, self.destination, self.timing | {"median_f0_hz": 247.0})
        self.assertIn("low-frequency noise reduction", metrics["actions"], metrics)
        self.assertLess(metrics["restoration_profile_low_band_hz"], 100)

    def test_breath_preserves_original_bytes(self):
        self.write(self.make_voice())
        metrics = restore(self.source, self.destination, self.timing | {"is_breath": True})
        self.assertFalse(metrics["applied"])
        self.assertEqual(self.source.read_bytes(), self.destination.read_bytes())

    def test_only_external_transient_is_attenuated(self):
        t = self.t
        noise = self.make_voice()
        for center in (0.24, 0.72):
            noise += 0.38 * np.exp(-((t - center) / 0.002) ** 2)
        self.write(noise)
        row = self.timing | {"artifacts": [
            {"kind": "possible_handling_or_tap", "start_s": 0.225, "end_s": 0.255},
            {"kind": "possible_handling_or_tap", "start_s": 0.705, "end_s": 0.735},
        ]}
        metrics = restore(self.source, self.destination, row, {"denoise": False})
        self.assertEqual(len(metrics["restoration_artifacts_attenuated"]), 1)
        _, original = wavfile.read(self.source)
        _, rendered = wavfile.read(self.destination)
        self.assertLess(max(rendered[(t > 0.23) & (t < 0.25)]), max(original[(t > 0.23) & (t < 0.25)]) / 2)
        np.testing.assert_array_equal(original[t > 0.65], rendered[t > 0.65])

    def test_original_is_never_an_output(self):
        self.write(self.make_voice())
        with self.assertRaises(ValueError):
            restore(self.source, self.source, self.timing)


if __name__ == "__main__":
    unittest.main()
