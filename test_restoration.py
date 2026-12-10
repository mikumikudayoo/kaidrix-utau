import tempfile
from pathlib import Path
import unittest

import numpy as np
from scipy import signal
from scipy.io import wavfile

from audio_analysis import analyze
from restoration import _band_db, restore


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

    def test_peak_mask_preserves_weak_harmonic_beside_noise(self):
        t = self.t
        room = 0.006 * np.sin(2 * np.pi * 128 * t)
        band = signal.butter(4, (1050, 1420), btype="bandpass", fs=self.sr, output="sos")
        noise = signal.sosfilt(band, self.rng.normal(size=len(t)))
        noise *= 0.004 / np.std(noise)
        consonant = 0.035 * self.rng.normal(size=len(t)) * ((t > 0.65) & (t < 0.83))
        envelope = np.clip((t - 0.83) / 0.10, 0, 1) * np.clip((2.13 - t) / 0.40, 0, 1)
        voice = envelope * (
            0.18 * np.sin(2 * np.pi * 247 * t) + 0.08 * np.sin(2 * np.pi * 741 * t)
            + 0.0015 * np.sin(2 * np.pi * 1235 * t)
        )
        self.write(room + noise + consonant + voice)
        metrics = restore(self.source, self.destination, self.timing)
        self.assertIn("stationary noise reduction", metrics["actions"], metrics)
        _, wet = wavfile.read(self.destination)
        center = (t > 1.05) & (t < 1.53)
        fifth_harmonic = np.exp(-2j * np.pi * 1235 * t[center])
        relative = abs(fifth_harmonic @ (wet[center] / 32768)) / abs(fifth_harmonic @ voice[center])
        self.assertGreater(20 * np.log10(relative), -1.55)

    def test_uncertain_stop_burst_before_measured_onset_stays_dry(self):
        burst = 0.045 * np.sin(2 * np.pi * 891 * self.t) * np.exp(-((self.t - 0.55) / 0.0025) ** 2)
        self.write(self.make_voice() + burst)
        row = self.timing | {"phoneme_family": "plosive", "artifacts": [
            {"kind": "possible_handling_or_tap", "start_s": 0.541, "end_s": 0.559},
        ]}
        metrics = restore(self.source, self.destination, row)
        self.assertIn("stationary noise reduction", metrics["actions"], metrics)
        measured_burst = (self.t >= 0.541) & (self.t <= 0.559)
        _, dry = wavfile.read(self.source)
        _, wet = wavfile.read(self.destination)
        np.testing.assert_array_equal(wet[measured_burst], dry[measured_burst])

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


class SubfundamentalRumbleTests(unittest.TestCase):
    """Rumble below the voice that rivals the voice band is removed; the voice is not touched."""

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.source = Path(work.name) / "recorded.wav"
        self.destination = Path(work.name) / "rendered.wav"
        self.sr = 44100
        self.t = np.arange(self.sr * 3) / self.sr
        self.rng = np.random.default_rng(7)
        self.row = {
            "consonant_onset_s": 0.65, "vowel_onset_s": 0.83, "stable_start_s": 0.98, "stable_end_s": 1.68,
            "useful_end_s": 1.94, "release_start_s": 1.68, "speech_end_s": 2.13,
            "noise_windows_s": [[0.08, 0.48], [2.39, 2.87]],
        }

    def voice(self, f0):
        envelope = np.clip((self.t - 0.83) / 0.10, 0, 1) * np.clip((2.13 - self.t) / 0.40, 0, 1)
        harmonics = sum(0.12 / k * np.sin(2 * np.pi * k * f0 * self.t) for k in range(1, 9))
        return envelope * harmonics

    def rumble(self, level_db):
        sos = signal.butter(4, 80, btype="lowpass", fs=self.sr, output="sos")
        noise = signal.sosfiltfilt(sos, self.rng.normal(size=len(self.t)))
        stable = slice(int(0.98 * self.sr), int(1.68 * self.sr))
        target = np.sqrt(np.mean(self.voice(255)[stable] ** 2)) * 10 ** (level_db / 20)
        return noise * target / np.sqrt(np.mean(noise[stable] ** 2))

    def write_source(self, audio):
        wavfile.write(self.source, self.sr, np.round(np.clip(audio, -1, 0.99) * 32768).astype(np.int16))

    def run_restore(self, audio, config=None, **row):
        self.write_source(audio)
        restore_config = {"denoise": False, "level_quiet_samples": False, "attenuate_external_artifacts": False}
        metrics = restore(self.source, self.destination, self.row | row, restore_config | (config or {}))
        _, rendered = wavfile.read(self.destination)
        return metrics, rendered.astype(float) / 32768

    @staticmethod
    def band(x, sr, lo, hi):
        f, p = signal.welch(x, sr, nperseg=8192)
        return 10 * np.log10(np.sum(p[(f >= lo) & (f < hi)]))

    def test_strong_rumble_is_removed_and_voice_band_kept(self):
        audio = self.voice(255) + self.rumble(0.0)
        metrics, out = self.run_restore(audio, median_f0_hz=255.0, minimum_stable_f0_hz=255.0)
        self.assertIn("sub-fundamental rumble high-pass", metrics["actions"], metrics)
        self.assertEqual(metrics["restoration_highpass_hz"], 120.0)
        self.assertGreater(metrics["restoration_subfundamental_db"], -6)
        self.assertLessEqual(abs(metrics["restoration_highpass_voice_change_db"]), 0.05)
        stable = slice(int(0.98 * self.sr), int(1.68 * self.sr))
        x = audio[stable]; y = out[stable]
        self.assertLess(self.band(y, self.sr, 20, 100) - self.band(x, self.sr, 20, 100), -15)
        self.assertAlmostEqual(self.band(y, self.sr, 200, 8000), self.band(x, self.sr, 200, 8000), delta=0.15)

    def test_weak_rumble_is_left_alone(self):
        metrics, _ = self.run_restore(self.voice(255) + self.rumble(-30.0), median_f0_hz=255.0, minimum_stable_f0_hz=255.0)
        self.assertNotIn("sub-fundamental rumble high-pass", metrics["actions"])
        self.assertIsNone(metrics["restoration_highpass_hz"])
        self.assertLess(metrics["restoration_subfundamental_db"], -6)

    def test_low_voice_is_never_highpassed(self):
        # A 150 Hz voice has harmonics too close to the cutoff; the filter must not run.
        metrics, _ = self.run_restore(self.voice(150) + self.rumble(0.0), median_f0_hz=150.0, minimum_stable_f0_hz=150.0)
        self.assertNotIn("sub-fundamental rumble high-pass", metrics["actions"])

    def test_breath_is_untouched(self):
        metrics, _ = self.run_restore(
            self.voice(255) + self.rumble(0.0),
            median_f0_hz=255.0,
            minimum_stable_f0_hz=255.0,
            is_breath=True,
        )
        self.assertNotIn("sub-fundamental rumble high-pass", metrics["actions"])

    def test_accepted_filter_leaves_prevoicing_and_low_pitch_tail_dry(self):
        prevoicing = np.sin(2 * np.pi * 110 * self.t) * ((self.t >= 0.65) & (self.t < 0.83)) * 0.025
        low_tail = np.sin(2 * np.pi * 150 * self.t) * ((self.t >= 1.72) & (self.t < 2.13)) * 0.035
        audio = self.voice(255) + self.rumble(0.0) + prevoicing + low_tail
        pitch = {"median_f0_hz": 255.0, "minimum_stable_f0_hz": 255.0}
        stable = (self.t >= 0.98) & (self.t < 1.68)
        expanded_timing = {
            "stable_start_s": 0.85,
            "stable_end_s": 2.05,
            "timing_overrides": {
                "stable_start_s": {"measured": 0.98, "override": 0.85},
                "stable_end_s": {"measured": 1.68, "override": 2.05},
            },
        }
        for timing in ({}, expanded_timing):
            with self.subTest(overrides=bool(timing)):
                metrics, out = self.run_restore(audio, **pitch, **timing)
                self.assertIn("sub-fundamental rumble high-pass", metrics["actions"], metrics)
                _, dry = self.run_restore(audio, config={"subfundamental_highpass": False}, **pitch, **timing)
                np.testing.assert_array_equal(out[~stable], dry[~stable])
                self.assertLess(self.band(out[stable], self.sr, 20, 100) - self.band(dry[stable], self.sr, 20, 100), -15)

    def test_lower_pitch_inside_stable_vowel_disables_filter_despite_high_median(self):
        # Switch from the 255 Hz vowel to a lower pitch briefly without ending
        # the vowel. Include strong second and higher harmonics in both pitches.
        edge = 0.02
        mix = np.clip((self.t - 1.05) / edge, 0, 1) * np.clip((1.30 - self.t) / edge, 0, 1)
        audio = self.voice(255) * (1 - mix) + self.voice(165) * mix + self.rumble(0.0)
        self.write_source(audio)
        row = analyze(self.source, "お")
        self.assertGreater(row["median_f0_hz"], 240)
        self.assertLess(row["minimum_stable_f0_hz"], 180)
        metrics, _ = self.run_restore(audio, **row)
        self.assertNotIn("sub-fundamental rumble high-pass", metrics["actions"])

    def test_band_uses_power_decibels(self):
        tone = self.voice(255)
        self.assertAlmostEqual(
            _band_db(2 * tone, self.sr, 200, 8000) - _band_db(tone, self.sr, 200, 8000),
            20 * np.log10(2),
        )


if __name__ == "__main__":
    unittest.main()
