"""Offline regression checks for pitch, CV landmarks and breath handling."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import signal
from scipy.io import wavfile

from audio_analysis import CLICK_EXCESS_DB, _extract, _mono, _sustained_mask, analyze, AnalysisConfig, family, pitch_contour, read_audio
import synthetic_voice as sv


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



class SustainedVowelArtifactTests(unittest.TestCase):
    """Artifacts over a voiced vowel were previously excluded by the voiced-frame gates."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.t = sv.timeline(3.0)

    def analyze(self, audio, alias="あ"):
        return analyze(sv.write(Path(self.temp.name) / "take.wav", audio), alias)

    def within(self, row, kind):
        return [a for a in row["artifacts"] if a["kind"] == kind and a["location"] == "within_speech"]

    def test_click_inside_vowel_is_reported(self):
        rng = np.random.default_rng(3)
        audio = sv.take(3.0, 247, rng) + 0.0008 * rng.standard_normal(len(self.t)) + sv.click(self.t, 1.4)
        row = self.analyze(audio)
        clicks = self.within(row, "possible_click")
        self.assertTrue(clicks, row["artifacts"])
        self.assertTrue(any(c["start_s"] <= 1.4 <= c["end_s"] for c in clicks))

    def test_fast_chirps_over_vowel_are_reported(self):
        rng = np.random.default_rng(4)
        audio = sv.take(3.0, 247, rng) + 0.0008 * rng.standard_normal(len(self.t))
        row = self.analyze(audio + sv.bird_chirps(self.t, (1.30, 1.40, 1.50)))
        self.assertTrue(self.within(row, "possible_chirp"), row["artifacts"])

    def test_no_sustained_artifacts_on_clean_vibrato_drift_and_fades(self):
        # Property over seeded variations: pitch 200 to 300 Hz, all five vowels,
        # vibrato up to 40 cents, end sag up to 150 cents, drift up to 250 cents,
        # fades of 0.1 to 0.7 s, and fan noise.
        for seed in range(10):
            with self.subTest(seed=seed):
                rng = np.random.default_rng(500 + seed)
                f0 = rng.uniform(200, 300)
                depth, rate, sag = rng.uniform(0, 40), rng.uniform(4, 6.5), rng.uniform(-150, 0)
                drift = rng.uniform(-250, 250) if seed % 3 == 0 else 0.0

                def cents(t, depth=depth, rate=rate, sag=sag, drift=drift):
                    return depth * np.sin(2 * np.pi * rate * t) + sag * np.clip((t - 1.1) / 0.5, 0, 1) + drift * t / 1.6

                kind = "aiueo"[seed % 5]
                audio = sv.take(3.0, f0, rng, kind, fall=rng.uniform(0.1, 0.7), cents=cents, peak=rng.uniform(0.03, 0.5))
                audio += sv.fan(len(self.t), rng, rng.uniform(0.0003, 0.003))
                row = self.analyze(audio)
                self.assertEqual([], [a for a in row["artifacts"] if a["location"] == "within_speech"])

    def test_click_threshold_margin_on_clean_vowels(self):
        # The 12 dB click threshold should sit well above natural phonation.
        worst = 0.0
        for seed in range(4):
            rng = np.random.default_rng(900 + seed)
            path = sv.write(Path(self.temp.name) / "margin.wav", sv.take(3.0, 230 + 15 * seed, rng, "aiue"[seed]))
            row = analyze(path, "あ")
            rate, data, _ = read_audio(path)
            features = _extract(_mono(data), rate, AnalysisConfig())
            mask = _sustained_mask(features["times"], row)
            worst = max(worst, float(np.max(features["click_excess"][mask])))
        self.assertLess(worst, CLICK_EXCESS_DB / 2)


class InvarianceTests(unittest.TestCase):
    """Landmarks must not depend on recording gain, leading silence, or repetition."""

    keys = ("consonant_onset_s", "vowel_onset_s", "stable_start_s", "stable_end_s", "useful_end_s", "speech_end_s")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def measure(self, audio, alias, name="x.wav"):
        return analyze(sv.write(Path(self.temp.name) / name, audio), alias)

    def fricative_take(self, rng):
        t = sv.timeline(3.0)
        hiss = signal.sosfilt(signal.butter(4, 3500, btype="highpass", fs=sv.RATE, output="sos"), rng.standard_normal(len(t)))
        audio = sv.take(3.0, 250, rng, start=0.72) + 0.03 * hiss * sv.envelope(t, 0.53, 0.73, 0.03, 0.03)
        return audio + sv.fan(len(t), rng, 0.0007)

    def test_gain_does_not_move_landmarks_or_pitch(self):
        audio = self.fricative_take(np.random.default_rng(11))
        base = self.measure(audio, "さ")
        for gain in (0.25, 4.0):
            with self.subTest(gain=gain):
                row = self.measure(gain * audio, "さ", f"g{gain}.wav")
                for key in self.keys:
                    self.assertAlmostEqual(base[key], row[key], delta=0.0101)
                self.assertAlmostEqual(base["median_f0_hz"], row["median_f0_hz"], delta=0.5)

    def test_leading_silence_shifts_landmarks_exactly(self):
        rng = np.random.default_rng(12)
        audio = self.fricative_take(rng)
        shifted = np.r_[0.0007 * rng.standard_normal(round(0.3 * sv.RATE)), audio]
        base, row = self.measure(audio, "さ"), self.measure(shifted, "さ", "s.wav")
        for key in self.keys:
            self.assertAlmostEqual(base[key] + 0.3, row[key], delta=0.0101)

    def test_analysis_is_deterministic(self):
        audio = self.fricative_take(np.random.default_rng(13))
        self.assertEqual(self.measure(audio, "さ"), self.measure(audio, "さ", "again.wav"))


if __name__ == "__main__":
    unittest.main()
