"""Regression tests with labeled sound sources independent of the audit fixtures."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.io import wavfile

from audio_analysis import analyze
from adversarial_audio import evaluate_one, score


class ArtifactRegressionTests(unittest.TestCase):
    def test_clean_vocal_tract_transitions_do_not_trigger_chirp_or_click(self):
        for seed in (18109, 18116):
            with self.subTest(seed=seed):
                row = evaluate_one((seed, "attack-color"))
                findings = [a for a in row["returned_artifacts"]
                            if a["kind"] in ("possible_chirp", "possible_click")]
                self.assertEqual(findings, [])

    def test_speech_harmonic_on_chirp_search_edge_is_not_a_chirp(self):
        rate = 44100
        t = np.arange(2 * rate) / rate
        attack = np.sin(np.clip((t - .4) / .037, 0, 1) * np.pi / 2) ** 2
        release = np.sin(np.clip((1.75 - t) / .12, 0, 1) * np.pi / 2) ** 2
        color_on = np.sin(np.clip((t - .48) / .015, 0, 1) * np.pi / 2) ** 2
        color_off = np.sin(np.clip((.57 - t) / .019, 0, 1) * np.pi / 2) ** 2
        noise = .0005 * np.random.default_rng(2).standard_normal(len(t))
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "edge.wav"
            for f0 in (253, 260):
                with self.subTest(f0=f0):
                    phase = 2 * np.pi * f0 * t
                    harmonics = sum(np.sin(n * phase) / n for n in range(1, 7))
                    vowel = .11 * harmonics * attack * release
                    color = .025 * np.sin(7 * phase) * color_on * color_off
                    wavfile.write(path, rate, (vowel + color + noise).astype(np.float32))
                    artifacts = analyze(path, "あ")["artifacts"]
                    self.assertFalse(any(a["kind"] == "possible_chirp" for a in artifacts))

    def test_short_narrowband_sweep_is_not_reported_as_broadband_click(self):
        row = evaluate_one((18103, "short-chirp"))
        results = score([row])
        self.assertEqual(results["possible_click"]["fp"], 0)
        self.assertEqual(results["possible_chirp"]["tp"], 1)

    def test_short_broadband_click_remains_detectable(self):
        row = evaluate_one((18111, "broad-click"))
        self.assertEqual(score([row])["possible_click"]["tp"], 1)


if __name__ == "__main__":
    unittest.main()
