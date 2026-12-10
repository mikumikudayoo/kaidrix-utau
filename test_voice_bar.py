"""Voiced obstruents: the vowel landmark must follow the voice bar, not start on it.

Prevoiced /g d b/ and voiced /z dz/ have periodic energy below the vowel for
80-170 ms. A pitch tracker marks it voiced, so the vowel onset (and with it the
oto preutterance) used to land on the consonant: the note then started with
the consonant and the vowel arrived 150+ ms late, or not at all on short notes.
"""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import signal

from audio_analysis import _voice_bar_release, analyze
from fixture_matrix import build
import synthetic_voice as sv
from voicebank import make_oto

VOWEL_AT = 0.72


class VoiceBarTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "fixture.wav"
        self.rng = np.random.default_rng(1729)
        self.time = sv.timeline(2.4)

    def fixture(self, kind, bar_s, frication=False, bar_peak=0.03, bar_cutoff=400, bar_order=4):
        # A release opens the tract in about 10 ms; a sung vowel attack without
        # a consonant (bar_s == 0) keeps the slower 50 ms rise of sv.take.
        rise = 0.012 if bar_s else 0.05
        audio = sv.place(2.4, VOWEL_AT, sv.vowel(2.1 - VOWEL_AT, 252, self.rng, kind, peak=0.12))
        audio *= sv.envelope(self.time, VOWEL_AT, 2.1, rise, 0.25)
        audio += sv.fan(len(self.time), self.rng, 0.0015)
        if bar_s:
            start = VOWEL_AT - bar_s
            bar = sv.place(2.4, start, sv.voice_bar(bar_s + 0.01, 252, self.rng, bar_peak, bar_cutoff, bar_order))
            audio += bar * sv.envelope(self.time, start, VOWEL_AT + 0.01, 0.012, 0.012)
            if frication:
                band = signal.butter(4, (3800, 9000), fs=sv.RATE, btype="bandpass", output="sos")
                hiss = signal.sosfilt(band, self.rng.standard_normal(len(self.time)))
                audio += 0.004 * hiss / np.std(hiss) * sv.envelope(self.time, start, VOWEL_AT + 0.005, 0.015, 0.02)
        return sv.write(self.path, audio)

    def test_long_voiced_z_puts_the_vowel_after_the_frication(self):
        for alias, kind, bar in (("ざ", "a", 0.165), ("ぞ", "o", 0.170), ("ず", "u", 0.150)):
            with self.subTest(alias=alias):
                row = analyze(self.fixture(kind, bar, frication=True), alias)
                self.assertAlmostEqual(row["vowel_onset_s"], VOWEL_AT, delta=0.035)
                self.assertLess(row["consonant_onset_s"], VOWEL_AT - bar + 0.03)
                oto = make_oto({**row, "alias": alias})
                # The consonant precedes the beat instead of starting on it.
                self.assertGreater(oto.preutterance_ms, 1000 * bar)

    def test_voiced_fricative_family_puts_the_vowel_after_the_voice_bar(self):
        quiet_bar = self.fixture("a", 0.15, frication=True)
        row = analyze(quiet_bar, "ゔぁ")
        self.assertAlmostEqual(row["vowel_onset_s"], VOWEL_AT, delta=0.035)
        # The matrix fixture's voice bar is only about 4 dB below the vowel.
        # Its midband rise must mark the release even when the level test cannot.
        _, audio, consonant, vowel = build("voiced-fricative-long", 250)
        row = analyze(sv.write(self.path, audio), "ゔぁ")
        self.assertEqual(row["phoneme_family"], "fricative")
        self.assertAlmostEqual(row["vowel_onset_s"], vowel, delta=0.035)
        self.assertLess(row["consonant_onset_s"], consonant + 0.03)

    def test_prevoiced_stop_with_back_vowel(self):
        # Voice-band levels (dB, 10 ms frames) of a prevoiced /do/: an 80 ms bar
        # about 9 dB under the vowel, then the release. A back vowel is weak in
        # 650-3500 Hz, so the midband test cannot separate bar from vowel;
        # the overall level step must.
        db = np.array([-36, -33, -32, -31, -30, -31, -30, -30, -28, -23, -20, -19, -19, -19] + [-20] * 30, float)
        voiced = np.ones(len(db), bool)
        self.assertEqual(_voice_bar_release(db, voiced, 0, -22.3, 30, 0.01), 9)
        # Without a sustained bar (an ordinary 20 ms attack) nothing moves.
        attack = np.array([-33, -27, -21] + [-20] * 40, float)
        self.assertEqual(_voice_bar_release(attack, np.ones(len(attack), bool), 0, -22.0, 30, 0.01), 0)

    def test_voice_bar_and_plateau_duration_follow_frame_spacing(self):
        for hop, bar_frames, plateau_frames in ((0.005, 8, 6), (0.010, 4, 3), (0.020, 2, 2)):
            for bar, plateau, expected in (
                (bar_frames - 1, plateau_frames, 0),
                (bar_frames, plateau_frames - 1, 0),
                (bar_frames, plateau_frames, bar_frames),
            ):
                with self.subTest(hop=hop, bar=bar, plateau=plateau):
                    db = np.array([-35] * bar + [-20] * plateau + [-35] * 4)
                    voiced = np.ones(len(db), dtype=bool)
                    self.assertEqual(_voice_bar_release(db, voiced, 0, -20, len(db), hop), expected)

    def test_plain_vowel_attack_is_not_moved(self):
        for alias in ("ご", "ざ"):
            with self.subTest(alias=alias):
                row = analyze(self.fixture("o" if alias == "ご" else "a", 0), alias)
                self.assertAlmostEqual(row["vowel_onset_s"], VOWEL_AT, delta=0.03)

    def test_short_bar_is_left_to_the_existing_onset_search(self):
        # A 25 ms bar is within an ordinary attack; it must not create a late landmark.
        row = analyze(self.fixture("a", 0.025), "が")
        self.assertLessEqual(row["vowel_onset_s"], VOWEL_AT + 0.02)


if __name__ == "__main__":
    unittest.main()
