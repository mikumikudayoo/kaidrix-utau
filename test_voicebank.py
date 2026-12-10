import math
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from voicebank import CORE, EXTENDED, build_voicebank, make_oto, normalize_alias, validate_voicebank


def wav_fixture(directory: Path, name: str, seconds: float = 1.0) -> None:
    frames = int(44100 * seconds)
    with wave.open(str(directory / name), "wb") as wav:
        wav.setparams((1, 2, 44100, frames, "NONE", "not compressed"))
        wav.writeframes(bytes(2 * frames))


def sample(filename: str, alias: str, onset: float = 0.28, vowel: float = 0.41) -> dict:
    return {
        "filename": filename, "alias": alias, "status": "PASS", "duration_s": 1.0,
        "consonant_onset_s": onset, "vowel_onset_s": vowel,
        "stable_start_s": vowel + 0.035, "stable_end_s": 0.75, "useful_end_s": 0.83,
    }


class VoicebankTests(unittest.TestCase):
    def test_alias_normalization_and_timing_gestures(self):
        self.assertEqual(normalize_alias("は\u309a"), "ぱ")
        self.assertEqual(normalize_alias("シャ"), "しゃ")
        self.assertEqual(normalize_alias("shi"), "し")
        self.assertEqual(normalize_alias("swi"), "すぃ")
        self.assertEqual(normalize_alias("thi"), "てぃ")
        # Ambiguous across Kunrei/IME and romaji UTAU lists: never guessed.
        for ambiguous in ("si", "zi", "ti", "tu", "di", "du", "tyu", "dyu"):
            self.assertEqual(normalize_alias(ambiguous), ambiguous)
        vowel = make_oto(sample("あ.wav", "あ", onset=0.28, vowel=0.28))
        plosive = make_oto(sample("か.wav", "か"))
        palatalized = make_oto(sample("きゃ.wav", "きゃ"))
        self.assertGreater(plosive.preutterance_ms, vowel.preutterance_ms)
        self.assertGreater(palatalized.consonant_ms, plosive.consonant_ms)
        self.assertLess(plosive.offset_ms, 280)
        self.assertAlmostEqual(plosive.offset_ms - plosive.cutoff_ms, 830, places=2)
        self.assertLess(plosive.overlap_ms, plosive.preutterance_ms)

    def test_build_validation_and_equivalence(self):
        with tempfile.TemporaryDirectory() as folder:
            bank = Path(folder)
            rows = [
                sample("じ.wav", "し\u3099"),
                sample("ず.wav", "ず"),
                sample("でぃ.wav", "でぃ"),
                sample("い.wav", "い", vowel=0.28),
                sample("take.wav", "い", vowel=0.31) | {"status": "REVIEW"},
                sample("息.wav", "息") | {"is_breath": True, "vowel_onset_s": None},
            ]
            for row in rows:
                wav_fixture(bank, row["filename"])
            result = build_voicebank(bank, rows)
            aliases = validate_voicebank(bank)["aliases"]
            self.assertEqual(aliases["ぢ"], "じ.wav")
            self.assertEqual(aliases["づ"], "ず.wav")
            for ambiguous in ("di", "du", "ti", "tu", "si", "zi", "tyu", "dyu"):
                self.assertNotIn(ambiguous, aliases)
            self.assertEqual(aliases["dhi"], "でぃ.wav")
            self.assertEqual(aliases["br"], "息.wav")
            self.assertEqual(aliases["い_alt2"], "take.wav")
            self.assertEqual(result["coverage"]["equivalent_aliases"], {"ぢ": "じ", "づ": "ず"})
            self.assertEqual(len(result["coverage"]["alias_conflicts"]), 1)

    def test_ambiguous_source_labels_keep_their_wavs_under_review_aliases(self):
        with tempfile.TemporaryDirectory() as folder:
            bank = Path(folder)
            labels = ("ti", "ZI", "\uff44\uff49", "review_ti", "\u3066\u3043")
            rows = [sample(f"{label}.wav", label) for label in labels]
            for row in rows:
                wav_fixture(bank, row["filename"])
            original = {path.name: path.read_bytes() for path in bank.glob("*.wav")}
            result = build_voicebank(bank, rows)

            aliases = validate_voicebank(bank)["aliases"]
            self.assertEqual(aliases["review_ti"], "review_ti.wav")
            review_aliases = {"review_ti_alt2": "ti.wav", "review_zi": "ZI.wav", "review_di": "\uff44\uff49.wav"}
            for alias, filename in review_aliases.items():
                self.assertEqual(aliases[alias], filename)
                self.assertEqual(result["aliases"][alias]["kind"], "review")
            for label in labels[:3]:
                self.assertNotIn(label, aliases)
                self.assertIn(f"{label}.wav", result["coverage"]["unmapped_recordings"])
            self.assertEqual(aliases["thi"], "\u3066\u3043.wav")
            self.assertEqual({path.name: path.read_bytes() for path in bank.glob("*.wav")}, original)

    def test_signed_cutoff_and_overlap_and_corrupt_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            bank = Path(folder)
            wav_fixture(bank, "あ.wav")
            build_voicebank(bank, [sample("あ.wav", "あ", vowel=0.28)])
            oto_path = bank / "oto.ini"
            # Positive cutoff is measured backward from the duration. A
            # negative overlap is legal and leaves this fixture's timing valid.
            oto_path.write_text("あ.wav=あ,200,110,200,80,-25\n", encoding="utf-8")
            self.assertEqual(validate_voicebank(bank)["oto_count"], 1)
            oto_path.write_text("あ.wav=あ,200,110,-100,80,25\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cutoff falls before"):
                validate_voicebank(bank)
            oto_path.write_text("別.wav=あ,200,110,-500,80,25\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid alias, WAV reference"):
                validate_voicebank(bank)


    def test_compatibility_forms_resolve_to_known_aliases(self):
        cases = {
            "ｶﾞ": "が", "ｷｬ": "きゃ", "ｳﾞｧ": "ゔぁ", "ＫＡ": "か", "Ｓｈｉ": "し",
            "か\u309b": "が", "は\u309c": "ぱ", "ﾌﾞﾚｽ": "ぶれす", "Ｂｒ": "息",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(expected, normalize_alias(raw))
        # Unknown labels are not folded, so the bank keeps the recorded spelling.
        self.assertEqual("ﾃｽﾄ", normalize_alias("ﾃｽﾄ"))

    def test_generated_timings_always_satisfy_openutau_and_project_bounds(self):
        # Seeded property check over random, partly missing and out-of-order landmarks.
        rng = np.random.default_rng(2024)
        aliases = [*CORE, *EXTENDED, "息"]
        keys = ("consonant_onset_s", "vowel_onset_s", "stable_start_s", "stable_end_s", "useful_end_s")
        for case in range(3000):
            duration = float(rng.uniform(0.05, 5))
            points = np.sort(rng.uniform(0, duration, len(keys)))
            order = rng.permutation(len(keys)) if rng.random() < 0.2 else range(len(keys))
            row = {"alias": aliases[rng.integers(len(aliases))], "duration_s": duration}
            for key, index in zip(keys, order):
                row[key] = None if rng.random() < 0.1 else float(points[index])
            row["breath"] = row["alias"] == "息"
            oto = make_oto(row)
            total = 1000 * duration
            right = oto.offset_ms - oto.cutoff_ms
            with self.subTest(case=case, row=row):
                self.assertTrue(all(math.isfinite(v) for v in oto.values()))
                # VoicebankErrorChecker at build/0.1.539
                self.assertGreaterEqual(oto.offset_ms, 0)
                self.assertGreaterEqual(oto.preutterance_ms, 0)
                self.assertGreaterEqual(oto.consonant_ms, 0)
                self.assertLessEqual(right, total + 0.001)
                self.assertGreater(right, oto.offset_ms + oto.consonant_ms)
                self.assertGreaterEqual(right + 0.001, oto.offset_ms + max(oto.preutterance_ms, oto.overlap_ms))
                # This project's stricter attack bounds
                self.assertLessEqual(oto.overlap_ms, oto.preutterance_ms + 0.001)
                self.assertLessEqual(oto.preutterance_ms, oto.consonant_ms + 0.001)


if __name__ == "__main__":
    unittest.main()
