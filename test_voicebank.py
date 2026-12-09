from pathlib import Path
import tempfile
import unittest
import wave

from voicebank import build_voicebank, make_oto, normalize_alias, validate_voicebank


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
        self.assertEqual(normalize_alias("si"), "すぃ")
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
            self.assertEqual(aliases["di"], "じ.wav")
            self.assertEqual(aliases["dhi"], "でぃ.wav")
            self.assertEqual(aliases["br"], "息.wav")
            self.assertEqual(aliases["い_alt2"], "take.wav")
            self.assertEqual(result["coverage"]["equivalent_aliases"], {"ぢ": "じ", "づ": "ず"})
            self.assertEqual(len(result["coverage"]["alias_conflicts"]), 1)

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


if __name__ == "__main__":
    unittest.main()
