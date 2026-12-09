"""End-to-end build, classification, cache and failure-recovery checks on synthetic WAVs."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import wave

import numpy as np

from pipeline import DEFAULT_CONFIG, build, classify
from reports import report
from seal import seal
import synthetic_voice as sv
from synthesis import FRQ_HEADER, HOP, frequency_path, pitched_wavs, read_oto


CONFIG = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))


def row(**values):
    base = {"breath": False, "flags": [], "artifacts": [], "restoration_applied": False,
            "median_f0_hz": 247.0, "consonant_onset_s": 0.6, "useful_end_s": 2.2}
    return base | values


class ClassificationTests(unittest.TestCase):
    def test_stable_pitch_away_from_c4_is_not_a_reason(self):
        for cents in (-100, -300, 80):
            with self.subTest(cents=cents):
                status, reasons = classify(row(cents_from_c4=cents, pitch_p90_p10_cents=20), CONFIG, {})
                self.assertEqual(("PASS", []), (status, reasons))

    def test_geminate_closure_is_never_an_automatic_retake(self):
        status, _ = classify(row(median_f0_hz=None, peak_dbfs=-70, phoneme_family="geminate"), CONFIG, {})
        self.assertNotEqual("RETAKE", status)

    def test_silent_vowel_is_still_a_retake(self):
        status, _ = classify(row(median_f0_hz=None, peak_dbfs=-70, phoneme_family="vowel"), CONFIG, {})
        self.assertEqual("RETAKE", status)

    def test_offset_removed_by_restoration_is_not_reported(self):
        flagged = row(flags=["dc_offset"], restoration_applied=True)
        self.assertEqual("REVIEW", classify(flagged, CONFIG, {})[0])
        self.assertEqual(("RESTORED", []), classify(flagged | {"restoration_dc_removed": 0.004}, CONFIG, {}))

    def test_tap_just_before_stop_onset_is_reviewed(self):
        tap = {"kind": "possible_handling_or_tap", "start_s": 0.50, "end_s": 0.53}
        status, reasons = classify(row(phoneme_family="plosive", artifacts=[tap]), CONFIG, {})
        self.assertEqual("REVIEW", status)
        self.assertIn("burst", " ".join(reasons))
        # The same event before a vowel stays informational.
        self.assertEqual("PASS", classify(row(phoneme_family="vowel", artifacts=[tap]), CONFIG, {})[0])

    def test_analysis_error_is_reviewed_with_its_cause(self):
        status, reasons = classify(row(analysis_error="ValueError: Empty recording"), CONFIG, {})
        self.assertEqual("REVIEW", status)
        self.assertIn("Empty recording", reasons[0])


def empty_wav(path):
    with wave.open(str(path), "wb") as handle:
        handle.setparams((1, 2, sv.RATE, 0, "NONE", "not compressed"))


class BuildTests(unittest.TestCase):
    """Runs the real pipeline on six synthetic takes, one of them unreadable."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        base = Path(cls.temp.name)
        cls.source = base / "source"
        cls.source.mkdir()
        rng = np.random.default_rng(20)
        t = sv.timeline(3.0)
        floor = 0.0008 * rng.standard_normal(len(t))
        sv.write(cls.source / "あ.wav", sv.take(3.0, 247, rng) + floor)           # B3, the first sample
        sv.write(cls.source / "い.wav", sv.take(3.0, 262, rng, "i") + floor)      # C4
        sv.write(cls.source / "う.wav", sv.take(3.0, 250, rng, "u") + sv.fan(len(t), rng, 0.002))
        sv.write(cls.source / "お.wav", sv.take(3.0, 250, rng, "o") + floor + sv.click(t, 1.4))
        sv.write(cls.source / "っ.wav", 0.4 * floor)
        empty_wav(cls.source / "え.wav")
        cls.config = base / "config.json"
        shutil.copyfile(DEFAULT_CONFIG, cls.config)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def run_build(self, root):
        build(argparse.Namespace(source=self.source, root=root, inventory=None, config=self.config,
                                 jobs=2, skip_plots=True))
        rows = json.loads((root / "deliverables" / "sample-analysis.json").read_text(encoding="utf-8"))
        return {r["filename"]: r for r in rows}

    def test_build_recovers_from_unreadable_take_and_is_deterministic(self):
        first_root = Path(self.temp.name) / "first"
        rows = self.run_build(first_root)
        self.assertEqual("REVIEW", rows["え.wav"]["status"])
        self.assertFalse(rows["え.wav"]["included"])
        self.assertIn("Empty recording", rows["え.wav"]["analysis_error"])
        bank = first_root / "deliverables" / "Kaidrix"
        self.assertFalse((bank / "え.wav").exists())
        # A stable B3 or C4 take is not a retake or a review.
        self.assertIn(rows["あ.wav"]["status"], {"PASS", "RESTORED"})
        self.assertEqual("B3", rows["あ.wav"]["closest_note"])
        self.assertIn(rows["い.wav"]["status"], {"PASS", "RESTORED"})
        self.assertEqual("REVIEW", rows["お.wav"]["status"])
        self.assertTrue(any("click" in reason for reason in rows["お.wav"]["reasons"]))
        self.assertNotEqual("RETAKE", rows["っ.wav"]["status"])
        # The source WAV bytes are untouched in the original archive.
        for item in json.loads((first_root / "originals-manifest.json").read_text(encoding="utf-8"))["files"]:
            self.assertEqual((self.source / item["source_filename"]).read_bytes(),
                             (first_root / item["original"]).read_bytes())

        report(first_root)
        quality = (first_root / "deliverables" / "quality-report.md").read_text(encoding="utf-8")
        self.assertIn("Analysis failed for 1 recordings", quality)

        second_root = Path(self.temp.name) / "second"
        self.run_build(second_root)
        summaries = [json.loads((r / "deliverables" / "build-summary.json").read_text(encoding="utf-8"))
                     for r in (first_root, second_root)]
        self.assertEqual(summaries[0]["archive_sha256"], summaries[1]["archive_sha256"])
        for name in ("oto.ini", "あ.wav", "う.wav"):
            self.assertEqual((bank / name).read_bytes(),
                             (second_root / "deliverables" / "Kaidrix" / name).read_bytes(), name)

    def test_cache_is_reused_and_a_corrupt_entry_is_recomputed(self):
        root = Path(self.temp.name) / "cache-check"
        before = self.run_build(root)
        entries = sorted((root / "cache" / "audio").glob("*/analysis.json"))
        self.assertEqual(5, len(entries))  # the failed take is not cached
        stamps = {path: path.stat().st_mtime_ns for path in entries}
        self.run_build(root)
        self.assertEqual(stamps, {path: path.stat().st_mtime_ns for path in entries})

        entries[0].write_text("{ torn", encoding="utf-8")
        processed = next(p for p in entries[1].parent.iterdir() if p.suffix == ".wav")
        processed.write_bytes(processed.read_bytes()[:-2])
        after = self.run_build(root)
        json.loads(entries[0].read_text(encoding="utf-8"))
        for name, measured in before.items():
            self.assertEqual(measured.get("status"), after[name].get("status"), name)
            self.assertEqual(measured.get("processed_sha256"), after[name].get("processed_sha256"), name)

    def test_seal_accepts_frequency_files_for_pitched_wavs_only(self):
        root = Path(self.temp.name) / "seal"
        self.run_build(root)
        bank = root / "deliverables" / "Kaidrix"
        pitched = pitched_wavs(read_oto(bank))
        self.assertNotIn(bank / "っ.wav", {p.resolve() for p in pitched} | pitched)
        frame = np.array([[247.0, 100.0]], dtype="<f8").tobytes()
        for wav in pitched:
            frequency_path(wav).write_bytes(FRQ_HEADER.pack(b"FREQ0003", HOP, 247.0, bytes(16), 1) + frame)
        seal(root)  # previously failed whenever っ.wav was present
        extra = frequency_path(bank / "っ.wav")
        extra.write_bytes(FRQ_HEADER.pack(b"FREQ0003", HOP, 247.0, bytes(16), 1) + frame)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            seal(root)


if __name__ == "__main__":
    unittest.main()
