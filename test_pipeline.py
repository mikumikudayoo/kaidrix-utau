"""End-to-end build, classification, cache and failure-recovery checks on synthetic WAVs."""

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
import wave

import numpy as np

from pipeline import ConfigurationError, DEFAULT_CONFIG, build, classify, load_private_overrides
from reports import report
from seal import seal
import synthetic_voice as sv
from synthesis import FRQ_HEADER, HOP, frequency_amplitude, frequency_path, pitched_wavs, read_audio, read_oto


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
        self.assertIn("Analysis failed for 1 and those takes are excluded", quality)
        self.assertIn("え.wav | REVIEW | Excluded", quality)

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

    def test_changed_wav_contents_at_same_path_invalidate_build_cache(self):
        base = Path(self.temp.name) / "replacement-cache"
        source = base / "source"
        source.mkdir(parents=True)
        take = source / "あ.wav"
        root = base / "private"
        args = argparse.Namespace(source=source, root=root, inventory=None, config=self.config,
                                  jobs=1, skip_plots=True)
        sv.write(take, sv.take(2.7, 247, np.random.default_rng(7)))
        initial_stat = take.stat()
        build(args)
        measurements = root / "deliverables" / "sample-analysis.json"
        before, = json.loads(measurements.read_text(encoding="utf-8"))

        sv.write(take, sv.take(2.7, 300, np.random.default_rng(7)))
        os.utime(take, ns=(initial_stat.st_atime_ns, initial_stat.st_mtime_ns))
        self.assertEqual(take.stat().st_size, initial_stat.st_size)
        self.assertEqual(take.stat().st_mtime_ns, initial_stat.st_mtime_ns)
        build(args)
        after, = json.loads(measurements.read_text(encoding="utf-8"))
        self.assertNotEqual(before["sha256"], after["sha256"])
        self.assertNotEqual(before["processed_sha256"], after["processed_sha256"])
        self.assertAlmostEqual(before["median_f0_hz"], 247, delta=3)
        self.assertAlmostEqual(after["median_f0_hz"], 300, delta=3)

    def test_corrupt_riff_and_truncated_pcm_are_retained_but_excluded(self):
        base = Path(self.temp.name) / "malformed"
        source = base / "source"
        source.mkdir(parents=True)
        shutil.copyfile(self.source / "あ.wav", source / "あ.wav")
        (source / "え.wav").write_bytes(b"unknown wav header")
        (source / "お.wav").write_bytes((self.source / "お.wav").read_bytes()[:-192])
        fmt_chunk = (self.source / "あ.wav").read_bytes()[8:36]
        (source / "い.wav").write_bytes(b"RIFF" + len(fmt_chunk).to_bytes(4, "little") + fmt_chunk)
        build(argparse.Namespace(source=source, root=base, inventory=None, config=self.config,
                                 jobs=1, skip_plots=True))
        delivery = base / "deliverables"
        rows = {r["filename"]: r for r in json.loads((delivery / "sample-analysis.json").read_text())}
        self.assertTrue(rows["あ.wav"]["included"])
        for filename in ("い.wav", "え.wav", "お.wav"):
            self.assertEqual("REVIEW", rows[filename]["status"])
            self.assertFalse(rows[filename]["included"])
            self.assertTrue(rows[filename]["analysis_error"])
            self.assertEqual((source / filename).read_bytes(), (base / rows[filename]["original"]).read_bytes())

    def test_valid_json_with_incomplete_cache_row_is_recomputed(self):
        root = Path(self.temp.name) / "incomplete-cache"
        before = self.run_build(root)
        entry = next((root / "cache" / "audio").glob("*/analysis.json"))
        data = json.loads(entry.read_text(encoding="utf-8"))
        del data["row"]["breath"]
        entry.write_text(json.dumps(data), encoding="utf-8")
        after = self.run_build(root)
        self.assertEqual(before, after)
        self.assertIn("breath", json.loads(entry.read_text())["row"])

    def test_wrong_restoration_settings_are_build_errors(self):
        root = Path(self.temp.name) / "invalid-config"
        root.mkdir()
        for settings in ({"unknown_option": False}, {"min_snr_db": "12"}, {"output_sample_rate": 32000}):
            with self.subTest(settings=settings):
                config = root / "invalid-config.json"
                config.write_text(json.dumps(CONFIG | {"restoration": settings}))
                with self.assertRaises(ConfigurationError):
                    build(argparse.Namespace(source=self.source, root=root, inventory=None, config=config,
                                             jobs=1, skip_plots=True))

    def test_compatibility_alias_is_normalized_before_timing_and_pitch(self):
        root = Path(self.temp.name) / "compatibility"
        source = root / "source"
        source.mkdir(parents=True)
        shutil.copyfile(self.source / "あ.wav", source / "ｶﾞ.wav")
        build(argparse.Namespace(source=source, root=root, inventory=None, config=self.config,
                                 jobs=1, skip_plots=True))
        delivery = root / "deliverables"
        row = json.loads((delivery / "sample-analysis.json").read_text())[0]
        self.assertEqual("ｶﾞ.wav", row["filename"])
        self.assertEqual("が", row["alias"])
        self.assertEqual("plosive", row["phoneme_family"])
        self.assertIn("ｶﾞ.wav=が,", (delivery / "Kaidrix" / "oto.ini").read_text())

    def test_private_overrides_apply_record_measurements_and_go_stale(self):
        root = Path(self.temp.name) / "private-overrides"
        rows = self.run_build(root)
        digest = rows["い.wav"]["sha256"]
        measured = rows["い.wav"]["consonant_onset_s"]
        target = round(measured - 0.02, 3)
        overrides = Path(self.temp.name) / "overrides.json"
        entry = {"sha256": digest, "timing": {"consonant_onset_s": target}, "previous": {"consonant_onset_s": measured},
                 "reason": "test", "evidence": "synthetic", "confidence": "high", "needs_human_review": True}
        overrides.write_text(json.dumps({"schema": 1, "overrides": {"い.wav": entry}}), encoding="utf-8")
        # Twice: the second, incremental build reuses the cache and must keep the override.
        for _ in range(2):
            build(argparse.Namespace(source=self.source, root=root, inventory=None, config=self.config,
                                     overrides=overrides, jobs=2, skip_plots=True))
            rows = {r["filename"]: r for r in json.loads(
                (root / "deliverables" / "sample-analysis.json").read_text(encoding="utf-8"))}
            self.assertEqual(rows["い.wav"]["consonant_onset_s"], target)
            self.assertEqual(rows["い.wav"]["timing_overrides"]["consonant_onset_s"],
                             {"measured": measured, "override": target, "previous": measured, "analysis_moved": False})
            summary = json.loads((root / "deliverables" / "build-summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["overrides_awaiting_review"], ["い.wav"])
            self.assertEqual(summary["overrides_where_analysis_moved"], [])
        oto = (root / "deliverables" / "Kaidrix" / "oto.ini").read_text(encoding="utf-8")
        self.assertIn("い.wav=い,", oto)
        # An override pinned to another recording is ignored and reported, never applied.
        entry["sha256"] = "0" * 64
        overrides.write_text(json.dumps({"schema": 1, "overrides": {"い.wav": entry}}), encoding="utf-8")
        build(argparse.Namespace(source=self.source, root=root, inventory=None, config=self.config,
                                 overrides=overrides, jobs=2, skip_plots=True))
        summary = json.loads((root / "deliverables" / "build-summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["stale_overrides"], ["い.wav"])
        self.assertEqual(summary["timing_overrides_applied"], [])

    def test_private_overrides_need_provenance(self):
        overrides = Path(self.temp.name) / "bad-overrides.json"
        complete = {"sha256": "a" * 64, "timing": {"vowel_onset_s": 0.5}, "reason": "r", "evidence": "e",
                    "confidence": "low", "needs_human_review": True}
        for entry in (None,
                      {"sha256": "a" * 64, "timing": {"vowel_onset_s": 0.5}},
                      complete | {"sha256": "not-a-digest"},
                      complete | {"confidence": "certain"},
                      {k: v for k, v in complete.items() if k != "needs_human_review"},
                      complete | {"needs_human_review": "yes"},
                      complete | {"timing": {"vowel_onset_s": True}},
                      complete | {"previous": {"vowel_onset_s": "0.4"}},
                      complete | {"previous": {"stable_start_s": 0.4}}):
            overrides.write_text(json.dumps({"schema": 1, "overrides": {"い.wav": entry}}), encoding="utf-8")
            with self.assertRaises(ConfigurationError):
                load_private_overrides(overrides)
        overrides.write_text(json.dumps({"schema": 1, "overrides": {"い.wav": complete}}), encoding="utf-8")
        self.assertIn("い.wav", load_private_overrides(overrides))
        overrides.write_text(json.dumps({"schema": 1, "overrides": {"が.wav": complete, "か\u3099.wav": complete}}),
                             encoding="utf-8")
        with self.assertRaisesRegex(ConfigurationError, "collide"):
            load_private_overrides(overrides)

    def test_seal_accepts_frequency_files_for_pitched_wavs_only(self):
        root = Path(self.temp.name) / "seal"
        self.run_build(root)
        bank = root / "deliverables" / "Kaidrix"
        pitched = pitched_wavs(read_oto(bank))
        self.assertNotIn(bank / "っ.wav", {p.resolve() for p in pitched} | pitched)
        def fixture(wav, amplitude_delta=0):
            amplitude = frequency_amplitude(read_audio(wav)) + amplitude_delta
            frames = np.column_stack((np.full(len(amplitude), 247.0), amplitude)).astype("<f8")
            return FRQ_HEADER.pack(b"FREQ0003", HOP, 247.0, bytes(16), len(frames)) + frames.tobytes()

        for wav in pitched:
            frequency_path(wav).write_bytes(fixture(wav))
        seal(root)
        extra = frequency_path(bank / "っ.wav")
        extra.write_bytes(fixture(bank / "っ.wav"))
        with self.assertRaisesRegex(ValueError, "unexpected"):
            seal(root)
        extra.unlink()
        wav = next(iter(pitched))
        frequency_path(wav).write_bytes(fixture(wav, amplitude_delta=100))
        with self.assertRaisesRegex(ValueError, "frame count or amplitude"):
            seal(root)


if __name__ == "__main__":
    unittest.main()
