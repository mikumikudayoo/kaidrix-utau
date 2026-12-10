"""Build and verify a private OpenUtau Japanese CV bank from local recordings."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import re
import shutil
import unicodedata
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from audio_analysis import analyze, plots
from preservation import checksum, preserve, write_json
from restoration import BURST_LOOKBACK_S, RestoreConfig, restore
from voicebank import build_voicebank, is_breath, normalize_alias, validate_voicebank


HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "config.json"
UNVOICED_FAMILIES = {"breath", "geminate"}
ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)
# Modules whose code determines cached analysis and restoration output.
CACHED_MODULES = ("pipeline.py", "audio_analysis.py", "preservation.py", "restoration.py", "voicebank.py")


def dependency_versions():
    dependencies = {}
    for name in ("numpy", "scipy", "praat-parselmouth", "matplotlib", "PyYAML"):
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            dependencies[name] = None
    return dependencies


def classify(row, config, override):
    if row.get("analysis_error"):
        return "REVIEW", ["WAV could not be analyzed: " + row["analysis_error"]]
    if override and "status" in override:
        reason = override.get("reason", "").strip()
        if override["status"] not in {"PASS", "RESTORED", "REVIEW", "RETAKE"} or not reason:
            raise ValueError("A classification override requires a valid status and a reason")
        return override["status"], [reason]
    if row.get("normalization_collision") or row.get("duplicate_pcm"):
        return "REVIEW", ["Filename normalization collision or identical PCM warrants label review"]
    # A geminate (っ) sample is a closure. Silence is its expected content, so a
    # missing F0 or a low peak is not evidence of a failed take.
    unvoiced = row["breath"] or row.get("phoneme_family") in UNVOICED_FAMILIES
    if not unvoiced and not row.get("median_f0_hz"):
        if row.get("peak_dbfs", -160) <= -48:
            return "RETAKE", ["No detected voiced vowel and recording peak at or below −48 dBFS"]
        return "REVIEW", ["Pitch tracker found no reliable sustained voiced region"]
    corrected = set()
    if row.get("restoration_dc_removed"):
        # The bank copy no longer carries the offset that the source analysis measured.
        corrected.add("dc_offset")
    flags = [
        flag for flag in row.get("flags", [])
        if flag not in corrected
        and not any(flag.startswith(prefix) for prefix in config["informational_flag_prefixes"])
    ]
    reasons = [flag.replace("_", " ") for flag in flags]
    consonant_onset = row.get("consonant_onset_s")
    useful_end = row.get("useful_end_s")
    if consonant_onset is not None and useful_end is not None:
        for artifact in row.get("artifacts", []):
            event_start = artifact.get("start_s")
            event_end = artifact.get("end_s")
            if event_start is not None and event_end is not None and event_end > consonant_onset and event_start < useful_end:
                reasons.append(artifact["kind"].replace("_", " ") + " inside useful audio")
    family = (row.get("phoneme_family") or "").removeprefix("palatalized_")
    if consonant_onset is not None and family in {"plosive", "affricate"}:
        # A release burst separated from voicing by a quiet gap is detected as a
        # tap just before the onset; the oto would then start after the burst.
        for artifact in row.get("artifacts", []):
            if (artifact.get("kind") == "possible_handling_or_tap"
                    and consonant_onset - BURST_LOOKBACK_S <= artifact.get("end_s", -1) <= consonant_onset + 0.01):
                reasons.append("Transient just before the onset may be the consonant burst")
                break
    if row.get("clipping_count", 0):
        reasons.append("Source includes clipped samples")
    pitch_span = row.get("pitch_p90_p10_cents")
    if pitch_span is not None and pitch_span >= config["review_pitch_span_cents"]:
        reasons.append("Wide pitch range within the sustained voiced region")
    if reasons:
        return "REVIEW", list(dict.fromkeys(reasons))
    return ("RESTORED" if row["restoration_applied"] else "PASS"), []


class ConfigurationError(ValueError):
    """An override or configuration error that must stop the build."""


def _row_digest(row):
    payload = json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    return sha256(payload).hexdigest()


def _load_cache(measurements, processed):
    """Treat incomplete or altered cache data as a miss."""
    try:
        entry = json.loads(measurements.read_text(encoding="utf-8"))
        row = entry["row"]
        if entry["sha256"] == _row_digest(row) and row["processed_sha256"] == checksum(processed):
            return row
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def _validate_restoration_config(options):
    try:
        config = RestoreConfig(**options)
    except TypeError as error:
        raise ConfigurationError(f"Invalid restoration settings: {error}") from error
    if config.output_sample_rate != 44100:
        raise ConfigurationError("OpenUtau voicebank output requires 44100 Hz")
    for key, value in options.items():
        default = getattr(RestoreConfig(), key)
        if isinstance(default, bool):
            valid = isinstance(value, bool)
        else:
            valid = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        if not valid:
            raise ConfigurationError(f"Invalid value for restoration setting {key}")
    if not isinstance(config.output_sample_rate, int):
        raise ConfigurationError("output_sample_rate must be an integer")
    return config


TIMING_FIELDS = ("consonant_onset_s", "vowel_onset_s", "stable_start_s", "stable_end_s", "useful_end_s")
CONFIDENCE = {"low", "medium", "high"}


def load_private_overrides(path):
    """Read recording-specific landmark corrections kept outside the repository.

    Each entry must pin the SHA-256 of the source recording it was measured on
    and say why it exists, so a retake or a different file never inherits it.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or type(data.get("schema")) is not int or data["schema"] != 1 or not isinstance(data.get("overrides"), dict):
        raise ConfigurationError("Private overrides need schema 1 and an overrides object")
    entries = {}
    for filename, entry in data["overrides"].items():
        if not isinstance(entry, dict):
            raise ConfigurationError(f"Private override for {filename} must be an object")
        missing = [key for key in ("sha256", "reason", "evidence", "confidence")
                   if not isinstance(entry.get(key), str) or not entry[key].strip()]
        if missing:
            raise ConfigurationError(f"Private override for {filename} lacks {', '.join(missing)}")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", entry["sha256"]):
            raise ConfigurationError(f"Private override for {filename} needs a valid SHA-256")
        if entry["confidence"] not in CONFIDENCE:
            raise ConfigurationError(f"Private override for {filename} has unknown confidence {entry['confidence']}")
        timing = entry.get("timing", {})
        if not isinstance(timing, dict) or any(key not in TIMING_FIELDS for key in timing):
            raise ConfigurationError(f"Private override for {filename} has invalid timing fields")
        if not timing and "status" not in entry:
            raise ConfigurationError(f"Private override for {filename} changes nothing")
        if not isinstance(entry.get("needs_human_review"), bool):
            raise ConfigurationError(f"Private override for {filename} must say whether it still needs human review")
        previous = entry.get("previous", {})
        if not isinstance(previous, dict) or not previous.keys() <= timing.keys():
            raise ConfigurationError(f"Private override for {filename} lists previous values for fields it does not change")
        if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
               for value in (*timing.values(), *previous.values())):
            raise ConfigurationError(f"Private override for {filename} needs finite nonnegative timing values")
        normalized = unicodedata.normalize("NFC", filename)
        if normalized in entries:
            raise ConfigurationError(f"Private override filenames collide after NFC normalization: {filename}")
        entries[normalized] = {**entry, "sha256": entry["sha256"].lower()}
    return entries


def merge_overrides(config, private):
    """Private entries replace any repository entry for the same recording."""
    return {**config, "overrides": {**config.get("overrides", {}), **private}}


def _analyze_and_restore(source, processed, filename, alias, config, override):
    row = analyze(source, alias)
    applied = {}
    for field, value in override.get("timing", {}).items():
        if field not in TIMING_FIELDS:
            raise ConfigurationError(f"Unknown timing override {field}")
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= row["duration_s"]:
            raise ConfigurationError(f"Invalid {field} override for {filename}")
        applied[field] = {"measured": row[field], "override": value}
        previous = override.get("previous", {}).get(field)
        if previous is not None:
            # The value the override was written against. If the automatic
            # analysis has since moved, the override may no longer be needed.
            applied[field]["previous"] = previous
            applied[field]["analysis_moved"] = abs(row[field] - previous) > 0.005
        row[field] = value
    if applied:
        # Keep the automatic measurement next to the replacement so every
        # manual change can be reviewed and reverted from the analysis file.
        row["timing_overrides"] = applied
        order = [row[field] for field in ("consonant_onset_s", "vowel_onset_s", "stable_start_s", "stable_end_s")]
        if any(b < a for a, b in zip(order, order[1:])) or row["useful_end_s"] < row["vowel_onset_s"]:
            raise ConfigurationError(f"Timing overrides for {filename} put landmarks out of order")
    row["breath"] = bool(row.get("is_breath", row.get("breath", False)))
    restoration_config = config["restoration"] | override.get("restoration", {})
    restoration = restore(source, processed, row, _validate_restoration_config(restoration_config))
    row |= {**restoration, "restoration_applied": restoration["applied"]}
    row["processed_sha256"] = checksum(processed)
    return row


def process(task):
    item, root, config, signature = task
    filename = item["normalized_filename"]
    alias = normalize_alias(Path(filename).stem)
    override = config["overrides"].get(filename, {})
    stale = override.get("sha256", item["sha256"]) != item["sha256"]
    if stale:
        override = {}
    if item.get("input_error"):
        row = {
            **item, "filename": filename, "alias": alias, "analysis_error": item["input_error"],
            "breath": is_breath(alias), "flags": [], "artifacts": [], "actions": [],
            "restoration_applied": False,
        }
        if stale:
            row["stale_override"] = True
        row["status"], row["reasons"] = classify(row, config, override)
        return row, None
    key = sha256(json.dumps([signature, item["sha256"], filename, override], sort_keys=True).encode()).hexdigest()
    cache = root / "cache" / "audio" / key
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    measurements = cache / "analysis.json"
    processed = cache / filename
    source = root / item["working"]
    row = _load_cache(measurements, processed)
    if row is None:
        row = _analyze_and_restore(source, processed, filename, alias, config, override)
        write_json(measurements, {"row": row, "sha256": _row_digest(row)})
    row |= item
    row["filename"] = filename
    row["alias"] = alias
    if override.get("evidence"):
        row["review_evidence"] = override["evidence"]
    if override.get("reason") and override.get("timing"):
        row["timing_override_reason"] = override["reason"]
        row["timing_override_confidence"] = override.get("confidence")
        row["timing_override_needs_human_review"] = override.get("needs_human_review")
    if stale:
        row["stale_override"] = True
    row["status"], row["reasons"] = classify(row, config, override)
    return row, processed


def csv_file(path, rows):
    first = ["source_filename", "filename", "alias", "status", "reasons"]
    fields = first + sorted({field for row in rows for field in row} - set(first))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                for key, value in row.items()
            })


def diagnostics(task):
    source, row, target = task
    plots(source, row, target)
    if not target.is_file() or not target.stat().st_size:
        raise ValueError(f"Diagnostic plot missing for {row['filename']}")


def package(bank, archive):
    validation = validate_voicebank(bank)
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=6) as zip_file:
        for entry in sorted(bank.rglob("*")):
            if entry.is_file():
                # Fixed timestamps and permissions make the archive a function of
                # the bank contents, so identical builds have identical SHA-256.
                info = ZipInfo(f"Kaidrix/{entry.relative_to(bank).as_posix()}", date_time=ZIP_TIMESTAMP)
                info.compress_type = ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                zip_file.writestr(info, entry.read_bytes(), compresslevel=6)
    with TemporaryDirectory() as temporary:
        with ZipFile(archive) as zip_file:
            if zip_file.testzip() is not None:
                raise ValueError("Archive CRC check failed")
            zip_file.extractall(temporary)
        extracted = Path(temporary) / "Kaidrix"
        if validate_voicebank(extracted) != validation:
            raise ValueError("Extracted bank validation differs from staged bank")
        for file in bank.rglob("*"):
            if file.is_file() and checksum(file) != checksum(extracted / file.relative_to(bank)):
                raise ValueError(f"Extracted checksum differs for {file.name}")
    return validation


def build(args):
    os.umask(0o077)
    root = args.root.resolve()
    delivery = root / "deliverables"
    delivery.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if getattr(args, "overrides", None):
        config = merge_overrides(config, load_private_overrides(args.overrides))
    _validate_restoration_config(config["restoration"])
    manifest = preserve(args.source, root, args.inventory)
    if manifest["failures"]:
        raise ValueError(f"Acquisition or decoding incomplete. See {root / 'originals-manifest.json'}")
    if not manifest["files"]:
        raise ValueError("No WAVs were found")
    unknown_overrides = set(config["overrides"]) - {item["normalized_filename"] for item in manifest["files"]}
    if unknown_overrides:
        raise ValueError(f"Overrides refer to absent WAVs: {sorted(unknown_overrides)}")
    versions = dependency_versions()
    signature = {
        "modules": [checksum(HERE / name) for name in CACHED_MODULES],
        "dependencies": versions,
        "restoration": config["restoration"],
    }
    tasks = [(item, root, config, signature) for item in manifest["files"]]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(process, tasks))
    results.sort(key=lambda result: (result[0]["filename"], result[0]["sha256"]))
    rows = [row for row, _ in results]
    bank_rows = []
    with TemporaryDirectory(prefix="build-", dir=root) as staging:
        stage = Path(staging)
        bank = stage / "Kaidrix"
        raw_bank = stage / "original-bank"
        figures = stage / "diagnostics"
        for directory in (bank, raw_bank, figures):
            directory.mkdir()
        figure_tasks = []
        for index, (row, processed) in enumerate(results, 1):
            filename = row["filename"]
            if (row["status"] in {"REVIEW", "RETAKE"} or row.get("flags")) and processed is not None:
                figure = figures / f"{index:03d}-{Path(filename).stem}.png"
                figure_tasks.append((root / row["working"], row, figure))
                row["diagnostic"] = f"diagnostics/{figure.name}"
            if row["normalization_collision"] or processed is None:
                row["included"] = False
                continue
            row["included"] = row["status"] != "RETAKE"
            if row["included"]:
                shutil.copyfile(processed, bank / filename)
                shutil.copyfile(root / row["working"], raw_bank / filename)
                bank_rows.append(row)
        if figure_tasks and not args.skip_plots:
            with ProcessPoolExecutor(max_workers=min(args.jobs, 4)) as pool:
                list(pool.map(diagnostics, figure_tasks))
        elif args.skip_plots:
            for row in rows:
                row.pop("diagnostic", None)
        alias_map = build_voicebank(bank, bank_rows)
        shutil.copyfile(bank / "oto.ini", raw_bank / "oto.ini")
        validation = package(bank, stage / "kaidrix-voicebank.zip")
        write_json(stage / "alias-map.json", alias_map)
        write_json(stage / "sample-analysis.json", rows)
        csv_file(stage / "sample-analysis.csv", rows)
        summary = {
            "sources": len(rows),
            "statuses": dict(Counter(row["status"] for row in rows)),
            "restorations_applied": sum(row["restoration_applied"] for row in rows),
            "plots": len(figure_tasks) if not args.skip_plots else 0,
            "dependencies": versions,
            "validation": validation,
            "archive_sha256": checksum(stage / "kaidrix-voicebank.zip"),
            "timing_overrides_applied": sorted(row["filename"] for row in rows if row.get("timing_overrides")),
            "stale_overrides": sorted(row["filename"] for row in rows if row.get("stale_override")),
            "overrides_awaiting_review": sorted(row["filename"] for row in rows
                                                if row.get("timing_overrides") and row.get("timing_override_needs_human_review")),
            "overrides_where_analysis_moved": sorted(row["filename"] for row in rows
                                                     if any(v.get("analysis_moved") for v in row.get("timing_overrides", {}).values())),
        }
        write_json(stage / "build-summary.json", summary)
        for name in ("Kaidrix", "diagnostics", "kaidrix-voicebank.zip", "alias-map.json",
                     "sample-analysis.json", "sample-analysis.csv", "build-summary.json"):
            target = delivery / name
            if target.is_dir():
                shutil.rmtree(target)
            os.replace(stage / name, target)
        original_bank = root / "cache" / "original-bank"
        if original_bank.is_dir():
            shutil.rmtree(original_bank)
        os.replace(raw_bank, original_bank)
    print(json.dumps(summary, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Directory of source WAVs")
    parser.add_argument("--root", type=Path, required=True, help="Private archive and output directory")
    parser.add_argument("--inventory", type=Path, help="Drive inventory if WAVs are stored under Drive IDs")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--overrides", type=Path,
                        help="Private JSON of recording-specific landmark corrections (never commit it)")
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--skip-plots", action="store_true", help="Use for intermediate runs")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
