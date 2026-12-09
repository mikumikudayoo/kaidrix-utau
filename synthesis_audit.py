"""Compare bank builds on identical notes through a fixed-gain native Worldline render."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from synthesis import (
    ENGINE_SHA256, ENGINE_URL, HOP, RATE, Worldline, dbfs, frequency_path,
    is_unpitched, make_tests, parse_freq, pitched_wavs, primary_aliases, read_oto, render_section, save_render,
    sequential, ticks_to_ms, time_to_samples, write_ustx,
)


class AuditWorldline(Worldline):
    @lru_cache(maxsize=192)
    def render(self, oto, tone, length_ms, *, consonant_velocity=100):
        return super().render(oto, tone, length_ms, consonant_velocity=consonant_velocity)


def read_analysis(deliverables: Path) -> dict[str, dict]:
    path = deliverables / "sample-analysis.json"
    if path.is_file():
        return {r["filename"]: r for r in json.loads(path.read_text()) if r.get("filename")}
    return {}


def frequency_report(aliases, analysis):
    files = []
    for path in sorted(pitched_wavs(aliases)):
        frq = frequency_path(path)
        row = {"wav": path.name, "frq": frq.name, "exists": frq.is_file()}
        if not row["exists"]:
            files.append(row)
            continue
        raw = frq.read_bytes()
        hop, mean, frames = parse_freq(raw)
        row.update(frames=len(frames), mean_hz=round(mean, 3), sha256=hashlib.sha256(raw).hexdigest())
        sample_info = analysis.get(path.name, {})
        start, end = sample_info.get("stable_start_s"), sample_info.get("stable_end_s")
        if start is not None and end is not None:
            pitch = frames[round(start * RATE / hop):round(end * RATE / hop), 0]
            valid = pitch[pitch > 0]
            row["stable_voiced_fraction"] = round(valid.size / max(1, pitch.size), 4)
            if valid.size:
                row["stable_median_hz"] = float(np.median(valid))
                reference = sample_info.get("median_f0_hz")
                if reference:
                    row["estimator_difference_cents"] = round(1200 * np.log2(np.median(valid) / reference), 3)
        files.append(row)
    measured = [x for x in files if "stable_voiced_fraction" in x]
    differences = [abs(x["estimator_difference_cents"]) for x in files if "estimator_difference_cents" in x]
    return {
        "expected": len(files), "present": sum(x["exists"] for x in files),
        "minimum_stable_voiced_fraction": min((x["stable_voiced_fraction"] for x in measured), default=None),
        "maximum_estimator_difference_cents": max(differences, default=None),
        "files": files,
    }


def render_variant(label, bank, library, sections, optional_notes):
    engine = AuditWorldline(library, peak_compensation=0)
    aliases = read_oto(bank)
    source_analysis = read_analysis(bank.parent)
    print(f"Rendering {label}: {len(aliases)} aliases in bank", flush=True)
    rendered = {}
    for name, notes in (sections | optional_notes).items():
        if notes:
            print(f"  {label} {name}: {len(notes)} notes", flush=True)
            rendered[name] = render_section(engine, aliases, notes, source_analysis)
    return label, rendered, frequency_report(aliases, source_analysis)


def summarize_notes(notes):
    pitch = [abs(n["pitch_error_cents"]) for n in notes if n["pitch_error_cents"] is not None]
    span = [n["center_pitch_p90_p10_cents"] for n in notes if n["center_pitch_p90_p10_cents"] is not None]
    noise_gain = [
        n["prespeech_rendered_rms_dbfs"] - n["prespeech_source_rms_dbfs"]
        for n in notes if "prespeech_rendered_rms_dbfs" in n
    ]
    return {
        "notes": len(notes), "silent_notes": [n["lyric"] for n in notes if not n["nonzero"]],
        "missing_pitched_centers": [
            n["lyric"] for n in notes if n["pitch_error_cents"] is None and not is_unpitched(n["lyric"])
        ],
        "pitch_abs_median_cents": round(float(np.median(pitch)), 3) if pitch else None,
        "pitch_abs_max_cents": max(pitch, default=None),
        "center_pitch_span_p95_cents": round(float(np.percentile(span, 95)), 3) if span else None,
        "center_pitch_span_max_cents": max(span, default=None),
        "onset_trimmed_over_5ms": [
            {"lyric": n["lyric"], "tone": n["tone"], "position": n["position"], "ms": n["onset_trimmed_ms"]}
            for n in notes if n.get("onset_trimmed_ms", 0) > 5
        ],
        "prespeech_noise_probes": len(noise_gain),
        "prespeech_noise_gain_db_median": round(float(np.median(noise_gain)), 3) if noise_gain else None,
        "prespeech_noise_gain_db_maximum": round(max(noise_gain), 3) if noise_gain else None,
    }


def measure_mix_centers(audio, notes):
    for note in notes:
        duration = ticks_to_ms(note["duration"])
        position = ticks_to_ms(note["position"])
        begin = time_to_samples(position + min(45, duration * 0.20))
        end = time_to_samples(position + min(200, duration * 0.57))
        block = audio[begin:end]
        if block.size < time_to_samples(35) or is_unpitched(note["lyric"]):
            continue
        frame_samples = time_to_samples(10)
        frames = block[:(block.size // frame_samples) * frame_samples].reshape(-1, frame_samples)
        rms = np.sqrt(np.mean(frames**2, axis=1))
        quiet = rms <= min(10 ** (-50 / 20), np.median(rms) * 10 ** (-30 / 20))
        if np.any(quiet):
            runs = np.diff(np.flatnonzero(np.diff(np.r_[False, quiet, False])))[::2]
            note["center_quiet_run_ms"] = int(max(runs) * 10)
        else:
            note["center_quiet_run_ms"] = 0
        if block.size >= time_to_samples(100):
            window = np.hanning(block.size)
            spectrum = np.abs(np.fft.rfft(block * window)) ** 2
            frequency = np.fft.rfftfreq(block.size, 1 / RATE)
            power = 2 * np.sum(spectrum[(frequency >= 35) & (frequency <= 145)])
            rms_band = np.sqrt(power / (np.sum(window**2) * block.size))
            note["mixed_center_35_145hz_dbfs"] = round(20 * np.log10(max(1e-10, rms_band)), 3)


def compare_reference(reference, candidate):
    sections = {}
    for part in reference.keys() & candidate.keys():
        a, notes_a = reference[part]
        b, notes_b = candidate[part]
        if a.size != b.size:
            raise ValueError(f"Sample counts differ for shared section {part}")
        differences = []
        for before, after in zip(notes_a, notes_b, strict=True):
            identity = ["lyric", "tone", "position", "duration"]
            if any(before[k] != after[k] for k in identity):
                raise ValueError(f"Note score mismatch in shared section {part}")
            difference = dict(
                ((key, before[key]) for key in identity),
                center_rms_delta_db=round(after["center_rms_dbfs"] - before["center_rms_dbfs"], 3),
                pitch_error_delta_cents=(
                    round(after["pitch_error_cents"] - before["pitch_error_cents"], 3)
                    if None not in (after["pitch_error_cents"], before["pitch_error_cents"]) else None
                ),
            )
            if "mixed_center_35_145hz_dbfs" in before and "mixed_center_35_145hz_dbfs" in after:
                difference["mixed_center_35_145hz_delta_db"] = round(
                    after["mixed_center_35_145hz_dbfs"] - before["mixed_center_35_145hz_dbfs"], 3,
                )
            differences.append(difference)
        noisy = [
            na["prespeech_rendered_rms_dbfs"] - nb["prespeech_rendered_rms_dbfs"]
            for nb, na in zip(notes_a, notes_b, strict=True)
            if "prespeech_rendered_rms_dbfs" in na and "prespeech_rendered_rms_dbfs" in nb
        ]
        rms_deltas = np.abs([d["center_rms_delta_db"] for d in differences])
        band = [d["mixed_center_35_145hz_delta_db"] for d in differences if "mixed_center_35_145hz_delta_db" in d]
        sections[part] = {
            "sample_identical": bool(np.array_equal(a, b)),
            "signal_rms_delta_db": round(dbfs(b) - dbfs(a), 3),
            "difference_rms_dbfs_before_shared_gain": dbfs(b - a),
            "center_rms_delta_mean_absolute_db": round(float(np.mean(rms_deltas)), 3),
            "center_rms_delta_max_absolute_db": round(float(np.max(rms_deltas)), 3),
            "paired_prespeech_noise_probes": len(noisy),
            "paired_prespeech_rendered_level_delta_db_median": round(float(np.median(noisy)), 3) if noisy else None,
            "paired_center_35_145hz_delta_db_median": round(float(np.median(band)), 3) if band else None,
            "notes": differences,
        }
    return sections


def compare_freq(reference, candidate):
    left = {row["wav"]: row for row in reference["files"]}
    right = {row["wav"]: row for row in candidate["files"]}
    rows = []
    for name in sorted(left.keys() & right.keys()):
        a, b = left[name], right[name]
        pitch_a, pitch_b = a.get("stable_median_hz"), b.get("stable_median_hz")
        rows.append({
            "wav": name,
            "byte_identical": a.get("sha256") is not None and a.get("sha256") == b.get("sha256"),
            "stable_f0_delta_cents": round(1200 * np.log2(pitch_b / pitch_a), 3) if pitch_a and pitch_b else None,
            "stable_voiced_fraction_delta": round(b["stable_voiced_fraction"] - a["stable_voiced_fraction"], 4)
            if "stable_voiced_fraction" in a and "stable_voiced_fraction" in b else None,
        })
    return {
        "matching_wav_names": len(rows), "byte_identical": sum(r["byte_identical"] for r in rows),
        "largest_stable_f0_delta_cents": max(
            (abs(r["stable_f0_delta_cents"]) for r in rows if r["stable_f0_delta_cents"] is not None),
            default=None,
        ),
        "files": rows,
    }


def audit(output_dir, banks, library, jobs=2):
    if len(banks) < 2:
        raise ValueError("At least two comparison banks are required")
    output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    alias_maps = {label: read_oto(bank) for label, bank in banks.items()}
    sets = [set(aliases) for aliases in alias_maps.values()]
    common = set.intersection(*sets)
    all_aliases = set.union(*sets)
    reference = next(iter(banks))
    primary = common & set(primary_aliases(alias_maps[reference]))
    sections = make_tests(output_dir, sorted(primary))
    sections["coverage-alternate"] = sequential([(a, 60, 360, 300) for a in sorted(common - primary)])
    ab_aliases = [a for a in ("あ", "し", "か", "な", "ぱ", "ちょ", "きょ", "ん", "り", "わ", "よ", "ろ") if a in common]
    sections["ab-excerpt"] = sequential([(a, 60, 480, 300) for a in ab_aliases])
    write_ustx(output_dir / "comparison-score.ustx", "Kaidrix matched comparison", sections)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [
            pool.submit(
                render_variant, label, bank, library, sections,
                {"variant-only-aliases": sequential([(a, 60, 360, 300) for a in sorted(set(alias_maps[label]) - common)])},
            )
            for label, bank in banks.items()
        ]
        data = {label: (sections, frq) for label, sections, frq in (f.result() for f in futures)}
    peak = max(float(np.max(np.abs(audio))) for r, _ in data.values() for audio, _ in r.values())
    gain = min(1, 0.95 / max(1e-5, peak))
    report = {
        "engine_sha256": ENGINE_SHA256, "engine_url": ENGINE_URL, "engine_peak_compensation": 0,
        "engine_note_volume_percent": 100, "shared_export_gain": gain,
        "common_alias_count": len(common), "total_alias_count": len(all_aliases),
        "matched_ab_excerpt_aliases": ab_aliases, "reference_variant": reference,
        "listening": "Perceptual checks in the OpenUtau application require human audition.",
        "methods": {
            "pitch": "Rendered-center DIO, pYIN fallback, 145 Hz high-pass for estimation",
            "onset": "Positive trim is source offset plus compressed preutterance past the estimated consonant onset",
            "noise": "Quiet pre-onset source and rendered RMS where an event-free interval can be probed",
            "discontinuity": "Maximum single-sample step and counts above 0.15 full scale are screening metrics",
            "center_quiet": "Consecutive 10 ms blocks below both -50 dBFS and 30 dB under the section center median",
            "center_low_band": "A 35–145 Hz spectral energy probe below the scored fundamental; a proxy for low-band residual, alignment and window leakage",
        },
        "variants": {}, "comparisons": {},
    }
    for label, (sections, frq) in data.items():
        dest = output_dir / label
        dest.mkdir(mode=0o700, exist_ok=True)
        out = {
            "aliases": len(alias_maps[label]), "unavailable_aliases": sorted(all_aliases - set(alias_maps[label])),
            "unmatched_variants": sorted(set(alias_maps[label]) - common),
            "frequency": frq, "sections": {},
        }
        for name, (audio, notes) in sections.items():
            measure_mix_centers(audio, notes)
            steps = np.abs(np.diff(audio * gain))
            out["sections"][name] = (
                save_render(dest / (name + ".wav"), audio, gain)
                | {"steps_ge_0_15_full_scale": int(np.count_nonzero(steps >= 0.15))}
                | summarize_notes(notes)
                | {"center_quiet_runs_at_least_20ms": [
                    {"lyric": n["lyric"], "tone": n["tone"], "position": n["position"], "ms": n["center_quiet_run_ms"]}
                    for n in notes if n.get("center_quiet_run_ms", 0) >= 20
                ]}
                | {"note_metrics": notes}
            )
        report["variants"][label] = out
        if label != reference:
            report["comparisons"][label] = {
                "sections": compare_reference(data[reference][0], sections),
                "frequency": compare_freq(data[reference][1], frq),
            }
    (output_dir / "synthesis-comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worldline", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    banks = {}
    for value in args.bank:
        label, separator, name = value.partition("=")
        if not separator or not label.isidentifier() or label in banks:
            parser.error(f"Invalid or duplicate bank label {label!r}")
        banks[label] = Path(name).resolve()
    old = os.umask(0o077)
    try:
        report = audit(args.output, banks, args.worldline.resolve(), args.jobs)
    finally:
        os.umask(old)
    print(f"{report['common_alias_count']} shared aliases, {len(banks)} matched renders", file=sys.stdout)


if __name__ == "__main__":
    main()
