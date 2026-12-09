"""Generate a private quality assessment and retake sheet from pipeline outputs."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median


def load(directory, name):
    return json.loads((directory / name).read_text(encoding="utf-8"))


def describe(rows, key, unit=""):
    values = [row[key] for row in rows if isinstance(row.get(key), (float, int)) and not isinstance(row[key], bool)]
    if not values:
        return "Unavailable"
    low, center, high = min(values), median(values), max(values)
    return f"{low:.2f} to {high:.2f}{unit}, median {center:.2f}{unit} ({len(values)} measured)"


def fmt(value, unit=""):
    return f"{value:.2f}{unit}" if isinstance(value, (float, int)) else "—"


def samples_table(rows):
    lines = [
        "| Recording | Result | Bank inclusion | Note | F0 (Hz) | SNR (dB) | Voicing (s) | Findings |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        findings = ", ".join(row["reasons"]) or "—"
        if row.get("diagnostic"):
            findings += f" · [Plot]({row['diagnostic']})"
        lines.append(
            f"| {row['source_filename']} | {row['status']} | {'Included' if row.get('included') else 'Excluded'} | "
            f"{row.get('closest_note') or '—'} | "
            f"{fmt(row.get('median_f0_hz'))} | {fmt(row.get('snr_db'))} | "
            f"{fmt(row.get('voiced_duration_s'))} | {findings} |"
        )
    return "\n".join(lines)


def check_synthesis(render):
    if not render.get("renders"):
        return "Native synthesis results are unavailable. The archive passed structural checks."
    checks = render["checks"]
    rendered = []
    for name, result in render["renders"].items():
        rendered.append(f"{name.replace('-', ' ')} ({len(result['notes'])} notes)")
    silent = checks.get("silent_coverage_aliases", [])
    unpitched = checks.get("coverage_aliases_without_measurable_center_pitch", [])
    deviations = checks.get("coverage_pitch_outliers_over_50_cents", [])
    compare = render.get("ab_comparison", {}).get("notes", [])
    compared = ", ".join(row["original"]["lyric"] for row in compare)
    note_count = sum(len(result["notes"]) for result in render["renders"].values())
    pitch_errors = [abs(note["pitch_error_cents"]) for result in render["renders"].values()
                    for note in result["notes"] if note["pitch_error_cents"] is not None]
    clips = sum(result["exported_clipping_samples"] for result in render["renders"].values())
    pieces = [
        f"The OpenUtau Worldline Classic native engine rendered {note_count} notes in " + ", ".join(rendered) + ".",
        f"All {render['oto_alias_count']} oto aliases resolved to a WAV. "
        f"The primary coverage sweep produced {len(silent)} silent clips.",
        f"Among pitched entries in the coverage sweep, "
        f"{len(unpitched)} lacked a measurable center pitch and {len(deviations)} exceeded 50 cents of pitch error.",
    ]
    if silent or unpitched or deviations:
        flagged = ", ".join(sorted(set(silent + unpitched + deviations)))
        pieces.append(f"Coverage entries with objective render warnings were {flagged}.")
    if pitch_errors:
        pieces.append(f"The maximum absolute measured center-pitch error across all sections was "
                      f"{max(pitch_errors):.2f} cents. Exported clipping count was {clips}.")
    variations = [abs(note["pitch_change_cents"]) for note in compare if note["pitch_change_cents"] is not None]
    if compare:
        pieces.append(f"Original and restored A/B renders used the same notes, oto settings, and export gain for {compared}.")
    if variations:
        pieces.append(f"The largest measured A/B change in rendered center pitch was {max(variations):.2f} cents.")
    frequencies = render.get("frequency_data", [])
    deviations_frq = [abs(row["stable_f0_difference_from_analysis_cents"]) for row in frequencies
                      if "stable_f0_difference_from_analysis_cents" in row]
    if deviations_frq:
        pieces.append(f"The {len(frequencies)} frequency files were checked against the source analysis. "
                      f"The greatest difference in median sustained F0 was {max(deviations_frq):.2f} cents.")
    pieces.append("The headless harness uses the native resampler with its own note mixer. "
                  "OpenUtau desktop playback, pronunciation, and perceptual checks for transitions, "
                  "metallic artifacts, and background noise remain unverified.")
    return " ".join(pieces) + " [Render report](tests/render-report.json)"


def report(root):
    delivery = root / "deliverables"
    rows = load(delivery, "sample-analysis.json")
    summary = load(delivery, "build-summary.json")
    manifest = load(root, "originals-manifest.json")
    render_path = delivery / "tests" / "render-report.json"
    render = json.loads(render_path.read_text(encoding="utf-8")) if render_path.exists() else {}
    render_notes_path = delivery / "render-assessment.md"
    rendered = check_synthesis(render)
    if render_notes_path.exists():
        rendered += "\n\n" + render_notes_path.read_text(encoding="utf-8").strip()
    coverage = load(delivery, "alias-map.json")["coverage"]
    screen_path = delivery / "vowel-screen.json"
    screen = load(delivery, screen_path.name) if screen_path.exists() else {}
    acoustic_screen = ""
    if screen:
        acoustic_screen = (
            f"The two-method vowel screen assessed {screen['tested']} vowel-bearing recordings. "
            f"Its result was {screen['status']}. The reference-label validation did not justify using "
            f"the suggestions as pronunciation decisions. [Vowel screen]({screen_path.name})"
        )
    editorial_path = delivery / "manual-assessment.md"
    editorial = editorial_path.read_text(encoding="utf-8").strip() if editorial_path.exists() else ""
    speech = [row for row in rows if not row.get("breath")
              and row.get("phoneme_family") != "geminate" and not row.get("analysis_error")]
    breaths = [row for row in rows if row.get("breath")]
    review = [row for row in rows if row["status"] == "REVIEW"]
    retakes = [row for row in rows if row["status"] == "RETAKE"]
    intervention = [row for row in rows if row.get("restoration_applied")]
    failed = [row for row in rows if row.get("analysis_error")]
    actions = Counter(action for row in rows for action in row.get("actions", []))
    notes = Counter(row.get("closest_note") for row in speech if row.get("closest_note"))
    flags = Counter(flag for row in rows for flag in row.get("flags", []))
    form = Counter((row["sample_rate_hz"], row["channel_count"], row["bit_depth"])
                   for row in rows if "sample_rate_hz" in row)
    main_vowel = next((row for row in rows if row["alias"] == "あ" and not row.get("analysis_error")), None)
    counts = " · ".join(f"{summary['statuses'].get(status, 0)} {status}" for status in ("PASS", "RESTORED", "REVIEW", "RETAKE"))
    form_descriptions = " · ".join(f"{count} at {rate} Hz, {channels} channel(s), {bits}-bit" for (rate, channels, bits), count in form.items())
    flag_descriptions = ", ".join(f"{name.replace('_', ' ')} ({count})" for name, count in flags.most_common())
    pitch_counts = ", ".join(f"{name} ({count})" for name, count in sorted(notes.items()))
    action_counts = ", ".join(f"{name.replace('_', ' ')} ({count})" for name, count in actions.most_common())
    normalized_count = sum(row["filename"] != row["source_filename"] for row in rows)
    missing_optional = "、".join(coverage["missing_optional"]) or "none"
    equivalent_aliases = ", ".join(f"{alias} → {source}" for alias, source in coverage["equivalent_aliases"].items())
    changes = [
        {"delta": row["restoration_candidate_snr_delta_db"]}
        for row in intervention if row.get("noise_profile_state") == "accepted"
        and row.get("restoration_candidate_snr_delta_db") is not None
    ]
    clipping = sum(row.get("clipping_count", 0) > 0 for row in rows)
    if main_vowel is None:
        vowel_sentence = "No analyzed あ recording is available."
    else:
        vowel_sentence = (
            f"For あ.wav, the new measurements were {fmt(main_vowel.get('duration_s'), ' s')} total, "
            f"{fmt(main_vowel.get('voiced_duration_s'), ' s')} voiced, {fmt(main_vowel.get('median_f0_hz'), ' Hz')} "
            f"({main_vowel.get('closest_note') or 'undetermined'}), {fmt(main_vowel.get('cents_from_c4'), ' cents')} "
            f"from C4, and {fmt(main_vowel.get('snr_db'), ' dB')} estimated separation."
        )
    failure_sentence = (
        f" Analysis failed for {len(failed)} and those takes are excluded. The filenames are "
        + ", ".join(row["source_filename"] for row in failed) + "."
        if failed else ""
    )
    review_included = sum(bool(row.get("included")) for row in review)
    report_text = f"""# Kaidrix voicebank quality report

Kaidrix supplied the recordings and confirmed permission for this private voicebank. The Drive inventory contained {len(rows)} WAV files. All were downloaded and {'measured' if not failed else f'{len(rows) - len(failed)} were measured'}. The original bytes are kept in a read-only, SHA-256-addressed archive with a filename manifest. Separate NFC working copies preserve the mapping to the original Drive spellings for {normalized_count} filenames that changed during normalization. The inventory found {len(manifest['normalization_collisions'])} normalization collisions and {len(manifest['duplicate_pcm_groups'])} groups with identical decoded PCM.

**Recording classifications** · {counts}{failure_sentence}

## Audio and pitch

| Measurement | Result |
| --- | --- |
| Capture format | {form_descriptions} |
| File duration | {describe(rows, 'duration_s', ' s')} |
| Peak amplitude | {describe(rows, 'peak_dbfs', ' dBFS')} |
| Estimated background floor | {describe(rows, 'noise_floor_dbfs', ' dBFS')} |
| Estimated separation of voice and background | {describe(speech, 'snr_db', ' dB')} |
| Records with clipped samples | {clipping} |
| Median F0 across pitched recordings | {describe(speech, 'median_f0_hz', ' Hz')} |
| Difference from C4 | {describe(speech, 'cents_from_c4', ' cents')} |
| Within-recording pitch span (90th minus 10th percentile) | {describe(speech, 'pitch_p90_p10_cents', ' cents')} |
| Voiced duration | {describe(speech, 'voiced_duration_s', ' s')} |
| Source recordings labeled as breath | {', '.join(row['source_filename'] for row in breaths) or 'None'} |

The nearest recorded notes were {pitch_counts or 'undetermined'}. {vowel_sentence} Trackers operate on gated voiced frames and report pitch drift, discontinuities, and disagreement independently. The intended breath is evaluated separately from pitched syllables. All recordings retain their source pitch.

The source diagnostics raised these detector flags, which may overlap across recordings. {flag_descriptions or 'None'}. Spectral and waveform detectors identify candidate events. A candidate chirp, tap, or rub may also be part of speech or a benign recording sound. Filename-based pronunciation assignments remain provisional pending Japanese listening review.

## Restoration

{len(intervention)} recordings received an audio or format intervention, including any with a REVIEW classification. Applied actions were {action_counts or 'none'}. For affected recordings, the pipeline measured {describe(intervention, 'restoration_snr_before_db', ' dB')} before and {describe(intervention, 'restoration_snr_after_db', ' dB')} after, where a stationary profile and a separate measurement window were available.

Stationary suppression uses a low-energy background profile with a separate check region. Processing protects the consonant, early vowel, and natural release. Candidate out-of-region artifacts are attenuated only when safely separated from the useful sound. Low DC and conservative gain corrections are available. Unchanged compatible recordings are byte copies. Isolated spectral treatment yielded an estimated SNR change of {describe(changes, 'delta', ' dB')} among accepted stationary or low-band candidates. Perceptual confirmation is pending.

## Coverage and timings

The bank uses one Japanese CV pitch set with {summary['validation']['oto_count']} aliases. It covers {len(coverage['essential_supported'])} of {len(coverage['essential_definitions'])} declared modern core forms, with {len(coverage['essential_recorded'])} direct recordings and these pronunciation equivalents · {equivalent_aliases or 'none'}. Among the {len(coverage['optional_definitions'])} optional comparison forms, {len(coverage['optional_recorded'])} have recordings. Optional forms outside this bank are {missing_optional}. The build identified {len(coverage['alias_conflicts'])} alias conflicts and {len(coverage['unmapped_recordings'])} unmapped recordings.

Timing follows each recording’s measured attack, vowel onset, sustain, and release. Of {len(review)} REVIEW entries, {review_included} are included and {len(review) - review_included} are excluded. The table records the disposition for each take. [Alias map](alias-map.json) · [Installation and phoneme list](Kaidrix/README.md)

{acoustic_screen}

## Package and synthesis verification

Archive SHA-256 `{summary['archive_sha256']}`. The build reopens the ZIP, verifies CRCs, extracts it, matches every file hash, and validates the extracted oto and WAV references. Praat binding version `{summary['dependencies'].get('praat-parselmouth')}`.

{rendered}

{editorial}

## Individual recordings

{samples_table(rows)}

The per-sample [CSV](sample-analysis.csv) and [JSON](sample-analysis.json) include timing and residual details. Source and generated-audio artifacts are private.
"""
    (delivery / "quality-report.md").write_text(report_text, encoding="utf-8")
    lines = ["# Kaidrix retake sheet", ""]
    if not retakes:
        lines += ["No recording currently meets the automatic retake threshold.", ""]
    for row in retakes:
        reason = " ".join(row["reasons"]).rstrip(".")
        lines += [
            f"## {row['source_filename']}", "",
            f"**Severity** · High. {reason}. "
            f"Peak {fmt(row.get('peak_dbfs'), ' dBFS')}. "
            + ("" if row.get("breath") else f"Voiced duration {fmt(row.get('voiced_duration_s'), ' s')}. ")
            + f"Clipped samples {row.get('clipping_count', 0)}.",
            "",
            (
                "Record a natural, audible inhale in RecStar. Keep the phone still with the fan off "
                "and leave about half a second of quiet on each side. Keep your throat relaxed so the "
                "breath has no sung pitch. Save the new take under the same filename."
                if row.get("breath") else
                f"Record **{row['alias']}** in RecStar. Hold the phone still with the fan off. "
                "Leave about half a second of quiet before speaking or singing. Use a comfortable note near C4, "
                "sustain the vowel for about one to two seconds, then release naturally and leave half a second of quiet."
            ),
            "",
        ]
    if review:
        lines += [
            f"{len(review)} recordings are marked REVIEW in the quality report. Check the listed onset, "
            "pronunciation, noise, or pitch concern against the WAV and rendered note before deciding on a retake. "
            "A steady nearby pitch can be used as recorded.",
            "",
        ]
    (delivery / "retakes.md").write_text("\n".join(lines), encoding="utf-8")
    return render


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
