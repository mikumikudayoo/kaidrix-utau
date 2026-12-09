"""Screen vowel targets against Kaidrix's own labeled recordings."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import parselmouth
from scipy import fft, signal

from audio_analysis import read_audio


ENDINGS = {
    "a": "あぁかがさざただなはばぱまゃやらゎわ",
    "i": "いぃきぎしじちぢにひびぴみりゐ",
    "u": "うぅくぐすずつづぬふぶぷむゅゆるゔ",
    "e": "えぇけげせぜてでねへべぺめれゑ",
    "o": "おぉこごそぞとどのほぼぽもょよろを",
}
LABELS = {kana: label for label, kana_set in ENDINGS.items() for kana in kana_set}


def _features(path, row):
    sr, audio, _ = read_audio(path)
    start = row["stable_start_s"]
    end = row["stable_end_s"]
    center = (start + end) / 2
    wave = audio[round(max(start, center - 0.21) * sr):round(min(end, center + 0.21) * sr)].mean(axis=1)
    praat = parselmouth.Sound(wave, sampling_frequency=sr)
    estimates = []
    for ceiling in (4500, 5200):
        formants = praat.to_formant_burg(0.01, 5.0, ceiling, 0.035, 50.0)
        times = formants.xs()
        tracks = np.array([[formants.get_value_at_time(order, t) for t in times] for order in (1, 2)])
        estimates.append(np.nanmedian(tracks, axis=1))
    formant_features = np.log(np.mean(estimates, axis=0))

    size = round(0.032 * sr)
    hz, _, psd = signal.spectrogram(wave, sr, nperseg=size, noverlap=round(0.022 * sr), nfft=fft.next_fast_len(size * 2))
    mel_edges = np.linspace(np.log1p(150 / 700), np.log1p(4050 / 700), 24)
    mel = np.log1p(hz / 700)
    bands = []
    for lower, peak, upper in zip(mel_edges, mel_edges[1:], mel_edges[2:]):
        weights = np.clip(np.minimum((mel - lower) / (peak - lower), (upper - mel) / (upper - peak)), 0, 1)
        bands.append(weights @ psd)
    spectrum = np.median(np.log(np.maximum(bands, 1e-15)), axis=1)
    cepstrum = fft.dct(spectrum, norm="ortho")[1:9]
    return formant_features, cepstrum


def _predict(examples, features, kind, held_out=None):
    pools = {
        vowel: np.array([row[kind] for row in examples
                        if row["expected"] == vowel and row["filename"] != held_out])
        for vowel in ENDINGS
    }
    centers = {vowel: np.median(points, axis=0) for vowel, points in pools.items()}
    deviations = np.concatenate([abs(points - centers[vowel]) for vowel, points in pools.items()])
    scale = np.maximum(np.median(deviations, axis=0) * 1.4826, 1e-6)
    distances = {vowel: np.sqrt(np.mean(((features - center) / scale) ** 2))
                 for vowel, center in centers.items()}
    best = min(distances, key=distances.get)
    return best, distances


def screen(root, rows):
    items = []
    skipped = []
    for row in rows:
        alias = row["alias"]
        vowel = LABELS.get(alias[-1:])
        if vowel is None:
            continue
        lo, hi = row["stable_start_s"], row["stable_end_s"]
        if lo is None or hi is None or hi - lo < 0.22:
            skipped.append(row["filename"])
            continue
        formants, cepstrum = _features(root / row["working"], row)
        if not np.all(np.isfinite(formants)) or not np.all(np.isfinite(cepstrum)):
            skipped.append(row["filename"])
            continue
        items.append({"filename": row["filename"], "expected": vowel, "formants": formants,
                      "cepstrum": cepstrum, "anchor": len(alias) == 1 and not (
                          set(row["flags"]) & {"abrupt_pitch_change", "clipping", "short_stable_region"})})
    anchors = [row for row in items if row["anchor"]]
    support = Counter(row["expected"] for row in anchors)
    if min(support.get(vowel, 0) for vowel in ENDINGS) < 4:
        return {"status": "insufficient plain CV anchors", "tested": len(items), "skipped": skipped}
    methods = ("formants", "cepstrum")
    correct = {method: Counter() for method in methods}
    for item in anchors:
        for method in methods:
            found, _ = _predict(anchors, item[method], method, item["filename"])
            if found == item["expected"]:
                correct[method][found] += 1
    accuracy = {method: {vowel: round(correct[method][vowel] / support[vowel], 3) for vowel in ENDINGS}
                for method in methods}
    reliable = {vowel for vowel in ENDINGS if all(accuracy[method][vowel] >= 0.75 for method in methods)}
    findings = []
    for item in items:
        expected = item["expected"]
        comparisons = {method: _predict(anchors, item[method], method, item["filename"]) for method in methods}
        alternate = comparisons["formants"][0]
        if alternate == expected or comparisons["cepstrum"][0] != alternate:
            continue
        if not {expected, alternate} <= reliable:
            continue
        distances = {method: [round(scores[expected], 2), round(scores[alternate], 2)]
                     for method, (_, scores) in comparisons.items()}
        if any(d_expected < 2.3 or d_expected < 1.65 * d_alternate
               for d_expected, d_alternate in distances.values()):
            continue
        findings.append({"filename": item["filename"], "expected_vowel": expected,
                         "nearest_vowel": alternate, "distances_expected_alternate": distances})
    return {
        "status": "provisional acoustic screening" if len(reliable) >= 2 else "inconclusive",
        "tested": len(items), "skipped": skipped,
        "anchors_by_vowel": dict(support), "leave_one_out_anchor_accuracy": accuracy, "findings": findings,
        "vowels_meeting_both_accuracy_thresholds": sorted(reliable),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    analysis = args.root / "deliverables" / "sample-analysis.json"
    print(json.dumps(screen(args.root, json.loads(analysis.read_text(encoding="utf-8"))),
                     ensure_ascii=False, indent=2))
