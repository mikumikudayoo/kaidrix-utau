"""Generate independently labeled stress recordings and score artifact detectors."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import tempfile
import wave

import numpy as np
from scipy import signal
from scipy.io import wavfile

RATE_OPTIONS = (16000, 22050, 32000, 44100, 48000)
FORMAT_OPTIONS = ("pcm16", "pcm24", "float32")
FAMILIES = ("あ", "い", "か", "ぱ", "ぎゃ", "し", "ふ", "つ", "ちぇ", "ま", "り", "わ")
ARTIFACTS = {
    "possible_chirp": (("possible_chirp",), ("chirp", "whistle")),
    "possible_handling_or_tap": (("possible_handling_or_tap",), ("click", "rub")),
    "possible_click": (("possible_click",), ("click",)),
    "external_transient": (("external_transient",), ("rustle",)),
    "click_or_rub_combined": (("possible_handling_or_tap", "possible_click"), ("click", "rub")),
}
SECTIONS = {"before": (0.075, 0.18), "sustain": (0.73, 1.27), "after": (1.82, 1.94)}


@dataclass(frozen=True)
class Event:
    label: str
    region: str
    start_s: float
    duration_s: float
    amplitude_db: float = 0
    first_hz: float = 0
    last_hz: float = 0


def smooth_gate(t, start, stop, attack, release):
    on = np.sin(np.clip((t - start) / attack, 0, 1) * np.pi / 2) ** 2
    off = np.sin(np.clip((stop - t) / release, 0, 1) * np.pi / 2) ** 2
    return on * off


def band_noise(rng, count, sr, lo=0, hi=None):
    value = rng.standard_normal(count)
    if hi is None:
        sos = signal.butter(4, lo, fs=sr, btype="highpass", output="sos")
    elif lo == 0:
        sos = signal.butter(4, hi, fs=sr, btype="lowpass", output="sos")
    else:
        sos = signal.butter(4, [lo, hi], fs=sr, btype="bandpass", output="sos")
    v = signal.sosfiltfilt(sos, value)
    return v / max(1e-8, np.std(v))


def source(seed):
    rng = np.random.default_rng(seed)
    sr = RATE_OPTIONS[seed % len(RATE_OPTIONS)]
    encoding = FORMAT_OPTIONS[(seed // 3) % len(FORMAT_OPTIONS)]
    alias = FAMILIES[seed % len(FAMILIES)]
    base_f0 = (107, 143, 197, 247, 262, 330, 404)[seed % 7] * rng.uniform(0.97, 1.03)
    gain_db = rng.uniform(-28, -13)
    gain = 10 ** (gain_db / 20)
    noise_db = rng.uniform(-57, -30)
    t = np.arange(round(2.1 * sr)) / sr
    onset = rng.uniform(0.44, 0.56)
    release = rng.uniform(0.11, 0.26)
    drift_cents = rng.uniform(-165, 165) if seed % 4 == 0 else rng.uniform(-25, 25)
    vibrato = rng.uniform(35, 110) if seed % 5 == 0 else rng.uniform(1, 22)
    format_agc = seed % 7 == 0
    transition = seed % 6 == 0
    pitch_t = base_f0 * 2 ** ((drift_cents * (t - onset) + vibrato * np.sin(
        2 * np.pi * rng.uniform(4.1, 6.6) * t + rng.uniform(-np.pi, np.pi))) / 1200)
    phase = 2 * np.pi * np.cumsum(pitch_t) / sr
    base_formants = np.array((rng.uniform(410, 800), rng.uniform(890, 2500), rng.uniform(2500, 3580), rng.uniform(3600, 4900)))
    formant_offsets = np.array((rng.uniform(-260, 280), rng.uniform(-490, 510), rng.uniform(-470, 410), rng.uniform(-450, 380)))
    movement = np.tanh((t - rng.uniform(0.83, 1.13)) / rng.uniform(0.026, 0.10)) if transition else np.zeros(len(t))
    formants = base_formants[:, None] + formant_offsets[:, None] * movement
    widths = rng.uniform(100, 265, (4, 1))
    weights = np.array([1, rng.uniform(0.45, 0.95), rng.uniform(0.23, 0.65), rng.uniform(0.11, 0.59)])[:, None]
    slope = rng.uniform(0.40, 1.22)
    vowel = np.zeros(len(t))
    for harmonic in range(1, min(int(7150 / base_f0), 42)):
        pitch_harmonic = pitch_t * harmonic
        formant_gain = (weights * np.exp(-0.5 * ((pitch_harmonic - formants) / widths) ** 2)).sum(axis=0)
        amp = (0.17 + formant_gain) / harmonic ** slope
        vowel += amp * np.sin(harmonic * phase + rng.uniform(-np.pi, np.pi))
    vowel /= np.sqrt(np.mean(vowel**2))
    vowel += rng.uniform(0.015, 0.15) * band_noise(rng, len(t), sr, 450, min(sr * 0.46, 7200))
    vowel *= smooth_gate(t, onset, 1.71, rng.uniform(0.038, 0.073), release)
    voice = gain * vowel

    if alias in {"か", "ぱ", "ぎゃ", "つ", "ちぇ"}:
        onset_lag = rng.uniform(0.021, 0.14)
        burst_start = onset - onset_lag
        burst = band_noise(rng, len(t), sr, rng.uniform(700, 1300), min(sr * 0.46, 6600))
        burst_len = rng.uniform(0.007, 0.018)
        voice += gain * rng.uniform(0.15, 0.72) * burst * smooth_gate(
            t, burst_start, burst_start + burst_len, 0.0017, 0.003
        )
        voice += gain * rng.uniform(0.025, 0.22) * burst * smooth_gate(t, burst_start + burst_len, onset + 0.02, 0.012, 0.023)
    if alias in {"し", "ふ", "つ", "ちぇ"}:
        width = rng.uniform(0.10, 0.23) if alias in {"し", "ふ"} else rng.uniform(0.036, 0.082)
        high = band_noise(rng, len(t), sr, 1000 if alias == "ふ" else 2650, min(sr * 0.46, 7200))
        voice += gain * rng.uniform(0.11, 0.55) * high * smooth_gate(t, onset - width, onset + 0.021, 0.024, 0.033)
    if alias in {"ま", "り", "わ", "ぎゃ"}:
        nasal = 0.60 * np.sin(phase) + 0.12 * np.sin(2 * phase)
        voice += gain * nasal * smooth_gate(t, onset - rng.uniform(0.025, 0.10), onset + 0.065, 0.025, 0.04)
    fan_f = rng.uniform(48, 130)
    fan_v = 1 + rng.uniform(0.02, 0.33) * np.sin(2 * np.pi * rng.uniform(0.8, 2.1) * t)
    fan = (0.75 * np.sin(2 * np.pi * fan_f * t) + 0.25 * np.sin(2 * np.pi * (2 * fan_f + 3) * t)) * fan_v
    fan += rng.uniform(0.25, 0.80) * band_noise(rng, len(t), sr, 0, rng.uniform(140, 430))
    fan += rng.uniform(0.08, 0.35) * rng.standard_normal(len(t))
    fan *= 10 ** (noise_db / 20) / np.sqrt(np.mean(fan**2))
    return sr, encoding, alias, base_f0, t, voice, fan, format_agc, transition, onset, pitch_t, gain_db, noise_db


def event_signal(event, t, sr, rng, pitch_t):
    start = event.start_s
    length = event.duration_s
    stop = start + length
    x = np.maximum(0, t - start)
    if event.label in {"chirp", "whistle"}:
        if event.first_hz == 0:
            harmonic = round(event.last_hz)
            f = harmonic * pitch_t
            phase = 2 * np.pi * np.cumsum(f) / sr + 0.39
        else:
            phase = 2 * np.pi * (event.first_hz * x + (event.last_hz - event.first_hz) * x**2 / (2 * length))
        audio = np.sin(phase) * smooth_gate(t, start, stop, length * 0.24, length * 0.31)
    elif event.label == "click":
        # Snap/ring family with fast onset, ultrasonic energy, and varied short impulse widths.
        width = rng.uniform(0.00016, 0.0011)
        audio = np.exp(-0.5 * ((t - (start + width)) / width) ** 2)
        audio -= 0.74 * np.exp(-0.5 * ((t - (start + 2.8 * width)) / (0.94 * width)) ** 2)
        audio += 0.27 * np.sin(2 * np.pi * rng.uniform(1300, 4500) * x) * np.exp(-x / max(0.0005, length / 5)) * (t >= start)
        audio *= (t <= stop)
        if event.first_hz:
            # Sharp electrical/recording impulses and short sparse doublets.
            index = int(round(sr * start))
            audio.fill(0)
            audio[index] = 1.0
            if int(index) % 2 == 0:
                audio[index + 2] = -0.37
    elif event.label == "rub":
        rub = band_noise(rng, len(t), sr, 12, rng.uniform(78, 182))
        rub += 0.18 * band_noise(rng, len(t), sr, 110, 830)
        audio = rub * smooth_gate(t, start, stop, length * 0.28, length * 0.37)
    elif event.label == "rustle":
        noise = band_noise(rng, len(t), sr, 420, min(sr * 0.46, 5300))
        audio = noise * smooth_gate(t, start, stop, length * 0.18, length * 0.3)
    else:
        raise ValueError(f"Unexpected fixture label {event.label}")
    return audio / max(1e-8, np.max(np.abs(audio))) * 10 ** (event.amplitude_db / 20)


def planned_events(mode, seed, base_f0, gain_db, onset):
    rng = np.random.default_rng(seed + 59973)
    if mode in {"clean", "attack-color", "dry-attack-color"}:
        return []
    if mode == "external-rustle":
        return [
            Event("rustle", region, seconds, rng.uniform(0.034, 0.089), gain_db + rng.uniform(3, 12))
            for region, seconds in (("before", .11), ("after", 1.89))
        ]
    labels, region = {
        "click": (("click",), "sustain"),
        "broad-click": (("click",), "sustain"),
        "quiet-click": (("click",), "sustain"),
        "rubbing": (("rub",), "sustain"),
        "chirp": (("chirp",), "sustain"),
        "near-harmonic": (("chirp",), "sustain"),
        "low-whistle": (("whistle",), "sustain"),
        "external": (("click", "chirp", "rub"), "before"),
        "end-noise": (("click", "chirp", "rub"), "after"),
        "mixed": (("chirp", "click", "rub"), "sustain"),
        "short-chirp": (("chirp",), "sustain"),
        "onset-click": (("click",), "onset"),
    }[mode]
    result = []
    for i, label in enumerate(labels):
        if region == "onset":
            start = onset + rng.uniform(-0.035, 0.045)
        elif region == "before":
            start = 0.043 + i * 0.116 + rng.uniform(-0.004, 0.004)
        elif region == "after":
            start = (1.76, 1.88, 2.016)[i] + rng.uniform(-0.004, 0.004)
        elif len(labels) > 1:
            start = 0.72 + i * 0.255 + rng.uniform(-0.014, 0.014)
        else:
            start = rng.uniform(*SECTIONS[region])
        amp = gain_db + rng.uniform(-2, 9)
        if mode == "quiet-click":
            amp = gain_db + rng.uniform(-9, -2)
        if label == "click":
            duration = rng.uniform(0.002, 0.012)
            if mode == "broad-click":
                amp += rng.uniform(3, 11)
            result.append(Event(label, region, start, duration, amp, first_hz=int(mode == "broad-click")))
        elif label == "rub":
            duration = rng.uniform(0.048, 0.14) if region != "after" else rng.uniform(0.046, 0.077)
            result.append(Event(label, region, start, duration, amp - 2))
        else:
            duration = rng.uniform(0.039, 0.111) if mode != "short-chirp" else rng.uniform(0.012, 0.029)
            freq = rng.uniform(2150, 4900)
            end_freq = rng.uniform(155, 710) * (-1 if seed % 2 else 1) + freq
            if mode == "near-harmonic":
                freq, end_freq = 0, int(np.clip(round(rng.uniform(2800, 4100) / base_f0), 4, 23))
            if mode == "low-whistle":
                freq = rng.uniform(840, 1780)
                end_freq = freq + rng.uniform(-115, 115)
            result.append(Event(label, region, start, duration, amp, freq, end_freq))
    return result


def save_audio(path, sr, encoding, data):
    vmax = float(np.max(np.abs(data)))
    data = data / max(1.0, vmax / 0.943)
    if encoding == "float32":
        wavfile.write(path, sr, data.astype(np.float32))
    elif encoding == "pcm16":
        wavfile.write(path, sr, np.round(data * 32767).astype(np.int16))
    else:
        packed = np.round(data * 8388607).astype("<i4").view(np.uint8).reshape(-1, 4)
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 3, sr, 0, "NONE", "not compressed"))
            out.writeframes(np.ascontiguousarray(packed[:, :3]).tobytes())


def evaluate_one(args):
    seed, mode = args
    from audio_analysis import analyze

    sr, encoding, alias, f0, t, voice, fan, agc, transition, onset, pitch_t, gain_db, noise_db = source(seed)
    events = planned_events(mode, seed, f0, gain_db, onset)
    rng = np.random.default_rng(seed + 102491)
    if mode in {"attack-color", "dry-attack-color"}:
        # An opening vocal tract briefly strengthens voice-synchronous harmonics
        # at a formant. There is no independent tone source in this fixture.
        phase = 2 * np.pi * np.cumsum(pitch_t) / sr
        resonant_hz = rng.uniform(2700, 4450)
        band_width = rng.uniform(125, 245)
        resonant = np.zeros(len(t))
        for n in range(4, int(5350 / f0)):
            resonant += np.exp(-0.5*((pitch_t*n-resonant_hz)/band_width)**2) * np.sin(n*phase)
        envelope = smooth_gate(t, onset + 0.065, onset + rng.uniform(0.145, 0.192), 0.018, 0.023)
        voice = voice + resonant * envelope * rng.uniform(0.11, 0.34) * 10 ** (gain_db / 20)
        if mode == "dry-attack-color":
            fan = fan * 0.2
    audio = voice + fan
    for event in events:
        audio += event_signal(event, t, sr, rng, pitch_t)
    if agc:
        # Smooth compression with an independent mild gain modulation.
        knee = 2.5 * 10 ** (gain_db / 20)
        audio = np.tanh(audio / knee) * knee * (1 + 0.16 * np.sin(2 * np.pi * 1.7 * t))
    with tempfile.TemporaryDirectory() as temporary:
        wav_path = Path(temporary) / (alias + ".wav")
        save_audio(wav_path, sr, encoding, audio)
        result = analyze(wav_path, alias)
    return {
        "seed": seed, "mode": mode, "sample_rate_hz": sr, "format": encoding,
        "alias": alias, "source_f0_hz": float(f0), "gain_db": float(gain_db),
        "noise_db": float(noise_db), "compressed": agc, "vowel_transition": transition,
        "true_vowel_onset_s": float(onset), "events": [asdict(event) for event in events],
        "returned_artifacts": result["artifacts"], "returned_flags": result["flags"],
        "median_f0_hz": result.get("median_f0_hz"), "returned_vowel_onset_s": result.get("vowel_onset_s"),
    }


def score(rows):
    result = {}
    for detector, (kinds, labels) in ARTIFACTS.items():
        overall = Counter()
        strata = {label: Counter() for label in labels}
        modes = {}
        for row in rows:
            events = [e for e in row["events"] if e["label"] in labels]
            found = [p for p in row["returned_artifacts"] if p["kind"] in kinds]
            candidates = []
            for j, prediction in enumerate(found):
                midpoint = (prediction["start_s"] + prediction["end_s"]) * 0.5
                for i, event in enumerate(events):
                    start, end = event["start_s"], event["start_s"] + event["duration_s"]
                    duration = prediction["end_s"] - prediction["start_s"]
                    # Correct labels alone are insufficient. Enforce localization.
                    if start - .032 <= midpoint <= end + .032 and duration < max(.21, 2 * event["duration_s"]):
                        candidates.append((abs(midpoint - (start + end) * 0.5), i, j))
            matched_events = set()
            matched_predictions = set()
            for _, i, j in sorted(candidates):
                if i not in matched_events and j not in matched_predictions:
                    matched_events.add(i)
                    matched_predictions.add(j)
            counts = dict(
                tp=len(matched_events), fn=len(events) - len(matched_events), fp=len(found) - len(matched_predictions),
                negative_recordings=int(not events), false_positive_negative_recordings=int(not events and bool(found)),
            )
            overall.update(counts)
            modes.setdefault(row["mode"], Counter()).update(counts)
            for i, event in enumerate(events):
                strata[event["label"]].update({"targeted": 1, "matched": int(i in matched_events)})
                subtype = event["label"] + ":" + event["region"]
                strata.setdefault(subtype, Counter()).update({"targeted": 1, "matched": int(i in matched_events)})
        summary = dict(overall)
        predictions = overall["tp"] + overall["fp"]
        summary["precision"] = overall["tp"] / predictions if predictions else None
        summary["recall"] = overall["tp"] / max(1, overall["tp"] + overall["fn"])
        summary["false_positive_rate_negative_recordings"] = overall["false_positive_negative_recordings"] / max(1, overall["negative_recordings"])
        summary["strata"] = strata
        summary["modes"] = modes
        result[detector] = summary
    return result


def cases(per_mode, selected_modes=None):
    modes = (
        "clean", "attack-color", "dry-attack-color", "click", "broad-click", "quiet-click",
        "rubbing", "chirp", "near-harmonic", "low-whistle", "external", "end-noise", "mixed",
        "short-chirp", "onset-click", "external-rustle",
    )
    if selected_modes and not set(selected_modes).issubset(modes):
        raise ValueError("Unknown fixture mode")
    return [(18103 + replicate, mode) for mode in modes for replicate in range(per_mode)
            if not selected_modes or mode in selected_modes]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("implementation", type=Path, help="Directory containing audio_analysis.py")
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-mode", type=int, default=28)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--mode", action="append", help="Run only named fixture modes")
    args = parser.parse_args()
    sys.path.insert(0, str(args.implementation.resolve()))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(evaluate_one, cases(args.per_mode, args.mode)))
    payload = dict(corpus_size=len(rows), detectors=score(rows), records=rows)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for key, value in payload["detectors"].items():
        print(key, {name: val for name, val in value.items() if name not in {"modes", "strata"}})


if __name__ == "__main__":
    main()
