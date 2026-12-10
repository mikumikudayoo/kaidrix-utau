"""Synthetic onset fixtures with known landmarks, for comparing analysis versions on identical input.

  python fixture_matrix.py generate DIR
  python fixture_matrix.py evaluate DIR --code CODE_DIR --out RESULT.json
  python fixture_matrix.py compare OLD.json NEW.json

generate writes one WAV per (consonant type, F0) and truth.json with the true
consonant and vowel onsets. evaluate runs analyze(), make_oto() and restore()
from CODE_DIR (for example a checkout of an older commit) on those files, so
two versions see exactly the same audio. compare prints where each version puts
the vowel relative to the true vowel onset. A positive "vowel late" value means
the oto beat (offset + preutterance) lands before the vowel, so the note starts
on the consonant and the vowel arrives that many ms after the beat.

Only synthetic audio is used. The fixtures are simple source-filter models, so
they test landmark logic, not how a particular voice sounds.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import signal

TOTAL_S = 2.4
VOWEL_AT = 0.72
VOWEL_END = 2.1
F0S = (150, 250, 400)


def _hiss(rng, n, low, high, rate):
    band = signal.butter(4, (low, high), fs=rate, btype="bandpass", output="sos")
    x = signal.sosfilt(band, rng.standard_normal(n))
    return x / np.std(x)


def _burst(t, at, peak):
    return peak * np.exp(-np.clip(t - at, 0, None) / 0.002) * (t >= at) * np.sign(np.sin(2 * np.pi * 1800 * (t - at)))


def build(case: str, f0: float, seed: int = 7):
    """Return (alias, audio, true consonant onset s or None, true vowel onset s)."""
    import synthetic_voice as sv

    rng = np.random.default_rng(seed)
    rate = sv.RATE
    t = sv.timeline(TOTAL_S)
    kind = {"approximant-w": "a", "approximant-y": "a", "palatalized": "a"}.get(case, "a")
    rise = 0.15 if case == "gradual-vowel" else 0.012
    audio = sv.place(TOTAL_S, VOWEL_AT, sv.vowel(VOWEL_END - VOWEL_AT, f0, rng, kind, peak=0.12))
    audio *= sv.envelope(t, VOWEL_AT, VOWEL_END, rise, 0.25)
    audio += sv.fan(len(t), rng, 0.0015)

    def bar(start, end, peak=0.03, cutoff=400):
        piece = sv.place(TOTAL_S, start, sv.voice_bar(end - start + 0.01, f0, rng, peak, cutoff))
        return piece * sv.envelope(t, start, end + 0.01, 0.012, 0.012)

    def noise(start, end, low, high, level, rise=0.01):
        return level * _hiss(rng, len(t), low, high, rate) * sv.envelope(t, start, end, rise, 0.01)

    def glide(start, end, vowel_kind, peak):
        piece = sv.place(TOTAL_S, start, sv.vowel(end - start + 0.02, f0, rng, vowel_kind, peak=peak))
        return piece * sv.envelope(t, start, end + 0.02, 0.015, 0.02)

    if case == "gradual-vowel":
        return "あ", audio, None, VOWEL_AT
    if case == "voiced-fricative-long":
        c = VOWEL_AT - 0.15
        audio += bar(c, VOWEL_AT) + noise(c, VOWEL_AT + 0.005, 3800, 9000, 0.004, 0.015)
        return "ず", audio, c, VOWEL_AT
    if case == "voiced-fricative-short":
        c = VOWEL_AT - 0.08
        audio += bar(c, VOWEL_AT) + noise(c, VOWEL_AT + 0.005, 3800, 9000, 0.004, 0.015)
        return "ざ", audio, c, VOWEL_AT
    if case == "voiceless-affricate":
        c = VOWEL_AT - 0.09
        audio += _burst(t, c, 0.05) + noise(c + 0.002, VOWEL_AT, 3000, 8000, 0.02)
        return "ち", audio, c, VOWEL_AT
    if case == "voiced-affricate":
        c = VOWEL_AT - 0.12
        audio += bar(c, VOWEL_AT) + _burst(t, VOWEL_AT - 0.06, 0.03) + noise(VOWEL_AT - 0.058, VOWEL_AT, 3000, 8000, 0.008)
        return "じ", audio, c, VOWEL_AT
    if case == "weak-aspiration-stop":
        c = VOWEL_AT - 0.03
        audio += _burst(t, c, 0.02) + noise(c + 0.002, VOWEL_AT, 800, 6000, 0.002)
        return "か", audio, c, VOWEL_AT
    if case == "long-vot-stop":
        c = VOWEL_AT - 0.08
        audio += _burst(t, c, 0.05) + noise(c + 0.002, VOWEL_AT, 800, 6000, 0.006)
        return "ぱ", audio, c, VOWEL_AT
    if case == "prevoiced-stop":
        c = VOWEL_AT - 0.10
        audio += bar(c, VOWEL_AT - 0.008) + _burst(t, VOWEL_AT - 0.008, 0.03)
        return "が", audio, c, VOWEL_AT
    if case == "nasal":
        c = VOWEL_AT - 0.08
        audio += bar(c, VOWEL_AT, peak=0.04, cutoff=500)
        return "な", audio, c, VOWEL_AT
    if case == "approximant-w":
        c = VOWEL_AT - 0.07
        audio += glide(c, VOWEL_AT, "u", 0.06)
        return "わ", audio, c, VOWEL_AT
    if case == "approximant-y":
        c = VOWEL_AT - 0.07
        audio += glide(c, VOWEL_AT, "i", 0.06)
        return "や", audio, c, VOWEL_AT
    if case == "palatalized":
        c = VOWEL_AT - 0.08
        audio += _burst(t, c, 0.04) + noise(c + 0.002, c + 0.025, 1500, 7000, 0.004) + glide(c + 0.025, VOWEL_AT, "i", 0.05)
        return "きゃ", audio, c, VOWEL_AT
    raise ValueError(case)


CASES = ("gradual-vowel", "voiced-fricative-long", "voiced-fricative-short", "voiceless-affricate", "voiced-affricate",
         "weak-aspiration-stop", "long-vot-stop", "prevoiced-stop", "nasal", "approximant-w", "approximant-y", "palatalized")


def rumble_fixture(f0: float, rumble_db: float, seed: int = 11):
    """A plain vowel with low-passed noise below the fundamental, as from handling or a desk."""
    import synthetic_voice as sv

    rng = np.random.default_rng(seed)
    t = sv.timeline(TOTAL_S)
    vowel = sv.place(TOTAL_S, VOWEL_AT, sv.vowel(VOWEL_END - VOWEL_AT, f0, rng, "o", peak=0.12)) * sv.envelope(t, VOWEL_AT, VOWEL_END, 0.03, 0.25)
    low = signal.sosfilt(signal.butter(4, 80, fs=sv.RATE, output="sos"), rng.standard_normal(len(t)))
    stable = (t > 0.9) & (t < 1.9)
    low *= np.std(vowel[stable]) / np.std(low) * 10 ** (rumble_db / 20)
    return "お", vowel + low


def generate(directory: Path) -> None:
    import synthetic_voice as sv

    directory.mkdir(parents=True, exist_ok=True)
    truth = {}
    for case in CASES:
        for f0 in F0S:
            alias, audio, consonant, vowel = build(case, f0)
            name = f"{case}-{f0}.wav"
            sv.write(directory / name, audio)
            truth[name] = {"case": case, "f0": f0, "alias": alias, "consonant_onset_s": consonant, "vowel_onset_s": vowel, "kind": "onset"}
    for f0 in (150, 250):
        for level in (-30, -6, 0):
            alias, audio = rumble_fixture(f0, level)
            name = f"rumble-{f0}-{level:+d}dB.wav"
            sv.write(directory / name, audio)
            truth[name] = {"case": "sub-f0 rumble", "f0": f0, "alias": alias, "rumble_db": level, "kind": "rumble"}
    (directory / "truth.json").write_text(json.dumps(truth, indent=1, ensure_ascii=False), encoding="utf-8")


def _band_db(x, rate, low, high):
    f, p = signal.welch(x, rate, nperseg=8192)
    m = (f >= low) & (f <= high)
    return 10 * np.log10(np.sum(p[m]) + 1e-20)


def evaluate(directory: Path, code: Path) -> dict:
    sys.path.insert(0, str(code.resolve()))
    for module in ("audio_analysis", "voicebank", "restoration", "synthetic_voice"):
        sys.modules.pop(module, None)
    analysis = importlib.import_module("audio_analysis")
    voicebank = importlib.import_module("voicebank")
    restoration = importlib.import_module("restoration")
    from scipy.io import wavfile

    truth = json.loads((directory / "truth.json").read_text(encoding="utf-8"))
    results = {}
    out_dir = directory / f"restored-{code.resolve().name}"
    out_dir.mkdir(exist_ok=True)
    for name, item in truth.items():
        row = analysis.analyze(directory / name, item["alias"])
        if item["kind"] == "onset":
            oto = voicebank.make_oto({**row, "alias": item["alias"]})
            beat = (oto.offset_ms + oto.preutterance_ms) / 1000
            results[name] = {**item, "measured_consonant_s": row.get("consonant_onset_s"), "measured_vowel_s": row.get("vowel_onset_s"),
                             "offset_ms": oto.offset_ms, "preutterance_ms": oto.preutterance_ms,
                             "vowel_late_ms": round(1000 * (item["vowel_onset_s"] - beat), 1)}
        else:
            destination = out_dir / name
            info = restoration.restore(directory / name, destination, row, {"denoise": False})
            rate, before = wavfile.read(directory / name)
            _, after = wavfile.read(destination)
            before = before.astype(float) / 32768
            after = after.astype(float) / 32768
            f0 = item["f0"]
            results[name] = {**item, "actions": info.get("restoration_actions") or info.get("actions"),
                             "rumble_change_db": round(_band_db(after, rate, 20, 0.4 * f0) - _band_db(before, rate, 20, 0.4 * f0), 1),
                             "voice_change_db": round(_band_db(after, rate, 0.8 * f0, 8000) - _band_db(before, rate, 0.8 * f0, 8000), 2)}
    return results


def compare(old: dict, new: dict) -> str:
    lines = ["| fixture | F0 | old vowel late (ms) | new vowel late (ms) | old pre (ms) | new pre (ms) |", "|---|---|---|---|---|---|"]
    for name, n in new.items():
        if n["kind"] != "onset":
            continue
        o = old[name]
        lines.append(f"| {n['case']} ({n['alias']}) | {n['f0']} | {o['vowel_late_ms']:+.0f} | {n['vowel_late_ms']:+.0f} | {o['preutterance_ms']:.0f} | {n['preutterance_ms']:.0f} |")
    lines += ["", "| rumble fixture | old rumble change (dB) | new rumble change (dB) | old voice change (dB) | new voice change (dB) |", "|---|---|---|---|---|"]
    for name, n in new.items():
        if n["kind"] != "rumble":
            continue
        o = old[name]
        lines.append(f"| {n['f0']} Hz voice, rumble {n['rumble_db']:+d} dB | {o['rumble_change_db']:+.1f} | {n['rumble_change_db']:+.1f} | {o['voice_change_db']:+.2f} | {n['voice_change_db']:+.2f} |")
    within = lambda r: sum(1 for v in r.values() if v["kind"] == "onset" and abs(v["vowel_late_ms"]) <= 30)
    total = sum(1 for v in new.values() if v["kind"] == "onset")
    lines += ["", f"Vowel within 30 ms of the beat: old {within(old)}/{total}, new {within(new)}/{total}."]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate"); g.add_argument("directory", type=Path)
    e = sub.add_parser("evaluate"); e.add_argument("directory", type=Path); e.add_argument("--code", type=Path, default=Path(__file__).parent)
    e.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare"); c.add_argument("old", type=Path); c.add_argument("new", type=Path)
    a = parser.parse_args()
    if a.command == "generate":
        generate(a.directory)
    elif a.command == "evaluate":
        a.out.write_text(json.dumps(evaluate(a.directory, a.code), indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    else:
        print(compare(json.loads(a.old.read_text(encoding="utf-8")), json.loads(a.new.read_text(encoding="utf-8"))))


if __name__ == "__main__":
    main()
