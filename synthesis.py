"""Build Japanese CV USTX tests and run the OpenUtau Worldline Classic resampler."""

from __future__ import annotations

import argparse
import copy
import ctypes as C
import hashlib
import json
import math
import platform
import re
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfiltfilt

from voicebank import is_breath

ENGINE_TAG = "build/0.1.539"
ENGINE_URL = (
    "https://raw.githubusercontent.com/openutau/OpenUtau/"
    f"{ENGINE_TAG}/runtimes/linux-x64/native/libworldline.so"
)
ENGINE_SHA256 = "33a4123188bcf7b0b8fec4ae6c5bf882fb16b1aaa5aec6cd3391eccb5a69c490"
RATE = 44100
HOP = 256
TEMPO = 112
TICKS_PER_BEAT = 480
UNPITCHED = {"息", "br", "breath", "っ", "cl"}
SILENCE_FLOOR = 1e-10
FRQ_HEADER = struct.Struct("<8sid16si")
PROBE_DURATION_MS = 160


class SynthRequest(C.Structure):
    """ABI declared by OpenUtau Core/Render/Worldline.cs at ENGINE_TAG."""

    _fields_ = [
        ("sample_fs", C.c_int),
        ("sample_length", C.c_int),
        ("sample", C.c_void_p),
        ("frq_length", C.c_int),
        ("frq", C.c_void_p),
        ("tone", C.c_int),
        ("con_vel", C.c_double),
        ("offset", C.c_double),
        ("required_length", C.c_double),
        ("consonant", C.c_double),
        ("cut_off", C.c_double),
        ("volume", C.c_double),
        ("modulation", C.c_double),
        ("tempo", C.c_double),
        ("pitch_bend_length", C.c_int),
        ("pitch_bend", C.c_void_p),
        ("flag_g", C.c_int),
        ("flag_O", C.c_int),
        ("flag_P", C.c_int),
        ("flag_Mt", C.c_int),
        ("flag_Mb", C.c_int),
        ("flag_Mv", C.c_int),
    ]


@dataclass(frozen=True)
class Oto:
    wav: Path
    offset: float
    consonant: float
    cutoff: float
    preutter: float
    overlap: float


@dataclass(frozen=True)
class Note:
    position: int
    duration: int
    tone: int
    lyric: str


def read_oto(bank: Path) -> dict[str, Oto]:
    aliases = {}
    for oto_path in sorted(bank.rglob("oto.ini")):
        for number, line in enumerate(oto_path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            filename, separator, values = line.partition("=")
            parts = values.split(",")
            if not separator or len(parts) != 6:
                raise ValueError(f"Invalid oto line {number} in {oto_path}")
            alias, *timing = parts
            if alias in aliases:
                raise ValueError(f"Duplicate oto alias {alias!r}")
            wav = (oto_path.parent / filename).resolve()
            if not wav.is_relative_to(bank.resolve()) or not wav.is_file():
                raise ValueError(f"Missing or out-of-bank WAV for {alias!r}: {filename}")
            numeric = list(map(float, timing))
            if not np.all(np.isfinite(numeric)):
                raise ValueError(f"Non-finite oto timing for {alias!r}")
            aliases[alias] = Oto(wav, *numeric)
    if not aliases:
        raise ValueError(f"No aliases found in {bank}")
    return aliases


def primary_aliases(aliases: dict[str, Oto]) -> list[str]:
    selected = {}
    for alias, timing in aliases.items():
        source_stem = timing.wav.stem
        previous = selected.get(timing.wav)
        if previous is None or alias == source_stem or (
            not KANA.fullmatch(previous) and KANA.fullmatch(alias)
        ):
            selected[timing.wav] = alias
    return sorted(selected.values())


@lru_cache(maxsize=192)
def decode(path: Path, size: int, modified_ns: int, changed_ns: int, inode: int) -> np.ndarray:
    # The stat fields invalidate cached PCM when a replacement preserves its mtime.
    rate, raw = wavfile.read(path)
    if raw.ndim > 1:
        raw = raw[:, 0]  # OpenUtau's ToMono(1, 0)
    data = raw.astype(np.float64)
    if raw.dtype.kind == "u":
        center = (np.iinfo(raw.dtype).max + 1) / 2
        data = (data - center) / center
    if raw.dtype.kind == "i":
        data /= -float(np.iinfo(raw.dtype).min)
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        data = resample_poly(data, RATE // divisor, rate // divisor)
    if data.size < RATE // 20 or not np.all(np.isfinite(data)):
        raise ValueError(f"Invalid audio for synthesis: {path}")
    return np.ascontiguousarray(data)


def read_audio(path: Path) -> np.ndarray:
    stat = path.stat()
    return decode(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)


@lru_cache(maxsize=32)
def pitch_filter(cutoff: int) -> np.ndarray:
    return butter(5, cutoff, fs=RATE, btype="highpass", output="sos")


def frequency_path(wav: Path) -> Path:
    return wav.with_name(f"{wav.stem}_{wav.suffix[1:]}.frq")


def is_unpitched(alias: str) -> bool:
    """Breaths and the geminate closure have no F0 to analyze or render."""
    base = re.sub(r"_alt\d+$", "", alias)
    return base in UNPITCHED or is_breath(base)


def pitched_wavs(aliases: dict[str, "Oto"]) -> set[Path]:
    """WAVs that should carry FRQ data: no alias of the file is unpitched."""
    by_wav: dict[Path, list[str]] = {}
    for alias, oto in aliases.items():
        by_wav.setdefault(oto.wav, []).append(alias)
    return {wav for wav, labels in by_wav.items() if not any(is_unpitched(a) for a in labels)}


def parse_freq(raw: bytes) -> tuple[int, float, np.ndarray]:
    if len(raw) < FRQ_HEADER.size:
        raise ValueError("FREQ0003 data shorter than header")
    magic, hop, mean, padding, count = FRQ_HEADER.unpack_from(raw)
    if (magic, hop, padding) != (b"FREQ0003", HOP, bytes(16)):
        raise ValueError("Unexpected FREQ0003 magic, hop size, or padding")
    if count <= 0 or len(raw) != FRQ_HEADER.size + count * 16:
        raise ValueError("FREQ0003 length mismatch")
    values = np.frombuffer(raw, dtype="<f8", offset=FRQ_HEADER.size).reshape(count, 2)
    if not np.all(np.isfinite(values)) or np.any(values < 0) or not np.isfinite(mean):
        raise ValueError("Invalid pitch or amplitude in FREQ0003 data")
    voiced = values[:, 0][values[:, 0] > 0]
    if not np.isclose(mean, voiced.mean() if voiced.size else 0):
        raise ValueError("FREQ0003 average pitch disagrees with voiced frames")
    return hop, mean, values


def frequency_amplitude(audio: np.ndarray) -> np.ndarray:
    # The pinned pYIN wrapper shifts its estimate by one hop and drops that frame.
    count = audio.size // HOP - 1
    blocks = audio[:count * HOP].reshape(count, HOP)
    return np.mean(np.abs(blocks), axis=1) * 32768


def verify_frequency_source(raw: bytes, audio: np.ndarray) -> tuple[int, float, np.ndarray]:
    hop, mean, values = parse_freq(raw)
    amplitude = frequency_amplitude(audio)
    if values.shape[0] != amplitude.size or not np.allclose(
        values[:, 1], amplitude, rtol=1e-8, atol=1e-8,
    ):
        raise ValueError("FREQ0003 frame count or amplitude does not match its WAV")
    return hop, mean, values


class Worldline:
    def __init__(self, library: Path, *, peak_compensation: int = 86):
        if platform.system() != "Linux" or platform.machine() not in {"x86_64", "amd64"}:
            raise RuntimeError("The headless Worldline harness requires Linux x86-64")
        digest = hashlib.sha256(library.read_bytes()).hexdigest()
        if digest != ENGINE_SHA256:
            raise RuntimeError(f"Worldline binary differs from pinned SHA-256: {digest}")
        if not 0 <= peak_compensation <= 100:
            raise ValueError("Worldline peak compensation must be in 0–100")
        self.peak_compensation = peak_compensation
        self.lib = C.CDLL(str(library.resolve()))
        stdlib = C.CDLL("libstdc++.so.6")
        self.delete_array = getattr(stdlib, "_ZdaPv")
        self.delete_array.argtypes = [C.c_void_p]
        self.delete_array.restype = None
        self.lib.F0.argtypes = [
            C.c_void_p, C.c_int, C.c_int, C.c_double, C.c_int, C.POINTER(C.c_void_p)
        ]
        self.lib.F0.restype = C.c_int
        self.lib.Resample.argtypes = [C.POINTER(SynthRequest), C.POINTER(C.c_void_p)]
        self.lib.Resample.restype = C.c_int

    def take_native(self, buffer: C.c_void_p, count: int, dtype: type) -> np.ndarray:
        if not buffer or count < 1:
            if buffer:
                self.delete_array(buffer)
            raise ValueError("Worldline returned an empty result")
        try:
            return np.ctypeslib.as_array(C.cast(buffer, C.POINTER(dtype)), shape=(count,)).copy()
        finally:
            # Both of these exports allocate a primitive C++ array with new[].
            self.delete_array(buffer)

    def f0(self, audio: np.ndarray, hop: int = HOP, method: int = 2) -> np.ndarray:
        samples = np.ascontiguousarray(audio, dtype=np.float32)
        buffer = C.c_void_p()
        count = self.lib.F0(
            samples.ctypes.data, samples.size, RATE, hop * 1000 / RATE, method, C.byref(buffer)
        )
        result = self.take_native(buffer, count, C.c_double)
        if np.any(~np.isfinite(result)):
            raise ValueError("Worldline returned non-finite pitch values")
        return np.maximum(result, 0)

    def render(self, oto: Oto, tone: int, length_ms: float, *, consonant_velocity: int = 100) -> np.ndarray:
        audio = read_audio(oto.wav)
        frq_file = frequency_path(oto.wav)
        frq_data = frq_file.read_bytes() if frq_file.exists() else b""
        if frq_data:
            verify_frequency_source(frq_data, audio)
        frq = C.create_string_buffer(frq_data)
        source_end = oto.offset - oto.cutoff if oto.cutoff < 0 else audio.size * 1000 / RATE - oto.cutoff
        if not 0 <= oto.offset <= source_end <= audio.size * 1000 / RATE + 0.05:
            raise ValueError(f"Oto outside WAV bounds: {oto.wav.name}")
        required_ms = math.ceil(max(length_ms, oto.consonant) / 50 + 0.5) * 50
        pitch_steps = math.ceil(required_ms * TEMPO * TICKS_PER_BEAT / 300000) + 1
        bend = np.zeros(pitch_steps, dtype=np.int32)
        request = SynthRequest(
            RATE, audio.size, audio.ctypes.data, len(frq_data), C.addressof(frq),
            tone, consonant_velocity, oto.offset, required_ms, oto.consonant, oto.cutoff, 100, 0, TEMPO,
            bend.size, bend.ctypes.data, 0, 0, self.peak_compensation, 0, 0, 100,
        )
        buffer = C.c_void_p()
        count = self.lib.Resample(C.byref(request), C.byref(buffer))
        result = self.take_native(buffer, count, C.c_float)
        required_samples = round(length_ms * RATE / 1000)
        if result.size < required_samples or np.any(~np.isfinite(result)):
            raise ValueError(f"Worldline output too short or invalid for {oto.wav.name}")
        return result[:required_samples].copy()


def make_frequency_data(
    engine: Worldline, aliases: dict[str, Oto], refresh: bool = False,
    analysis: dict[str, dict] | None = None,
) -> list[dict]:
    by_wav: dict[Path, list[str]] = {}
    for alias, oto in aliases.items():
        by_wav.setdefault(oto.wav, []).append(alias)
    result = []
    for wav, labels in by_wav.items():
        if any(is_unpitched(alias) for alias in labels):
            continue
        path = frequency_path(wav)
        audio = read_audio(wav)
        row = (analysis or {}).get(wav.name, {})
        reference = row.get("median_f0_hz")
        highpass = min(150, max(50, round(reference * 0.65))) if reference else 150
        verified = None
        if not refresh:
            try:
                source_stat = wav.stat()
                if path.stat().st_mtime_ns > max(source_stat.st_mtime_ns, source_stat.st_ctime_ns):
                    verified = verify_frequency_source(path.read_bytes(), audio)
            except (OSError, ValueError):
                pass
        if verified is None:
            filtered = sosfiltfilt(pitch_filter(highpass), audio)
            pitch = engine.f0(filtered)
            centers = np.arange(pitch.size) * HOP
            radius = RATE // 100
            left = np.clip(centers - radius, 0, filtered.size)
            right = np.clip(centers + radius, 0, filtered.size)
            energy = np.r_[0.0, np.cumsum(filtered ** 2)]
            local_rms = np.sqrt(np.maximum(
                (energy[right] - energy[left]) / np.maximum(right - left, 1), 0,
            ))
            threshold = 0.015 * np.percentile(local_rms, 90)
            pitch[local_rms < max(threshold, 1e-6)] = 0.0
            if not np.count_nonzero(pitch):
                result.append({"wav": wav.name, "status": "no voiced frames"})
                path.unlink(missing_ok=True)
                continue
            amplitude = frequency_amplitude(audio)
            if len(amplitude) != len(pitch):
                raise ValueError(f"Pinned Worldline returned an unexpected pitch frame count: {wav.name}")
            average_f0 = float(pitch[pitch > 0].mean())
            payload = (
                FRQ_HEADER.pack(b"FREQ0003", HOP, average_f0, bytes(16), pitch.size)
                + np.column_stack((pitch, amplitude)).astype("<f8").tobytes()
            )
            temp = path.with_suffix(".frq.tmp")
            verified = verify_frequency_source(payload, audio)
            temp.write_bytes(payload)
            temp.replace(path)
        _, avg_f0, frames = verified
        stats = {
            "wav": wav.name, "file": path.name, "frames": len(frames),
            "average_f0_hz": round(avg_f0, 3), "status": "validated",
        }
        start, end = row.get("stable_start_s"), row.get("stable_end_s")
        if start is not None and end is not None:
            stable = frames[round(start * RATE / HOP):round(end * RATE / HOP), 0]
            valid = stable[stable > 0]
            stats["stable_voiced_fraction"] = round(valid.size / max(stable.size, 1), 4)
            if valid.size:
                stable_median = float(np.median(valid))
                stats["stable_median_f0_hz"] = round(stable_median, 3)
                if reference:
                    stats["stable_f0_difference_from_analysis_cents"] = round(
                        1200 * math.log2(stable_median / reference), 3
                    )
        result.append(stats)
    return result


KANA = re.compile(r"[ぁ-ゖー]+|息")
VOWELS = list("あいうえお")


def choose(available: set[str], desired: list[str]) -> list[str]:
    return [alias for alias in desired if alias in available]


def sequential(items: list[tuple[str, int, int, int]], start: int = 480) -> list[Note]:
    notes = []
    position = start
    for alias, tone, duration, gap in items:
        notes.append(Note(position, duration, tone, alias))
        position += duration + gap
    return notes


# OpenUtau 0.1.539 dereferences note.pitch and note.vibrato while validating a
# loaded project, so a note without them fails to load. Two flat points 5 ms
# either side of the note start and a zero-length vibrato add no portamento or
# vibrato of their own.
NOTE_PITCH = {"data": [{"x": -5, "y": 0, "shape": "io"}, {"x": 5, "y": 0, "shape": "io"}], "snap_first": True}
NOTE_VIBRATO = {"length": 0, "period": 175, "depth": 25, "in": 10, "out": 10, "shift": 0, "drift": 0, "vol_link": 0}


def ustx_note(note: Note) -> dict:
    # Fresh copies, so the YAML has no anchors or aliases.
    return vars(note) | {"pitch": copy.deepcopy(NOTE_PITCH), "vibrato": dict(NOTE_VIBRATO)}


def write_ustx(path: Path, title: str, sections: dict[str, list[Note]]) -> None:
    parts = []
    position = 0
    for label, notes in sections.items():
        if not notes:
            continue
        end = notes[-1].position + notes[-1].duration
        duration = math.ceil((end + 240) / 1920) * 1920
        parts.append({
            "name": label,
            "track_no": 0,
            "position": position,
            "duration": duration,
            "notes": [ustx_note(note) for note in notes],
        })
        position += duration
    project = {
        "name": title,
        "comment": "Private Kaidrix Japanese CV test. Default phonemizer maps each lyric to its oto alias.",
        "ustx_version": "0.6",
        "time_signatures": [{"bar_position": 0, "beat_per_bar": 4, "beat_unit": 4}],
        "tempos": [{"position": 0, "bpm": TEMPO}],
        "tracks": [{
            "singer": "Kaidrix",
            "phonemizer": "OpenUtau.Core.DefaultPhonemizer",
            "renderer_settings": {"renderer": "CLASSIC", "resampler": "worldline"},
            "track_name": "Kaidrix",
        }],
        "voice_parts": parts,
        "wave_parts": [],
    }
    path.write_text(yaml.safe_dump(project, allow_unicode=True, sort_keys=False), encoding="utf-8")


def make_tests(output_dir: Path, alias_map: list[str]) -> dict[str, list[Note]]:
    available = set(alias_map)
    if not available:
        raise ValueError("No aliases available for test project")
    ordered = sorted(available, key=lambda a: (is_unpitched(a), a))
    coverage = sequential([(alias, 60, 360, 300) for alias in ordered])
    vowels = sequential([
        (alias, tone, duration, 180)
        for tone, duration in [(57, 960), (60, 1440), (64, 960)]
        for alias in choose(available, VOWELS)
    ])
    transitions = sequential([
        (alias, 60 + i % 4, 240, 0)
        for i, alias in enumerate(choose(
            available,
            list("あかあたあさあはあがあだあざあばあぱあまなやらわんあ") + ["ちゃ", "あ", "きゃ", "あ"],
        ))
    ])
    rapid = sequential([
        (alias, 59 + i % 4, 120, 0)
        for i, alias in enumerate(choose(
            available, list("たたたたかかかかささささぱぱぱぱららららまみむめも"),
        ))
    ])
    for pitch in (57, 59, 60, 62, 64, 65):
        last_end = rapid[-1].position + rapid[-1].duration + 240 if rapid else 480
        group = [(alias, pitch, length, 120) for alias, length in zip(
            choose(available, ["か", "な", "し", "へ", "お"]), [120, 240, 360, 480, 720],
        )]
        rapid.extend(sequential(group, last_end))
    melody_score = [
        ("あ", 60, 240, 0), ("さ", 62, 240, 0), ("の", 64, 480, 0),
        ("そ", 62, 240, 0), ("ら", 60, 240, 0), ("に", 57, 480, 240),
        ("ひ", 59, 240, 0), ("か", 60, 480, 0), ("り", 64, 240, 0),
        ("が", 65, 240, 0), ("さ", 64, 480, 0), ("す", 62, 480, 0),
        ("か", 60, 240, 0), ("ぜ", 62, 240, 0), ("が", 64, 240, 0),
        ("う", 65, 240, 0), ("た", 64, 360, 0), ("う", 60, 960, 0),
    ]
    # Leave a rest where the actual singer lacks a mora instead of swapping syllables.
    score = sequential(melody_score)
    melody = [note for note in score if note.lyric in available]
    sections = {
        "coverage": coverage,
        "sustained-vowels": vowels,
        "consonant-transitions": transitions,
        "rapid-and-repeated": rapid,
        "test-melody": melody,
    }
    output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_ustx(output_dir / "kaidrix-test.ustx", "Kaidrix CV test", sections)
    return sections


def ticks_to_ms(ticks: int) -> float:
    return ticks * 60000 / (TEMPO * TICKS_PER_BEAT)


def time_to_samples(time_ms: float) -> int:
    return round(time_ms * RATE / 1000)


def dbfs(audio: np.ndarray) -> float | None:
    if not audio.size:
        return None
    return round(20 * math.log10(max(np.sqrt(np.mean(audio ** 2)), 1e-10)), 3)


def measure_note(
    engine: Worldline, note: Note, audio: np.ndarray, lead: float, duration: float,
) -> dict:
    expected_f0 = 440 * 2 ** ((note.tone - 69) / 12)
    center = audio[
        time_to_samples(lead + min(45, duration * 0.25)):
        time_to_samples(lead + min(45, duration * 0.25) + min(PROBE_DURATION_MS, duration * 0.55))
    ]
    pitch = None
    voiced_ratio = None
    pitch_span = None
    pitch_step = None
    if center.size >= time_to_samples(55) and not is_unpitched(note.lyric):
        analysis_audio = sosfiltfilt(pitch_filter(145), center)
        track = engine.f0(analysis_audio, method=0)
        voiced = track[track > 0]
        if voiced.size < 0.3 * track.size:
            alternate = engine.f0(analysis_audio, method=2)
            alternate_voiced = alternate[alternate > 0]
            if alternate_voiced.size > voiced.size:
                track, voiced = alternate, alternate_voiced
        voiced_ratio = round(voiced.size / track.size, 3)
        if voiced.size:
            pitch = float(np.median(voiced))
            cents = 1200 * np.log2(voiced / pitch)
            pitch_span = round(float(np.ptp(np.percentile(cents, [10, 90]))), 3)
            adjacent = (track[1:] > 0) & (track[:-1] > 0)
            if np.any(adjacent):
                pitch_step = round(float(np.max(np.abs(
                    1200 * np.log2(track[1:][adjacent] / track[:-1][adjacent]),
                ))), 3)
    return {
        **vars(note),
        "duration_ms": round(duration, 3),
        "preutterance_ms": lead,
        "peak": round(float(np.max(np.abs(audio))), 5),
        "rms_dbfs": dbfs(audio),
        "center_rms_dbfs": dbfs(center),
        "rendered_center_voiced_frame_fraction": voiced_ratio,
        "expected_f0_hz": round(expected_f0, 3),
        "rendered_f0_hz": round(pitch, 3) if pitch else None,
        "pitch_error_cents": round(1200 * math.log2(pitch / expected_f0), 3) if pitch else None,
        "center_pitch_p90_p10_cents": pitch_span,
        "center_pitch_max_adjacent_step_cents": pitch_step,
        "nonzero": bool(np.max(np.abs(audio)) > SILENCE_FLOOR),
        "samples_over_full_scale": int(np.count_nonzero(np.abs(audio) >= 1)),
    }


def fit_preutterance(preutter: float, overlap: float, prev_duration: float | None, gap: float) -> tuple[float, float]:
    """OpenUtau's automatic preutterance fit (UPhoneme.ValidateOverlap, build 0.1.539).

    Against an adjacent previous note, the consonant may take at most half of
    that note (scaled preutterance and overlap) and preutterance at most 90%
    of it. After a rest, preutterance is capped at the rest. The vowel stays on
    the beat in every case: the resampler skips the front of the consonant.
    """
    if prev_duration is None:
        return preutter, overlap
    max_pre = preutter
    adjacent = gap <= 0
    if adjacent:
        if preutter - overlap > prev_duration * 0.5:
            max_pre = prev_duration * 0.5 / (preutter - overlap) * preutter
    elif gap < preutter:
        max_pre = gap
    if preutter > max_pre:
        ratio = max_pre / preutter
        preutter, overlap = max_pre, overlap * ratio
    if adjacent and preutter > prev_duration * 0.9:
        delta = preutter - prev_duration * 0.9
        preutter, overlap = preutter - delta, overlap - delta
    return max(0.0, preutter), overlap


def render_section(
    engine: Worldline, aliases: dict[str, Oto], notes: list[Note],
    source_analysis: dict[str, dict] | None = None,
    *, consonant_velocity: int = 100,
) -> tuple[np.ndarray, list[dict]]:
    last_end = max(note.position + note.duration for note in notes)
    result = np.zeros(time_to_samples(ticks_to_ms(last_end) + 180), dtype=np.float64)
    metrics = []
    stretch = 2 ** (1 - consonant_velocity / 100)
    for i, note in enumerate(notes):
        timing = aliases.get(note.lyric)
        if timing is None:
            raise ValueError(f"Unresolved lyric {note.lyric!r}")
        duration = ticks_to_ms(note.duration)
        pos = ticks_to_ms(note.position)
        rendered_preutter = timing.preutter * stretch
        prev = notes[i - 1] if i else None
        gap = ticks_to_ms(note.position - prev.position - prev.duration) if prev else 0.0
        lead, overlap = fit_preutterance(rendered_preutter, timing.overlap * stretch,
                                         ticks_to_ms(prev.duration) if prev else None, gap)
        overlap = max(0.0, min(overlap, lead))
        skip = max(0.0, rendered_preutter - lead)
        next_timing = aliases[notes[i + 1].lyric] if i + 1 < len(notes) else None
        next_note = notes[i + 1] if next_timing else None
        adjacent = next_note is not None and next_note.position == note.position + note.duration
        if adjacent:
            next_lead, next_overlap = fit_preutterance(next_timing.preutter * stretch, next_timing.overlap * stretch,
                                                       duration, 0.0)
            next_overlap = max(0.0, min(next_overlap, next_lead))
        else:
            next_lead = next_overlap = 0.0
        fade_out = max(4.0, next_overlap) if adjacent else 12.0
        effective_duration = max(7.0, duration - next_lead + next_overlap)
        audio = engine.render(timing, note.tone, skip + lead + duration + 2, consonant_velocity=consonant_velocity)
        measured = measure_note(engine, note, audio, rendered_preutter, duration)
        source_info = (source_analysis or {}).get(timing.wav.name)
        if source_info:
            onset = source_info.get("consonant_onset_s")
            if onset is not None:
                effective_start = timing.offset + skip / stretch
                measured["onset_trimmed_ms"] = round(max(0, effective_start - onset * 1000), 3)
                # Compare the same pre-onset interval at unity consonant speed.
                # Guard the boundary for WORLD's analysis frames and onset uncertainty.
                probe_start = skip + 5
                probe_end = onset * 1000 - timing.offset - 8
                if consonant_velocity == 100 and probe_end - probe_start >= 12 and probe_end <= timing.consonant:
                    rendered = audio[time_to_samples(probe_start):time_to_samples(probe_end)]
                    source = read_audio(timing.wav)[
                        time_to_samples(timing.offset + probe_start):
                        time_to_samples(timing.offset + probe_end)
                    ]
                    measured["prespeech_source_rms_dbfs"] = dbfs(source)
                    measured["prespeech_rendered_rms_dbfs"] = dbfs(rendered)
        measured["skipped_preutterance_ms"] = round(skip, 3)
        metrics.append(measured)
        raw_start = time_to_samples(skip)
        raw_end = raw_start + time_to_samples(lead + effective_duration)
        emitted = audio[raw_start:raw_end].astype(np.float64)
        fade_in_count = min(emitted.size, time_to_samples(max(3.0, overlap)))
        fade_out_count = min(emitted.size, time_to_samples(fade_out))
        emitted[:fade_in_count] *= np.sin(np.linspace(0, np.pi / 2, fade_in_count)) ** 2
        emitted[-fade_out_count:] *= np.cos(np.linspace(0, np.pi / 2, fade_out_count)) ** 2
        start = time_to_samples(pos - lead)
        if start < 0:
            emitted = emitted[-start:]
            start = 0
        result[start:start + emitted.size] += emitted
    return result, metrics


def save_render(path: Path, audio: np.ndarray, gain: float) -> dict:
    peak = float(np.max(np.abs(audio)))
    samples = np.rint(np.clip(audio * gain, -1, 32767 / 32768) * 32768).astype(np.int16)
    wavfile.write(path, RATE, samples)
    read_rate, read_samples = wavfile.read(path)
    if read_rate != RATE or read_samples.ndim != 1 or read_samples.shape != samples.shape:
        raise ValueError(f"Rendered WAV could not be read back: {path}")
    return {
        "file": path.name,
        "duration_s": round(samples.size / RATE, 4),
        "pre_export_peak": round(peak, 6),
        "export_gain": round(gain, 6),
        "exported_clipping_samples": int(np.count_nonzero((samples == 32767) | (samples == -32768))),
        "max_sample_step": round(float(np.max(np.abs(np.diff(audio * gain)))), 6),
    }


def run_tests(
    output_dir: Path,
    bank: Path,
    engine: Worldline,
    original_bank: Path | None = None,
    ab_aliases: list[str] | None = None,
    frequency_data: bool = False,
    refresh_frequency: bool = False,
    analysis: dict[str, dict] | None = None,
) -> dict:
    oto = read_oto(bank)
    primary = primary_aliases(oto)
    sections = make_tests(output_dir, primary)
    coverage_ctl = [note.lyric for note in sections["coverage"]]
    secondary = sorted(set(oto) - set(coverage_ctl))
    if secondary:
        # This score gives Japanese and romaji a separate resolution check.
        variant_notes = sequential([(a, 59 + i % 3, 240, 100) for i, a in enumerate(secondary)])
        write_ustx(output_dir / "kaidrix-alternate-aliases.ustx", "Kaidrix alternate CV aliases",
                   {"alternate-aliases": variant_notes})
    primary_timings = {oto[a] for a in primary}
    report = {
        "engine": f"OpenUtau {ENGINE_TAG} Linux x86-64 Worldline Classic native Resample",
        "engine_url": ENGINE_URL,
        "engine_sha256": ENGINE_SHA256,
        "pitch_measurement": "Worldline DIO on the rendered note center after a pitch-analysis-only 145 Hz high-pass, with pYIN fallback for low DIO coverage",
        "frequency_data_method": "Worldline pYIN at 256 samples per frame on a pitch-analysis-only high-pass copy, with near-silent pitch frames omitted. FREQ0003 amplitude is measured on the bank WAV.",
        "mixer": "Headless flat-note overlap and crossfade harness; USTX is provided for OpenUtau playback.",
        "perceptual_listening_status": "Human listening and pronunciation review are pending.",
        "primary_alias_count": len(primary),
        "alternate_alias_count": len(secondary),
        "oto_alias_count": len(oto),
        "alternate_aliases_matching_primary_audio_and_timing": sum(oto[a] in primary_timings for a in secondary),
        "renders": {},
    }
    original = read_oto(original_bank) if original_bank else None
    if frequency_data:
        report["frequency_data"] = make_frequency_data(engine, oto, refresh_frequency, analysis)
        if original:
            report["original_frequency_data"] = make_frequency_data(engine, original, refresh_frequency, analysis)
    for key, notes in sections.items():
        if not notes:
            continue
        print(f"Rendering {key} ({len(notes)} notes)", flush=True)
        audio, stats = render_section(engine, oto, notes)
        gain = min(1.0, 0.95 / max(np.max(np.abs(audio)), 1e-5))
        report["renders"][key] = save_render(output_dir / f"{key}.wav", audio, gain)
        report["renders"][key]["notes"] = stats
    if original:
        candidates = ab_aliases if ab_aliases is not None else ["あ", "し", "か", "な", "ぱ", "つ", "息"]
        same = [a for a in candidates if a in original and a in oto]
        pairs = sequential([(a, 60, 480, 220) for a in same])
        if pairs:
            write_ustx(output_dir / "kaidrix-ab.ustx", "Kaidrix restoration A/B", {"A/B": pairs})
            samples_a, stats_a = render_section(engine, original, pairs)
            samples_b, stats_b = render_section(engine, oto, pairs)
            gain = min(1.0, 0.95 / max(np.max(np.abs(samples_a)), np.max(np.abs(samples_b)), 1e-5))
            report["ab_comparison"] = {
                "original": save_render(output_dir / "ab-original.wav", samples_a, gain),
                "restored": save_render(output_dir / "ab-restored.wav", samples_b, gain),
                "notes": [{
                    "original": a,
                    "restored": b,
                    "center_rms_change_db": round(b["center_rms_dbfs"] - a["center_rms_dbfs"], 3),
                    "pitch_change_cents": (
                        round(b["pitch_error_cents"] - a["pitch_error_cents"], 3)
                        if b["pitch_error_cents"] is not None and a["pitch_error_cents"] is not None else None
                    ),
                } for a, b in zip(stats_a, stats_b)],
                "missing_candidates": [a for a in candidates if a not in same],
            }
    report["checks"] = {
        "all_oto_aliases_resolve_to_wav": True,
        "tested_primary_aliases": len(coverage_ctl),
        "silent_coverage_aliases": [
            note["lyric"] for note in report["renders"]["coverage"]["notes"] if not note["nonzero"]
        ],
        "coverage_aliases_without_measurable_center_pitch": [
            note["lyric"] for note in report["renders"]["coverage"]["notes"]
            if note["pitch_error_cents"] is None and not is_unpitched(note["lyric"])
        ],
        "coverage_pitch_outliers_over_50_cents": [
            note["lyric"] for note in report["renders"]["coverage"]["notes"]
            if note["pitch_error_cents"] is not None and abs(note["pitch_error_cents"]) > 50
        ],
        "note_pitch_outliers_over_50_cents": [
            {"section": name, "lyric": note["lyric"], "tone": note["tone"],
             "pitch_error_cents": note["pitch_error_cents"]}
            for name, rendered in report["renders"].items()
            for note in rendered["notes"]
            if note["pitch_error_cents"] is not None and abs(note["pitch_error_cents"]) > 50
        ],
    }
    (output_dir / "render-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--original-bank", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worldline", type=Path)
    parser.add_argument("--ab-alias", action="append")
    parser.add_argument("--frequency-data", action="store_true")
    parser.add_argument("--refresh-frequency", action="store_true")
    parser.add_argument("--analysis", type=Path, help="Per-recording JSON for FRQ pitch cross-checks")
    args = parser.parse_args()
    if args.worldline:
        analysis = None
        if args.analysis:
            rows = json.loads(args.analysis.read_text(encoding="utf-8"))
            analysis = {r["filename"]: r for r in rows if r.get("filename")}
        run_tests(args.output, args.bank, Worldline(args.worldline), args.original_bank,
                  args.ab_alias, args.frequency_data or args.refresh_frequency, args.refresh_frequency,
                  analysis)
    else:
        if args.frequency_data or args.refresh_frequency or args.original_bank:
            parser.error("Frequency data and A/B rendering require --worldline")
        make_tests(args.output, primary_aliases(read_oto(args.bank)))


if __name__ == "__main__":
    main()
