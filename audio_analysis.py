"""Measure and plot Japanese CV recordings with local, offline DSP."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, gcd
from pathlib import Path
import re
import struct
import unicodedata

import numpy as np
from scipy import ndimage, signal, stats
from scipy.io import wavfile

try:
    import parselmouth
except ImportError:
    parselmouth = None


# Click detection inside the sustained vowel. A 4 ms window holds about one
# glottal period at C4, so steady phonation varies by a few dB between windows.
CLICK_WINDOW_S = 0.004
CLICK_STEP_S = 0.002
CLICK_REFERENCE_S = 0.150
# A click must exceed the local high-band median by this much. On 60 seeded
# synthetic vowels with jitter, shimmer, vibrato, end sag and fan noise the
# largest excess was 4.8 dB; a 1.5 ms click at 2.5 times the vowel peak measured
# about 28 dB. These are synthetic measurements, not recordings.
CLICK_EXCESS_DB = 12.0
# A concentrated short-window spectrum supports a tone, not a broadband impact.
CLICK_TONAL_SHARE = 0.75
# A narrowband high-frequency component must raise its ~290 Hz neighborhood this
# far above the vowel's own median spectrum, and its peak must hold this share of
# the 1.8 to 9 kHz energy.
CHIRP_NOVELTY_DB = 12.0
CHIRP_SHARE = 0.25
# High novelty may support an off-harmonic peak close to the frequency
# resolution limit. A peak precisely on a reliable voiced harmonic is ambiguous
# regardless of level. Natural articulation can strongly change harmonic level.
CHIRP_STRONG_DB = 24.0


@dataclass(frozen=True)
class AnalysisConfig:
    hop_s: float = 0.010
    floor_hz: float = 65.0
    ceiling_hz: float = 650.0
    voiced_floor_hz: float = 145.0
    pitch_highpass_hz: float = 175.0
    minimum_voiced_s: float = 0.120
    low_snr_db: float = 18.0
    weak_snr_db: float = 26.0
    drift_cents: float = 85.0
    instability_cents: float = 110.0
    abrupt_cents: float = 165.0
    # Longest voiced consonant phase (voice bar, prevoicing, nasal murmur)
    # searched before the vowel. Measured voiced /z/ and prevoiced /g d/ run
    # 110-165 ms before the formant rise, so the window must exceed that plus
    # the three-frame plateau check.
    voiced_consonant_search_s: float = 0.30


def family(alias: str) -> str:
    """Use the expected phoneme shape to limit the onset search."""
    kana = unicodedata.normalize("NFKC", alias.strip().lower())
    kana = "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in kana)
    if re.fullmatch(r"(?:br|breath|息|いき|吸気|呼吸|breathing)[ _-]*\d*", kana):
        return "breath"
    if len(kana) == 1 and kana in "あいうえおぁぃぅぇぉを":
        return "vowel"
    if kana == "ん":
        return "moraic_nasal"
    if kana == "っ":
        return "geminate"
    if kana[:1] in set("しすさせそはひふへほゔ"):
        base = "fricative"
    elif kana[:1] in set("じぢづちつざずぜぞ"):
        base = "affricate"
    elif kana[:1] in set("かきくけこがぎぐげごたてとだでどぱぴぷぺぽばびぶべぼ"):
        base = "plosive"
    elif kana[:1] in set("なにぬねのまみむめも"):
        base = "nasal"
    elif kana[:1] in set("らりるれろやゆよわゐゑをうい"):
        base = "approximant"
    else:
        base = "unknown"
    if any(c in kana[1:] for c in "ゃゅょ") and base != "unknown":
        return f"palatalized_{base}"
    return base


def _wav_format(path: Path) -> tuple[int, int | None]:
    """Read the RIFF fmt chunk for PCM precision preserved by SciPy."""
    with path.open("rb") as f:
        header = f.read(12)
        endian = ">" if header[:4] == b"RIFX" else "<"
        while chunk := f.read(8):
            if len(chunk) < 8:
                break
            kind, size = struct.unpack(f"{endian}4sI", chunk)
            if kind == b"fmt " and size >= 16:
                data = f.read(min(size, 40))
                encoding, _, _, _, _, bits = struct.unpack(f"{endian}HHIIHH", data[:16])
                if encoding == 0xfffe and len(data) >= 40:
                    precision = struct.unpack(f"{endian}H", data[18:20])[0]
                    encoding = struct.unpack("<H", data[24:26])[0]
                    return encoding, precision or bits
                return encoding, bits
            f.seek(size + (size % 2), 1)
    return 0, None


def read_audio(path: str | Path) -> tuple[int, np.ndarray, dict]:
    """Read WAV into floating-point channels and preserve format measurements."""
    path = Path(path)
    rate, raw = wavfile.read(path)
    encoding, bits = _wav_format(path)
    raw = raw.reshape(len(raw), -1) if len(raw) else raw.reshape(0, 1 if raw.ndim == 1 else raw.shape[1])
    if not len(raw):
        raise ValueError(f"Empty recording: {path.name}")
    dtype_bits = 8 * raw.dtype.itemsize
    if raw.dtype.kind == "u":
        midpoint = 2 ** (dtype_bits - 1)
        data = (raw.astype(float) - midpoint) / midpoint
        clip = (raw == 0) | (raw == np.iinfo(raw.dtype).max)
    elif raw.dtype.kind == "i":
        midpoint = 2 ** (dtype_bits - 1)
        data = raw.astype(float) / midpoint
        limit = 2 ** (dtype_bits - (bits or dtype_bits))
        clip = (raw == -midpoint) | (raw >= midpoint - limit)
    elif raw.dtype.kind == "f":
        data = raw.astype(float)
        clip = np.abs(data) >= 1.0
    else:
        raise ValueError(f"Unsupported sample representation: {raw.dtype}")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"Non-finite WAV data: {path.name}")
    channel_dc = _round_list(np.mean(data, axis=0), 8)
    peak = float(np.max(np.abs(data)))
    metadata = {
        "sample_rate_hz": int(rate),
        "channel_count": int(raw.shape[1]),
        "bit_depth": bits or dtype_bits,
        "wav_encoding": {1: "PCM", 3: "IEEE float"}.get(encoding, str(raw.dtype)),
        "frame_count": len(raw),
        "source_duration_s": len(raw) / rate,
        "duration_s": len(raw) / rate,
        "peak_amplitude": round(peak, 8),
        "peak_dbfs": round(float(_db(peak)), 3),
        "rms_dbfs": round(float(_db(np.sqrt(np.mean(data**2)))), 3),
        "dc_offset": round(float(np.mean(data)), 8),
        "channel_dc_offsets": channel_dc,
        "clipping_count": int(np.count_nonzero(clip)),
        "clipped_frames": int(np.count_nonzero(np.any(clip, axis=1))),
        "near_clip_count": int(np.count_nonzero(np.abs(data) > 0.99)),
    }
    return rate, data, metadata


def _round_list(values, digits=3):
    return [round(float(x), digits) for x in values]


def _db(x):
    return 20 * np.log10(np.maximum(x, 1e-7))


def _mono(data: np.ndarray) -> np.ndarray:
    centered = data - np.median(data, axis=0)
    mono = centered.mean(axis=1)
    if centered.shape[1] > 1:
        power = np.mean(centered**2, axis=0)
        if np.mean(mono**2) < 0.25 * np.max(power):
            return centered[:, int(np.argmax(power))]
    return mono


def _frames(x: np.ndarray, centers: np.ndarray, width: int, start_fraction: float = 0.5):
    start = round(width * start_fraction)
    pad = np.pad(x, (start, width - start))
    return np.lib.stride_tricks.sliding_window_view(pad, width)[centers]


def _groups(mask: np.ndarray, max_gap: int = 0) -> list[tuple[int, int]]:
    """Return half-open intervals, bridging at most max_gap inactive frames."""
    indices = np.flatnonzero(mask)
    if not indices.size:
        return []
    groups = np.split(indices, np.flatnonzero(np.diff(indices) > max_gap + 1) + 1)
    return [(int(group[0]), int(group[-1] + 1)) for group in groups]


def _yin(audio: np.ndarray, rate: int, times: np.ndarray, cfg: AnalysisConfig):
    """YIN cumulative mean normalized difference, with an equal-length comparison window."""
    target = min(12_000, rate)
    if target != rate:
        divisor = gcd(rate, target)
        audio = signal.resample_poly(audio, target // divisor, rate // divisor)
    if len(audio) >= 8 and target > 180:
        sos = signal.butter(2, 42, btype="highpass", fs=target, output="sos")
        audio = signal.sosfilt(sos, audio)
    max_lag = int(np.ceil(target / cfg.floor_hz))
    min_lag = max(2, int(target / cfg.ceiling_hz))
    reference_size = max(max_lag * 2, round(target * 0.032))
    width = reference_size + max_lag + 1
    centers = np.minimum(np.rint(times * target).astype(int), len(audio) - 1)
    frames = _frames(audio, centers, width, (reference_size / 2 + max_lag / 2) / width)
    base = frames[:, :reference_size].copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = signal.fftconvolve(frames, base[:, ::-1], axes=1, mode="valid")
        cumsum = np.pad(np.cumsum(frames**2, axis=1), ((0, 0), (1, 0)))
        sums = cumsum[:, reference_size:] - cumsum[:, :-reference_size]
        difference = np.maximum(0, sums[:, [0]] + sums - 2 * cross)
        difference[:, 0] = 0
        lag_values = np.arange(1, difference.shape[1])
        norm = np.ones_like(difference)
        norm[:, 1:] = difference[:, 1:] * lag_values / np.maximum(
            np.cumsum(difference[:, 1:], axis=1), 1e-14
        )
    frequencies = np.zeros(len(frames))
    strength = np.zeros(len(frames))
    for i, values in enumerate(norm):
        minima = np.where((values[1:-1] <= values[:-2]) & (values[1:-1] < values[2:]))[0] + 1
        minima = minima[(minima >= min_lag) & (minima <= max_lag)]
        if not len(minima) or sums[i, 0] < 1e-12:
            continue
        preferred = minima[values[minima] < 0.16]
        lag = preferred[0] if len(preferred) else minima[np.argmin(values[minima])]
        if values[lag] > 0.29:
            continue
        left, center, right = values[lag - 1 : lag + 2]
        curved = left - 2 * center + right
        correction = np.clip(0.5 * (left - right) / curved, -0.5, 0.5) if curved > 1e-8 else 0
        frequencies[i] = target / (lag + correction)
        strength[i] = 1 - center
    return frequencies, strength


def _praat(audio, rate, times, cfg):
    if parselmouth is None or len(audio) < 0.080 * rate:
        return np.zeros(len(times))
    sound = parselmouth.Sound(audio, sampling_frequency=rate)
    try:
        pitch = sound.to_pitch_ac(time_step=cfg.hop_s, pitch_floor=cfg.floor_hz, pitch_ceiling=cfg.ceiling_hz)
    except parselmouth.PraatError:
        return np.zeros(len(times))
    measured_times = pitch.xs()
    frequencies = np.zeros(len(times))
    if not measured_times.size:
        return frequencies
    for i, time in enumerate(times):
        j = int(np.argmin(np.abs(measured_times - time)))
        if abs(measured_times[j] - time) <= cfg.hop_s * 0.75:
            frequencies[i] = pitch.selected_array["frequency"][j]
    return frequencies


def _spectral_harmonics(audio, rate, times, cfg, candidates, quiet):
    """Score independently measured harmonic peaks relative to quiet spectral energy."""
    target = min(rate, 8000)
    divisor = gcd(rate, target)
    base = signal.resample_poly(audio, target // divisor, rate // divisor) if target != rate else audio
    centers = np.minimum(np.rint(times * target).astype(int), len(base) - 1)
    width = round(0.055 * target)
    frames = _frames(base, centers, width)
    fft_len = 2048
    spectra = abs(np.fft.rfft(frames * signal.windows.hann(width), n=fft_len)) ** 2
    median_noise = np.median(spectra[quiet], axis=0) if np.any(quiet) else np.percentile(spectra, 12, axis=0)
    hz_per_bin = target / fft_len
    body_left = round(160 / hz_per_bin)
    body_right = min(spectra.shape[1], max(body_left + 1, round(2400 / hz_per_bin)))
    frame_reference = np.max(spectra[:, body_left:body_right], axis=1)[:, None]
    harmonics = np.arange(1, 9)
    frames_idx = np.arange(len(times))[:, None, None]
    score = []
    for f0 in candidates:
        center = np.rint(f0[:, None] * harmonics[None, :] / hz_per_bin).astype(int)
        bins = np.clip(center[:, :, None] + np.arange(-2, 3), 0, spectra.shape[1] - 1)
        nearby = np.clip(center[:, :, None] + np.array([-12, -10, -8, -6, 6, 8, 10, 12]), 0, spectra.shape[1] - 1)
        peak = np.max(spectra[frames_idx, bins], axis=2)
        adjacent = np.median(spectra[frames_idx, nearby], axis=2)
        noise = np.max(median_noise[bins], axis=2)
        strength = 10 * np.log10(np.maximum(peak, 1e-20) / np.maximum(noise, 1e-20))
        peaked = (peak >= 2.25 * adjacent) & (peak >= frame_reference * 0.0009)
        valid = peaked & (strength >= 8) & (f0[:, None] > 0) & (center < body_right)
        value = np.sum(np.where(valid, np.minimum(strength, 33), 0) * np.array([1, 1, .9, .75, .65, .55, .5, .45]), axis=1)
        score.append((value, valid))
    return score


def _extract(audio, rate, cfg):
    hop = max(1, round(rate * cfg.hop_s))
    centers = np.arange(0, len(audio), hop)
    times = centers / rate
    width = max(64, round(0.024 * rate))
    frames = _frames(audio, centers, width)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    power = abs(np.fft.rfft(frames * signal.windows.hann(width), axis=1)) ** 2
    freq = np.fft.rfftfreq(width, 1 / rate)
    total = np.maximum(np.sum(power, axis=1), 1e-14)

    def band(lo, hi):
        values = power[:, (freq >= lo) & (freq < hi)].sum(axis=1)
        return _db(rms * np.sqrt(values / total)), values / total

    db_hi, hi_share = band(2000, min(10_000, rate / 2))
    db_mid, mid_share = band(650, min(3500, rate / 2))
    _, low_share = band(20, 150)
    db_voice, _ = band(180, min(4200, rate / 2))
    hi_band = (freq >= 1800) & (freq <= min(9000, rate / 2))
    spectral_hi = power[:, hi_band]
    hi_hz = freq[hi_band]
    if spectral_hi.shape[1] >= 3:
        smooth_hi = ndimage.convolve1d(spectral_hi, np.ones(3), axis=1, mode="constant")
        narrowness = np.max(smooth_hi, axis=1) / np.maximum(spectral_hi.sum(axis=1), 1e-14)
        ridge_hz = freq[(freq >= 1800) & (freq <= min(9000, rate / 2))][np.argmax(smooth_hi, axis=1)]
    else:
        smooth_hi = np.zeros((len(times), 0))
        narrowness = ridge_hz = np.zeros(len(times))
    click_excess, click_db = _click_series(audio, rate, times, cfg)
    # Sub-180-Hz rumble interferes with periodicity in some source recordings.
    # This filter only feeds estimators. Original samples still feed all level,
    # artifact, waveform and frequency-domain checks.
    pitch_audio = audio
    if len(audio) > 50 and rate > 2.5 * cfg.pitch_highpass_hz:
        sos = signal.butter(5, cfg.pitch_highpass_hz, btype="highpass", fs=rate, output="sos")
        pitch_audio = signal.sosfiltfilt(sos, audio)
    narrow_cfg = replace(cfg, floor_hz=max(cfg.floor_hz, cfg.voiced_floor_hz))
    f_yin, strength = _yin(pitch_audio, rate, times, narrow_cfg)
    f_praat = _praat(pitch_audio, rate, times, narrow_cfg)
    f_broad = _praat(audio, rate, times, cfg) if parselmouth is not None else _yin(audio, rate, times, cfg)[0]
    both = (f_yin > 0) & (f_praat > 0)
    divergence = np.zeros(len(times))
    divergence[both] = 1200 * np.log2(f_praat[both] / f_yin[both])
    _, quiet = _initial_noise(db_voice, cfg.hop_s)
    y_harm, p_harm, low_harm = _spectral_harmonics(audio, rate, times, cfg, (f_yin, f_praat, f_broad), quiet)
    yin_better = (f_yin > 0) & ((f_praat <= 0) | ((abs(divergence) > 120) & (y_harm[0] > p_harm[0] + 10)))
    f0 = np.where(yin_better, f_yin, f_praat)
    low_candidate = (f_broad > 0) & (f_broad < narrow_cfg.floor_hz)
    odd_support = np.count_nonzero(low_harm[1][:, ::2], axis=1)
    low_valid = low_candidate & (odd_support >= 2) & (low_harm[0] > np.maximum(p_harm[0], y_harm[0]) + 9)
    accepted_low = np.zeros(len(times), dtype=bool)
    for start, end in _groups(low_valid, max(1, round(0.025 / cfg.hop_s))):
        if np.count_nonzero(low_valid[start:end]) * cfg.hop_s >= 0.115:
            accepted_low[start:end] = low_valid[start:end]
    f0[accepted_low] = f_broad[accepted_low]
    # A middle frame with an octave excursion that both side frames contradict
    # can answer a pitch question only if the second estimator agrees with the sides.
    corrected = np.zeros(len(times), dtype=bool)
    for i in np.flatnonzero((abs(divergence) > 1050) & (abs(divergence) < 1350)):
        if i < 2 or i + 2 >= len(f0):
            continue
        neighbors = np.r_[f0[i - 2 : i], f0[i + 1 : i + 3]]
        if np.all(neighbors > 0) and abs(1200 * np.log2(np.median(neighbors) / f_yin[i])) < 120:
            f0[i] = f_yin[i]
            corrected[i] = True
    has_pitch = f0 > 0
    step = np.zeros(len(times))
    valid_pairs = has_pitch[1:] & has_pitch[:-1]
    pair_steps = np.flatnonzero(valid_pairs) + 1
    step[pair_steps] = abs(1200 * np.log2(f0[pair_steps] / f0[pair_steps - 1]))
    return {
        "times": times, "db": _db(rms), "db_hi": db_hi, "db_mid": db_mid, "db_voice": db_voice,
        "hi_share": hi_share, "mid_share": mid_share, "low_share": low_share,
        "narrowness": narrowness, "ridge_hz": ridge_hz, "f0": f0,
        "f_praat": f_praat, "f_yin": f_yin, "divergence": divergence, "corrected": corrected,
        "broad_low_rejected": low_candidate & ~accepted_low,
        "harmonic_score": np.where(accepted_low, low_harm[0], np.where(yin_better, y_harm[0], p_harm[0])),
        "step": step, "strength": strength, "crest": _db(np.max(np.abs(frames), axis=1)) - _db(rms),
        "smooth_hi": smooth_hi, "raw_hi": spectral_hi, "hi_hz": hi_hz,
        "click_excess": click_excess, "click_db": click_db,
    }


def _click_series(audio, rate, times, cfg):
    """Short-window high-band level and its excess over a local median.

    A 24 ms analysis frame dilutes a 1 to 3 ms click below the frame-level crest
    and envelope thresholds when it lands on a loud vowel. A 4 ms window on a
    2 kHz high-pass keeps the click concentrated, while a sustained vowel's
    glottal pulses repeat every few milliseconds and keep the local median high.
    """
    if rate < 8000 or len(audio) < round(0.050 * rate):
        return np.zeros(len(times)), np.full(len(times), -140.0)
    sos = signal.butter(4, 2000, btype="highpass", fs=rate, output="sos")
    high = signal.sosfiltfilt(sos, audio)
    width = max(8, round(CLICK_WINDOW_S * rate))
    step = max(1, round(CLICK_STEP_S * rate))
    energy = np.r_[0.0, np.cumsum(high ** 2)]
    starts = np.arange(0, max(1, len(high) - width + 1), step)
    level = _db(np.sqrt(np.maximum(energy[starts + width] - energy[starts], 0) / width))
    reference = ndimage.median_filter(level, size=round(CLICK_REFERENCE_S / CLICK_STEP_S) | 1, mode="nearest")
    excess = level - reference
    candidates = np.flatnonzero(excess >= CLICK_EXCESS_DB)
    if candidates.size:
        windows = np.lib.stride_tricks.sliding_window_view(high, width)[starts[candidates]]
        power = abs(np.fft.rfft(windows * signal.windows.hann(width), axis=1)) ** 2
        frequencies = np.fft.rfftfreq(width, 1 / rate)
        high_power = power[:, frequencies >= 1700]
        neighborhood = ndimage.convolve1d(high_power, np.ones(3), axis=1, mode="constant")
        concentration = np.max(neighborhood, axis=1) / np.maximum(high_power.sum(axis=1), 1e-14)
        excess[candidates[concentration >= CLICK_TONAL_SHARE]] = 0.0
    span = max(1, round(cfg.hop_s / CLICK_STEP_S)) | 1
    peak_excess = ndimage.maximum_filter1d(excess, size=span, mode="nearest")
    peak_level = ndimage.maximum_filter1d(level, size=span, mode="nearest")
    index = np.clip(np.rint((times * rate - width / 2) / step).astype(int), 0, len(starts) - 1)
    return peak_excess[index], peak_level[index]


def _initial_noise(db, hop_s):
    if not len(db):
        return -140.0, np.zeros(0, dtype=bool)
    width = max(3, round(0.090 / hop_s)) | 1
    smoothed = ndimage.median_filter(db, size=width, mode="nearest")
    nongated = smoothed > -113
    if not np.any(nongated):
        return float(np.percentile(smoothed, 25)), np.ones(len(db), dtype=bool)
    live = smoothed[nongated]
    low = float(np.percentile(live, 18))
    high = float(np.percentile(live, 78))
    if high - low < 6 and np.count_nonzero(~nongated) >= round(0.050 / hop_s):
        return float(np.median(smoothed[~nongated])), ~nongated
    return low, nongated & (smoothed <= low + 4)


def _longest(groups, db):
    return max(groups, key=lambda group: (group[1] - group[0]) * 10 ** (np.median(db[slice(*group)]) / 45))


def _onset_stop_bridge(features, onset_frame, vowel_frame, high_floor, burst, hop):
    """Connect a short release to phonation when weak aspiration bridges it."""
    search_start = max(0, vowel_frame - round(0.145 / hop))
    bridge_min = max(3, round(0.025 / hop))
    before = features["db_hi"]
    for lo, hi in reversed(_groups(burst[search_start:onset_frame])):
        lo += search_start
        hi += search_start
        if onset_frame - hi < bridge_min:
            continue
        ref = before[max(0, lo - round(0.16 / hop)) : max(0, lo - 1)]
        if len(ref) < 4:
            continue
        floor = max(high_floor + 4.0, float(np.percentile(ref, 85)) + 2.5)
        continuous = (before[hi:onset_frame] >= floor) & (features["narrowness"][hi:onset_frame] < 0.30)
        # Require broadband support at both ends of the gap so that a lone
        # pre-roll click cannot become a release on timing proximity alone.
        split = len(continuous) // 2
        if np.mean(continuous[:split]) >= 0.6 and np.mean(continuous[split:]) >= 0.6:
            return lo
    return onset_frame


def _voice_bar_release(db, voiced, v_start, voice_reference, search_end, hop):
    """Return the frame where a voiced obstruent's low-level voice bar ends.

    Prevoiced /g d b/, voiced /z/ and /dz/ carry periodic energy 10-20 dB under
    the vowel for 80-170 ms (this corpus: 8-20 dB). A pitch tracker marks that bar as voiced, and for
    back vowels (/o u/) the midband test cannot separate bar from vowel because
    both are weak in 650-3500 Hz. The overall voice-band level separates them
    for every vowel. Only a bar that lasts at least 40 ms counts, so the
    20-30 ms level ramp at an ordinary vowel onset does not move the landmark.
    """
    low = db[v_start:search_end] < voice_reference - 7
    bar = 0
    while bar < len(low) and low[bar] and voiced[v_start + bar]:
        bar += 1
    if bar * hop < 0.040:
        return v_start
    near = db[v_start + bar : search_end] >= voice_reference - 4
    plateau_frames = max(1, ceil(0.030 / hop))
    for i in range(len(near) - plateau_frames + 1):
        if near[i : i + plateau_frames].all():
            return v_start + bar + i
    return v_start


def _timing(features, shape, duration, cfg):
    full_db = features["db"]
    db = features["db_voice"] if shape not in {"breath", "geminate"} else full_db
    times = features["times"]
    hop = cfg.hop_s
    length = len(db)
    breath = shape in {"breath", "geminate"}
    initial_floor, quiet = _initial_noise(db, hop)
    loud = float(np.percentile(db, 90))
    rel_gate = max(loud - 34, initial_floor + min(8, max(3, (loud - initial_floor) / 4)))
    high_ridge = (features["hi_share"] > 0.72) & (features["narrowness"] > 0.55)
    voiced = (features["f0"] > 0) & (db >= rel_gate) & ~high_ridge & (features["harmonic_score"] >= 7)
    groups = [g for g in _groups(voiced, max(1, round(0.045 / hop))) if (g[1] - g[0]) * hop >= 0.035]
    onset = vowel = stable_lo = stable_hi = release = spoken_end = useful = None
    primary = None
    flags = []
    good_pitch = np.zeros(length, dtype=bool)
    extra_voiced = []
    if groups and not breath:
        primary = v_start, v_end = _longest(groups, db)
        voice_reference = float(np.percentile(db[v_start:v_end], 70))
        extra_voiced = [g for g in groups if g != primary and (g[1] - g[0]) * hop >= 0.10]
        if extra_voiced:
            flags.append("separate_voiced_segments")
        vowel_frame = v_start
        voice_family = shape.removeprefix("palatalized_")
        search_s = cfg.voiced_consonant_search_s + (0.06 if shape.startswith("palatalized") else 0.0)
        search_end = min(v_end, v_start + round(search_s / hop))
        # Pitch can begin in a resonant consonant or a voiced obstruent.
        # Search for a sustained increase in midband/formant energy before its vowel plateau.
        if voice_family in {"nasal", "approximant", "plosive", "affricate", "fricative"}:
            db_mid = ndimage.median_filter(features["db_mid"], size=3, mode="nearest")
            mark_start = min(v_end - 1, v_start + round(0.11 / hop))
            mark_end = min(v_end, max(mark_start + 1, v_start + round(0.38 / hop)))
            typical_mid = float(np.percentile(db_mid[mark_start:mark_end], 50))
            hits = _groups(
                (db_mid[v_start:search_end] >= typical_mid - 7)
                & (db[v_start:search_end] >= voice_reference - 10),
                1,
            )
            if hits and db_mid[v_start] < typical_mid - 5:
                plateau_frames = max(1, ceil(0.030 / hop))
                plausible = [g for g in hits if g[1] - g[0] >= plateau_frames]
                if plausible:
                    vowel_frame = v_start + plausible[0][0]
        if voice_family in {"plosive", "affricate", "fricative"}:
            vowel_frame = max(vowel_frame, _voice_bar_release(db, voiced, v_start, voice_reference, search_end, hop))
        vowel = max(0.0, times[vowel_frame] - hop * 0.5)
        onset_frame = min(v_start, vowel_frame)
        if shape not in {"vowel", "moraic_nasal"}:
            lookback, gap = {
                "fricative": (0.43, 0.075), "affricate": (0.38, 0.070),
                "plosive": (0.25, 0.050), "nasal": (0.20, 0.045),
                "approximant": (0.17, 0.045), "unknown": (0.23, 0.055),
            }.get(voice_family, (0.22, 0.050))
            if shape.startswith("palatalized"):
                lookback += 0.055
            high_floor = float(np.median(features["db_hi"][quiet])) if np.any(quiet) else initial_floor - 16
            high = (features["db_hi"] > max(high_floor + 7.5, voice_reference - 47)) & (features["hi_share"] > 0.09)
            broad = db >= max(initial_floor + 6.5, voice_reference - 34)
            if voice_family in {"fricative", "affricate", "plosive"}:
                # A narrow high-frequency ridge or bass-heavy rumble can meet
                # the level gate without being part of an unvoiced consonant.
                tonal = (features["hi_share"] > 0.72) & (features["narrowness"] > 0.29)
                rumble = (features["low_share"] > 0.45) & (features["hi_share"] < 0.015)
                activity = (broad | high) & ~(tonal | rumble)
            else:
                activity = broad
            search_lo = max(0, onset_frame - round(lookback / hop))
            hits = _groups(activity[search_lo : vowel_frame + 1], max(1, round(gap / hop) - 1))
            for lo, hi in reversed(hits):
                if hi - lo >= 2 and vowel_frame + 1 - (search_lo + hi) <= round(gap / hop):
                    onset_frame = min(onset_frame, search_lo + lo)
                    break
            if voice_family in {"affricate", "plosive"}:
                burst = high & (features["narrowness"] < 0.27)
                onset_frame = _onset_stop_bridge(features, onset_frame, vowel_frame, high_floor, burst, hop)
            if vowel_frame == onset_frame and voice_family in {"fricative", "affricate", "plosive"}:
                flags.append("consonant_onset_uncertain")
        onset = max(0.0, times[onset_frame] - hop * 0.5)
        stable_gate = voice_reference - 10
        stable = (db >= stable_gate) & voiced
        stable[:min(v_end, vowel_frame + round(0.035 / hop))] = False
        stable[v_end:] = False
        stable_groups = _groups(stable, max(1, round(0.035 / hop)))
        s_start, s_end = _longest(stable_groups, db) if stable_groups else (vowel_frame, v_end)
        stable_lo = float(times[s_start])
        stable_hi = min(duration, float(times[s_end - 1] + hop * 0.5))
        good_pitch[s_start:s_end] = voiced[s_start:s_end]
        # A separately detected knock/rub during the sustained section should
        # never enter the F0 statistics, including a few neighboring frames.
        suspect = (
            ((features["low_share"] >= 0.64) & (db > voice_reference - 12))
            | ((features["crest"] > 15) & (db > voice_reference - 12))
        )
        if np.any(good_pitch & suspect) and np.count_nonzero(good_pitch & ~suspect) > 5:
            good_pitch &= ~ndimage.maximum_filter1d(suspect, size=3)
        release = min(duration, float(times[s_end - 1] + hop * 0.5))
        # Keep the usable periodic tail and stop before low-level, unstable decay.
        tail_gate = max(initial_floor + 11, voice_reference - 23)
        usable_voiced = np.flatnonzero(voiced[vowel_frame:v_end] & (db[vowel_frame:v_end] >= tail_gate))
        last_usable = int(usable_voiced[-1] + vowel_frame) if len(usable_voiced) else s_end - 1
        useful = min(duration, float(times[last_usable] + 1.5 * hop))
        useful = max(useful, stable_hi)
        last = v_end - 1
        while last + 1 < length and last + 1 - (v_end - 1) <= round(0.12 / hop):
            if db[last + 1] < max(initial_floor + 5, voice_reference - 36):
                break
            last += 1
        spoken_end = min(duration, float(times[last] + 0.5 * hop))
        if np.count_nonzero(voiced[v_start:v_end]) * hop < cfg.minimum_voiced_s:
            flags.append("unusually_short_voicing")
        if stable_hi - stable_lo < 0.15:
            flags.append("short_stable_region")
        if duration - spoken_end < 0.035 and np.median(db[max(0, last - 2) : last + 1]) > voice_reference - 12:
            flags.append("possible_truncated_release")
    else:
        active = db > max(initial_floor + (6 if breath else 9), loud - 27)
        intervals = [g for g in _groups(active, max(1, round(0.065 / hop))) if (g[1] - g[0]) * hop >= 0.035]
        if intervals:
            lo, hi = _longest(intervals, db)
            onset = max(0.0, float(times[lo] - hop * 0.5))
            spoken_end = useful = min(duration, float(times[hi - 1] + 1.5 * hop))
            if breath and shape == "breath":
                release = max(onset, spoken_end - min(0.15, 0.25 * (spoken_end - onset)))
        if not breath:
            flags.append("no_reliable_voicing")
        elif not intervals:
            flags.append("no_reliable_unvoiced_event")
        elif np.count_nonzero(voiced) * hop > max(0.12, 0.25 * (spoken_end - onset)):
            flags.append("unexpected_voicing_in_unvoiced_sample")
    if onset is not None and onset < 0.025:
        flags.append("possible_truncated_onset")
    if onset is not None and onset > 1.20:
        flags.append("long_leading_silence")
    if spoken_end is not None and duration - spoken_end > 1.20:
        flags.append("long_trailing_silence")
    return {
        "consonant_onset_s": onset, "vowel_onset_s": vowel,
        "stable_start_s": stable_lo, "stable_end_s": stable_hi,
        "release_start_s": release, "speech_end_s": spoken_end, "useful_end_s": useful,
        "fade_duration_s": max(0.0, spoken_end - release) if spoken_end is not None and release is not None else None,
        "leading_silence_s": onset, "trailing_silence_s": duration - spoken_end if spoken_end is not None else None,
        "separate_voiced_segments_s": [[float(times[lo]), float(times[hi - 1])] for lo, hi in extra_voiced],
    }, flags, good_pitch, voiced, primary, _initial_noise(full_db, hop)[0]


def _noise_measurement(features, timing, initial_floor, duration, cfg):
    times, db = features["times"], features["db"]
    before = timing["consonant_onset_s"]
    after = timing["speech_end_s"]
    available = np.zeros(len(times), dtype=bool)
    if before is not None:
        available |= times < before - 0.045
    if after is not None:
        available |= times > after + 0.055
    windows = []
    floor = None
    if np.count_nonzero(available) * cfg.hop_s >= 0.085:
        baseline = float(np.percentile(db[available], 27))
        spread = 4.5
        if baseline < -105 and np.count_nonzero(available & (db > -104)) * cfg.hop_s >= 0.12:
            baseline = float(np.percentile(db[available & (db > -104)], 22))
        stable_noise = available & (db >= baseline - spread) & (db <= baseline + spread)
        for lo, hi in _groups(stable_noise, 1):
            if (hi - lo) * cfg.hop_s < 0.085:
                continue
            start = max(0, times[lo] - cfg.hop_s / 2)
            end = min(duration, times[hi - 1] + cfg.hop_s / 2)
            windows.append([start, end])
        floor = float(np.median(db[stable_noise])) if np.any(stable_noise) else None

    timing_mask = np.ones(len(times), dtype=bool)
    lower = timing["stable_start_s"] if timing["stable_start_s"] is not None else before
    upper = timing["stable_end_s"] if timing["stable_end_s"] is not None else after
    if lower is not None and upper is not None:
        timing_mask = (times >= lower) & (times <= upper)
    comfortable = float(np.percentile(db[timing_mask], 55)) if np.any(timing_mask) else None
    snr = None
    if floor is not None and comfortable is not None and comfortable > floor:
        signal_to_noise_and_signal = 10 ** ((comfortable - floor) / 10)
        if signal_to_noise_and_signal > 1:
            snr = float(10 * np.log10(signal_to_noise_and_signal - 1))
    return {
        "noise_floor_dbfs": floor,
        "initial_noise_reference_dbfs": initial_floor,
        "noise_windows_s": windows,
        "noise_reference_duration_s": sum(end - start for start, end in windows),
        "steady_signal_dbfs": comfortable,
        "snr_db": snr,
    }


def _artifact_candidates(features, timing, floor, shape, duration, cfg):
    times, db = features["times"], features["db"]
    if timing["consonant_onset_s"] is None or timing["speech_end_s"] is None:
        return []
    start, end = timing["consonant_onset_s"], timing["speech_end_s"]
    vowel = timing["vowel_onset_s"] if timing["vowel_onset_s"] is not None else end
    outside = (times < start - 0.030) | (times > end + 0.045)
    high_ridge = (features["hi_share"] > 0.72) & (features["narrowness"] > 0.55)
    voiced = (features["f0"] > 0) & ~high_ridge
    crest = features["crest"]
    # Narrow high-frequency bands above the surrounding noise can be chirps.
    # A natural sibilant has a broad spectrum and its expected initial position is excluded.
    top_floor = min(floor, -18)
    loud = db >= top_floor + 5.5
    chirp = (
        ((outside & ~voiced) | ((times > vowel + 0.08) & (times < end - 0.04) & ~voiced))
        & (features["ridge_hz"] > 1900) & (features["narrowness"] >= 0.43)
        & (features["hi_share"] > 0.24) & (features["db_hi"] > max(top_floor - 2, -80))
    )
    initial = (times >= start - 0.03) & (times <= vowel + 0.045)
    # Low-frequency excess and high crest factor are useful diagnostics, but
    # only with a substantial departure from the local envelope during speech.
    local = ndimage.median_filter(db, size=max(5, round(0.145 / cfg.hop_s) | 1), mode="nearest")
    rub = (features["low_share"] > 0.64) & loud & (db - local > np.where(outside, 3.5, 6.0))
    impulse = crest > 12.0
    tap = impulse & loud & ((db - local > 9.0) | (outside & (db - local > 4.5)))
    if shape in {"breath", "geminate"}:
        chirp &= outside
        rub &= outside
        tap &= outside
    handling = (rub | tap) & ~initial
    miscellaneous = outside & ~chirp & ~handling & (db - local > 11.0) & (db - top_floor > 13.0) & ~voiced
    click = np.zeros(len(times), dtype=bool)
    sustained = _sustained_mask(times, timing)
    if shape not in {"breath", "geminate"} and np.any(sustained):
        # Voiced frames are excluded from the other detectors, so a click or a
        # chirp over the held vowel was previously invisible.
        click = sustained & (features["click_excess"] >= CLICK_EXCESS_DB) & (features["click_db"] > top_floor)
        chirp |= sustained & _vowel_chirp(features, sustained)
    result = []
    for kind, mask, minimum, maximum in (
        ("possible_chirp", chirp, 0.025, 0.75),
        ("possible_handling_or_tap", handling, 0.015, 1.0),
        ("possible_click", click & ~handling, 0.0, 0.06),
        ("external_transient", miscellaneous, 0.010, 0.40),
    ):
        for lo, hi in _groups(mask, 1):
            segment = slice(lo, hi)
            if not minimum <= (hi - lo) * cfg.hop_s <= maximum:
                continue
            if kind == "possible_chirp":
                ridge = features["ridge_hz"][segment]
                if np.max(abs(np.diff(ridge)), initial=0) > 1300:
                    continue
            center = float(np.median(times[segment]))
            location = "before_consonant" if center < start else "after_release" if center > end else "within_speech"
            result.append({
                "kind": kind,
                "location": location,
                "start_s": round(max(0.0, float(times[lo] - cfg.hop_s / 2)), 4),
                "end_s": round(min(duration, float(times[hi - 1] + cfg.hop_s / 2)), 4),
                "peak_dbfs": round(float(np.max(db[segment])), 2),
            })
    return sorted(result, key=lambda a: (a["start_s"], a["kind"]))


def _sustained_mask(times, timing):
    """Frames of the held vowel, away from the consonant transition and the release."""
    vowel, stable_lo = timing.get("vowel_onset_s"), timing.get("stable_start_s")
    stable_hi = timing.get("stable_end_s")
    if vowel is None or stable_lo is None or stable_hi is None:
        return np.zeros(len(times), dtype=bool)
    release = timing.get("release_start_s")
    upper = min(stable_hi, release) if release is not None else stable_hi
    return (times >= max(vowel + 0.06, stable_lo)) & (times <= upper - 0.02)


def _vowel_chirp(features, sustained):
    """Narrowband high-frequency energy that the vowel's own spectrum does not explain."""
    spectra = features["smooth_hi"]
    if spectra.shape[1] < 9 or np.count_nonzero(sustained) < 10:
        return np.zeros(len(sustained), dtype=bool)
    # Novelty is measured over about 290 Hz so that vibrato or drift moving a
    # harmonic within its neighborhood does not count as new energy.
    wide = ndimage.uniform_filter1d(spectra, size=5, axis=1, mode="nearest")
    reference = np.median(wide[sustained], axis=0)
    novelty = 10 * np.log10(np.maximum(wide, 1e-14) / np.maximum(reference, 1e-14))
    rows = np.arange(len(spectra))
    radius = 3  # Half the support of the 3-bin and 5-bin smoothing stages.
    strongest = np.argmax(novelty[:, radius:-radius], axis=1) + radius
    # The narrow peak nearest the novel band decides share and harmonicity.
    neighborhood = strongest[:, None] + np.arange(-radius, radius + 1)
    raw = features["raw_hi"]
    peak = neighborhood[rows, np.argmax(raw[rows[:, None], neighborhood], axis=1)]
    total = np.maximum(spectra.sum(axis=1), 1e-14) / 3
    share = spectra[rows, peak] / total
    frequencies = features["hi_hz"]
    spacing = float(np.median(np.diff(frequencies)))
    # The 1800 Hz search boundary may cut through a strong speech harmonic.
    # An interior, well-resolved spectral peak is required.
    complete_peak = (peak >= radius) & (peak < spectra.shape[1] - radius)
    candidate = (novelty[rows, strongest] >= CHIRP_NOVELTY_DB) & (share >= CHIRP_SHARE) & complete_peak
    # Estimate a peak between FFT bins. A 24 ms frame gives about 42 Hz/bin.
    interior = np.clip(peak, 1, len(frequencies) - 2)
    left, center, right = np.log(np.maximum(raw[rows[:, None], interior[:, None] + [-1, 0, 1]], 1e-14)).T
    curvature = left - 2 * center + right
    shift = np.divide(0.5 * (left - right), curvature, out=np.zeros(len(rows)), where=curvature < 0)
    peak_hz = frequencies[peak] + spacing * np.clip(shift, -0.5, 0.5)
    f0 = features["f0"]
    voiced = f0 > 0
    nearest = np.rint(peak_hz / np.where(voiced, f0, 1)) * f0
    distance = np.abs(peak_hz - nearest)
    exact_harmonic = voiced & (distance <= 0.6 * spacing)
    near_harmonic = voiced & (distance <= 1.5 * spacing)
    candidate &= ~(near_harmonic & (novelty[rows, strongest] < CHIRP_STRONG_DB))
    result = np.zeros(len(sustained), dtype=bool)
    # A moving ridge may cross a harmonic and stay clearly separate elsewhere.
    # Keep its continuous candidate run when there is repeated off-harmonic evidence.
    for lo, hi in _groups(sustained & candidate, 1):
        evidence = np.count_nonzero(candidate[lo:hi] & ~exact_harmonic[lo:hi])
        if evidence >= max(2, np.ceil(0.30 * (hi - lo))):
            result[lo:hi] = candidate[lo:hi]
    return result


def _pitch_metrics(features, pitch_mask, voiced_mask, primary, shape, cfg):
    names = ("C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B")
    times, f0 = features["times"], features["f0"]
    flags = []
    result = dict.fromkeys((
        "median_f0_hz", "minimum_stable_f0_hz", "closest_note", "cents_from_c4", "pitch_p90_p10_cents",
        "pitch_mad_cents", "pitch_drift_cents", "pitch_slope_cents_per_s",
        "largest_pitch_change_cents", "octave_disagreement_pct", "pitch_crosscheck_error_pct",
        "pitch_crosscheck_median_abs_cents",
    ))
    result["voiced_duration_s"] = 0.0
    result["stable_voiced_duration_s"] = 0.0
    result["pitch_estimator"] = "unvoiced event" if shape in {"breath", "geminate"} else (
        "Praat autocorrelation with YIN cross-check" if parselmouth is not None else "YIN cumulative mean normalized difference"
    )
    result["pitch_behavior"] = "unvoiced" if shape in {"breath", "geminate"} else "no reliable vowel F0"
    result["pitch_corrected_octave_frames"] = int(np.count_nonzero(pitch_mask & features["corrected"]))
    result["low_pitch_fan_rejections_pct"] = None
    if primary:
        result["voiced_duration_s"] = np.count_nonzero(voiced_mask[slice(*primary)]) * cfg.hop_s
    if not np.any(pitch_mask):
        return result, flags
    result["stable_voiced_duration_s"] = np.count_nonzero(pitch_mask) * cfg.hop_s
    result["low_pitch_fan_rejections_pct"] = float(100 * np.mean(features["broad_low_rejected"][pitch_mask]))
    pitch = f0[pitch_mask]
    centers = times[pitch_mask]
    ref = float(440 * 2 ** ((60 - 69) / 12))
    cents = 1200 * np.log2(pitch / ref)
    median = float(np.median(pitch))
    note_midi = int(np.rint(69 + 12 * np.log2(median / 440)))
    span = float(np.percentile(cents, 90) - np.percentile(cents, 10))
    result.update(
        median_f0_hz=median,
        minimum_stable_f0_hz=float(np.min(pitch)),
        closest_note=f"{names[note_midi % 12]}{note_midi // 12 - 1}",
        cents_from_c4=float(1200 * np.log2(median / ref)),
        pitch_p90_p10_cents=span,
        pitch_mad_cents=float(np.median(np.abs(cents - np.median(cents)))),
    )
    both = pitch_mask & (features["f_yin"] > 0) & (features["f_praat"] > 0)
    if np.any(both):
        error = np.abs(features["divergence"][both])
        result.update(
            octave_disagreement_pct=float(100 * np.mean((error >= 1000) & (error <= 1400))),
            pitch_crosscheck_error_pct=float(100 * np.mean(error > 125)),
            pitch_crosscheck_median_abs_cents=float(np.median(error)),
        )
        if result["pitch_crosscheck_error_pct"] > 12 and np.count_nonzero(both) >= 8:
            flags.append("pitch_estimator_disagreement")
    if len(cents) < 6:
        result["pitch_behavior"] = "insufficient voiced frames"
        return result, flags
    third = max(2, len(cents) // 3)
    drift = float(np.median(cents[-third:]) - np.median(cents[:third]))
    slope = float(stats.theilslopes(cents, centers).slope)
    consecutive = np.diff(centers) <= 1.6 * cfg.hop_s
    abrupt = float(np.max(np.abs(np.diff(cents))[consecutive], initial=0))
    result.update(
        pitch_drift_cents=drift,
        pitch_slope_cents_per_s=slope,
        largest_pitch_change_cents=abrupt,
    )
    if abrupt > cfg.abrupt_cents:
        flags.append("abrupt_pitch_change")
    if abs(drift) > cfg.drift_cents and abs(drift) >= 0.55 * span:
        flags.append("pitch_drift")
    residual = cents - slope * (centers - centers[0])
    detrended_span = float(np.percentile(residual, 90) - np.percentile(residual, 10))
    if span > cfg.instability_cents and detrended_span > cfg.instability_cents:
        flags.append("pitch_instability")
    result["pitch_behavior"] = (
        "estimator disagreement" if "pitch_estimator_disagreement" in flags
        else "abrupt change" if "abrupt_pitch_change" in flags
        else "variable sustained pitch" if "pitch_instability" in flags
        else "gradual drift" if "pitch_drift" in flags
        else "stable away from C4" if abs(result["cents_from_c4"]) > 50
        else "stable near C4"
    )
    return result, flags


def _series(path, alias, cfg):
    rate, data, metadata = read_audio(path)
    audio = _mono(data)
    shape = family(alias)
    features = _extract(audio, rate, cfg)
    timing, flags, good_pitch, voiced, primary, initial_floor = _timing(
        features, shape, metadata["duration_s"], cfg,
    )
    return rate, audio, metadata, shape, features, timing, flags, good_pitch, voiced, primary, initial_floor


def _round_record(row):
    for key, value in row.items():
        if isinstance(value, (float, np.floating)):
            row[key] = round(float(value), 4)
        elif key in {"noise_windows_s", "separate_voiced_segments_s"}:
            row[key] = [_round_list(window, 4) for window in value]
    return row


def analyze(path: str | Path, alias: str, *, config: AnalysisConfig | None = None) -> dict:
    """Measure the actual file. Timing and pitch estimates should be auditioned in OpenUtau."""
    cfg = config or AnalysisConfig()
    rate, _, metadata, shape, features, timing, flags, good_pitch, voiced, primary, initial_floor = _series(path, alias, cfg)
    duration = metadata["duration_s"]
    noise = _noise_measurement(features, timing, initial_floor, duration, cfg)
    floor = noise["noise_floor_dbfs"]
    artifacts = _artifact_candidates(features, timing, floor if floor is not None else initial_floor, shape, duration, cfg)
    for artifact in artifacts:
        if artifact["location"] == "within_speech":
            good_pitch &= ~((features["times"] >= artifact["start_s"] - cfg.hop_s)
                            & (features["times"] <= artifact["end_s"] + cfg.hop_s))
    pitch, pitch_flags = _pitch_metrics(features, good_pitch, voiced, primary, shape, cfg)
    flags.extend(pitch_flags)
    if metadata["clipping_count"]:
        flags.append("clipping")
    if max(abs(x) for x in metadata["channel_dc_offsets"]) > 0.0025:
        flags.append("dc_offset")
    if noise["noise_reference_duration_s"] < 0.09:
        flags.append("unclear_noise_floor")
    elif noise["snr_db"] is not None:
        if noise["snr_db"] < cfg.low_snr_db:
            flags.append("low_snr")
        elif noise["snr_db"] < cfg.weak_snr_db:
            flags.append("background_noise")
    if rate < 22050:
        flags.append("low_sample_rate")
    flags.extend(artifact["kind"] for artifact in artifacts)
    cv_confidence = "unvoiced event" if shape in {"breath", "geminate"} else "estimated"
    if "no_reliable_voicing" in flags or "consonant_onset_uncertain" in flags or "short_stable_region" in flags:
        cv_confidence = "low"
    return _round_record({
        **metadata, "estimated_alias": alias, "phoneme_family": shape,
        "is_breath": shape == "breath", "breath": shape == "breath",
        "timing_confidence": cv_confidence,
        **timing, **noise, **pitch, "artifacts": artifacts, "flags": list(dict.fromkeys(flags)),
    })


def pitch_contour(path: str | Path, alias: str = "", *, config: AnalysisConfig | None = None):
    """Return time and F0 arrays with non-vocal or unvoiced positions set to zero."""
    cfg = config or AnalysisConfig()
    _, _, _, _, features, _, _, _, voiced, primary, _ = _series(path, alias, cfg)
    mask = np.zeros_like(voiced)
    if primary:
        mask[slice(*primary)] = voiced[slice(*primary)]
    return features["times"], np.where(mask, features["f0"], 0.0)


def plots(path: str | Path, row: dict, out: str | Path) -> Path:
    """Plot waveform, wideband spectrogram, pitch cross-check and RMS envelope."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = AnalysisConfig()
    alias = row.get("estimated_alias", Path(path).stem)
    rate, audio, _, _, features, _, _, _, voiced, primary, _ = _series(path, alias, cfg)
    times = features["times"]
    out = Path(out)
    if out.suffix.lower() != ".png":
        out = out / f"{Path(path).stem}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(11, 7.8), layout="constrained")
    display_step = max(1, len(audio) // 30_000)
    if display_step > 1:
        blocks = audio[: len(audio) // display_step * display_step].reshape(-1, display_step)
        display_times = np.arange(len(blocks)) * display_step / rate
        axes[0].fill_between(display_times, blocks.min(axis=1), blocks.max(axis=1), color="#155f6a", linewidth=0)
    else:
        axes[0].plot(np.arange(len(audio)) / rate, audio, color="#155f6a", linewidth=0.6)
    axes[0].set_ylabel("Amplitude")
    window = min(len(audio), max(64, round(rate * 0.022)))
    frequencies, t, stft = signal.stft(audio, rate, nperseg=window, noverlap=window * 7 // 8)
    image = 20 * np.log10(np.maximum(1e-7, abs(stft)))
    high = min(8500, rate / 2)
    finite = image[(frequencies <= high)]
    color_top = min(0, float(np.max(finite)) + 3)
    axes[1].pcolormesh(t, frequencies, image, shading="auto", cmap="magma", vmin=color_top - 70, vmax=color_top)
    axes[1].set_ylim(0, high)
    axes[1].set_ylabel("Frequency (Hz)")
    cross = np.where(voiced & (features["f_yin"] > 0), features["f_yin"], np.nan)
    if np.any(np.isfinite(cross)):
        axes[2].plot(times, cross, ".", markersize=2.5, color="#ca8018", alpha=0.65, label="YIN cross-check")
    if primary:
        mask = np.zeros(len(times), dtype=bool)
        mask[slice(*primary)] = voiced[slice(*primary)]
        axes[2].plot(times, np.where(mask, features["f0"], np.nan), ".", color="#155f6a", markersize=3.0, label="Primary F0")
        sample = features["f0"][mask]
        if len(sample):
            axes[2].set_ylim(max(0, min(261.63, np.min(sample) - 25)), max(290, np.max(sample) + 25))
    axes[2].axhline(261.63, color="#7f8994", linewidth=0.8, linestyle=":", label="C4 reference")
    axes[2].set_ylabel("Pitch (Hz)")
    axes[2].legend(loc="upper right", fontsize=7)
    axes[3].plot(times, features["db"], linewidth=0.9, color="#155f6a")
    if row.get("noise_floor_dbfs") is not None:
        axes[3].axhline(row["noise_floor_dbfs"], color="#7f8994", linestyle=":", linewidth=0.9)
    axes[3].set_ylabel("RMS (dBFS)")
    axes[3].set_xlabel("Time (s)")
    labels = (
        ("consonant_onset_s", "#87753a", "Consonant"),
        ("vowel_onset_s", "#395ea3", "Vowel"),
        ("release_start_s", "#95567e", "Release"),
        ("useful_end_s", "#315f3f", "Useful end"),
    )
    lo, hi = row.get("stable_start_s"), row.get("stable_end_s")
    for axis in axes:
        if lo is not None and hi is not None:
            axis.axvspan(lo, hi, color="#3ba4b4", alpha=0.10)
        for key, color, _ in labels:
            tick = row.get(key)
            if tick is not None:
                axis.axvline(tick, color=color, linewidth=0.75, alpha=0.80)
        for artifact in row.get("artifacts", []):
            axis.axvspan(artifact["start_s"], artifact["end_s"], color="#c44e46", alpha=0.20)
    for key, color, name in labels:
        if row.get(key) is not None:
            axes[3].plot([], [], color=color, linewidth=0.8, label=name)
    if any(row.get(key) is not None for key, _, _ in labels):
        axes[3].legend(loc="upper right", fontsize=7, ncol=2)
    axes[3].set_xlim(0, len(audio) / rate)
    flags = ", ".join(row.get("flags", []))
    from matplotlib import font_manager

    title_font = next(
        (font.name for font in font_manager.fontManager.ttflist if font.name in ("Noto Sans CJK JP", "Noto Sans CJK SC")),
        None,
    )
    title_alias = alias if title_font or alias.isascii() else alias.encode("unicode_escape").decode("ascii")
    fig.suptitle(f"{title_alias} recording diagnostics" + (f"\n{flags}" if flags else ""), fontfamily=title_font)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out
