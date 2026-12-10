"""Opt-in conservative restoration with unchanged recording coordinates."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
from scipy import fft, ndimage, signal
from scipy.io import wavfile


BURST_LOOKBACK_S = 0.12


@dataclass(frozen=True)
class RestoreConfig:
    denoise: bool = True
    max_reduction_db: float = 5.0
    low_band_fallback: bool = True
    min_profile_s: float = 0.28
    min_snr_db: float = 12.0
    max_snr_db: float = 40.0
    min_snr_improvement_db: float = 1.2
    max_vowel_loss_db: float = 0.45
    max_vowel_residual_db: float = -28.0
    dc_threshold: float = 0.001
    level_quiet_samples: bool = True
    quiet_threshold_dbfs: float = -28.0
    quiet_target_dbfs: float = -24.0
    max_gain_db: float = 3.0
    peak_headroom_dbfs: float = -1.0
    attenuate_external_artifacts: bool = True
    # Rumble below the voice's fundamental (handling, desk or HVAC noise) that is
    # nearly as strong as the voice makes Worldline resynthesize the vowel as noise.
    subfundamental_highpass: bool = True
    subfundamental_cutoff_hz: float = 120.0
    subfundamental_max_cutoff_ratio: float = 0.5
    subfundamental_min_f0_hz: float = 200.0
    subfundamental_trigger_db: float = -6.0
    subfundamental_max_voice_change_db: float = 0.05
    output_sample_rate: int = 44100


def _db(value):
    return 20 * math.log10(max(float(value), 1e-8))


def _rms(values):
    return np.sqrt(np.mean(values ** 2)) if len(values) else 0.0


def _audio(values):
    if np.issubdtype(values.dtype, np.signedinteger):
        values = values.astype(np.float64) / (1 << (values.dtype.itemsize * 8 - 1))
    elif values.dtype == np.uint8:
        values = (values.astype(np.float64) - 128) / 128.0
    else:
        values = values.astype(np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("Input WAV contains non-finite samples")
    if values.ndim == 1:
        return values
    mixed = values.mean(axis=1)
    centered = values - np.median(values, axis=0)
    channel_power = np.mean(centered ** 2, axis=0)
    louder = np.argmax(channel_power)
    if np.var(mixed) < 0.25 * channel_power[louder]:
        return values[:, louder]
    return mixed


def _bounded_time(row, key, duration):
    value = row.get(key)
    return None if value is None or not math.isfinite(value) else min(duration, max(0, value))


def _protected_onset(row, onset):
    family = (row.get("phoneme_family") or "").removeprefix("palatalized_")
    if onset is None or family not in {"plosive", "affricate"}:
        return onset
    # An isolated release burst can be labeled as a tap when weak aspiration
    # separates it from the vowel. Keep it and its lead-in in the dry signal.
    protected = onset
    for artifact in row.get("artifacts") or []:
        start, end = artifact.get("start_s"), artifact.get("end_s")
        if (artifact.get("kind") == "possible_handling_or_tap" and start is not None and end is not None
                and 0 <= start < end and onset - BURST_LOOKBACK_S <= end <= onset + 0.01):
            protected = min(protected, start)
    return protected


def _windows(row, duration, minimum, onset):
    end = _bounded_time(row, "speech_end_s", duration)
    if onset is not None and end is not None and end <= onset:
        return []
    safe = []
    if onset is not None and onset - 0.12 >= minimum:
        safe.append((0.02, onset - 0.10))
    if end is not None and duration - end - 0.18 >= minimum:
        safe.append((end + 0.16, duration - 0.02))
    preferred = row.get("noise_windows_s") or []
    windows = []
    for lower, upper in safe:
        for first, last in preferred:
            a, b = max(lower, first), min(upper, last)
            if b - a >= minimum:
                windows.append((a, b))
    return windows + safe


def _choose_profile(x, sr, windows, minimum, low_band=None):
    all_candidates = []
    block = max(1, round(0.02 * sr))
    for a, b in windows:
        width = min(0.48, b - a)
        count = max(1, 1 + math.ceil((b - a - width) / 0.10))
        for left in np.linspace(a, b - width, count):
            start, stop = round(left * sr), round((left + width) * sr)
            original = x[start:stop]
            if len(original) < round(minimum * sr):
                continue
            centered = original - np.median(original)
            blocks = centered[:len(centered) // block * block].reshape(-1, block)
            levels = 20 * np.log10(np.maximum(1e-8, np.sqrt(np.mean(blocks ** 2, axis=1))))
            lo, median, hi = np.percentile(levels, [10, 50, 90])
            peak = _db(np.max(np.abs(centered)))
            if low_band is None:
                if median < -75 or hi - lo > 4.5 or peak - median > 18:
                    continue
            else:
                low = low_band[start:stop]
                middle = len(low) // 2
                low_levels = [_db(_rms(part)) for part in (low[:middle], low[middle:])]
                ratios = [_rms(low_part) / max(1e-8, _rms(full_part)) for low_part, full_part in
                          ((low[:middle], centered[:middle]), (low[middle:], centered[middle:]))]
                if (min(low_levels) < -57 or abs(low_levels[0] - low_levels[1]) > 5
                        or min(ratios) < 0.69 or peak - median > 20):
                    continue
            all_candidates.append((median, float(left), float(left + width)))
    if not all_candidates:
        return None
    _, left, right = min(all_candidates)
    return left, right


def _smoothstep(values):
    values = np.clip(values, 0, 1)
    return values ** 2 * (3 - 2 * values)


def _reduce_noise(x, sr, interval, vowel_onset, onset, release_start, speech_end, cfg, low_band_hz=None):
    size = fft.next_fast_len(round(0.046 * sr))
    hop = size // 4
    frequencies, times, spectrum = signal.stft(x, sr, nperseg=size, noverlap=size - hop)
    left, right = interval
    split = left + (right - left) * 0.66
    training = (times >= left + size / (2 * sr)) & (times <= split - size / (2 * sr))
    if np.count_nonzero(training) < 6:
        return x.copy()

    power = np.abs(spectrum) ** 2
    profile = np.median(power[:, training], axis=1)
    profile = np.maximum(profile, 1e-15)
    local_power = ndimage.uniform_filter1d(power, size=5, axis=1, mode="nearest")
    ratio = np.clip(profile[:, None] / np.maximum(local_power, profile[:, None]), 0, 1)
    ratio = ndimage.gaussian_filter1d(ratio, 0.65, axis=0)
    floor = 10 ** (-cfg.max_reduction_db / 20)
    gain = np.maximum(floor, 1 - 0.70 * ratio)
    if low_band_hz is None:
        useful_frequency = _smoothstep((frequencies - 25) / 45) * _smoothstep((5700 - frequencies) / 2200)
    else:
        useful_frequency = _smoothstep((frequencies - 10) / 24)
        useful_frequency *= _smoothstep((1.35 * low_band_hz - frequencies) / (0.55 * low_band_hz))
    gain = 1 - (1 - gain) * useful_frequency[:, None]
    # The frequency smoothing above spreads the attenuation of noise bins onto
    # adjacent harmonic peaks. Taking the largest gain within one bin on either
    # side keeps a resolved harmonic at its own gain. On the fan-noise fixtures this
    # cut the largest harmonic deviation from the clean vowel by about a third
    # while the noise-reduction error changed by 0.1 to 1.0 dB (see AUDIT.md).
    gain = ndimage.maximum_filter1d(gain, size=3, axis=0)
    _, wet = signal.istft(spectrum * gain, sr, nperseg=size, noverlap=size - hop)

    # Blend in the time domain so window leakage cannot modify protected articulation.
    t = np.arange(len(x)) / sr
    before = 1 - _smoothstep((t - onset + 0.16) / 0.08)
    after = _smoothstep((t - vowel_onset - 0.08) / 0.11)
    # Preserve the end of the sustained vowel and its natural release.
    after *= 1 - _smoothstep((t - release_start + 0.085) / 0.085)
    # Tail noise may be used for holdout, but protection must continue past the fade.
    if speech_end is not None:
        after = np.maximum(after, _smoothstep((t - speech_end - 0.06) / 0.09))
    weight = np.maximum(before, after)
    return x + (wet[:len(x)] - x) * weight


def _band_db(x, sr, lo, hi):
    if len(x) < 2048:
        return None
    frequencies, power = signal.welch(x, sr, nperseg=min(8192, len(x)))
    band = (frequencies >= lo) & (frequencies < hi)
    return 10 * math.log10(max(float(np.sum(power[band])), 1e-16)) if np.any(band) else None


def _subfundamental_highpass(y, sr, stable, f0, cfg):
    """Remove rumble within the measured stable vowel and retain dry articulation.

    Returns (filtered or None, cutoff, rumble level relative to the voice band,
    voice-band level change). F0 is the lowest measured stable pitch, so a
    brief lower pitch cannot be hidden by a higher median. The zero-phase
    filter is only accepted when the stable voice band changes by at most
    `subfundamental_max_voice_change_db`.
    """
    if f0 is None or not math.isfinite(f0) or f0 < cfg.subfundamental_min_f0_hz or stable.stop - stable.start < round(0.14 * sr):
        return None, None, None, None
    cutoff = min(cfg.subfundamental_cutoff_hz, cfg.subfundamental_max_cutoff_ratio * f0)
    if not 20 < cutoff < sr / 2:
        return None, None, None, None
    vowel = y[stable]
    rumble = _band_db(vowel, sr, 20.0, cutoff)
    voice = _band_db(vowel, sr, 1.25 * cutoff, 8000.0)
    if rumble is None or voice is None:
        return None, cutoff, None, None
    relative = rumble - voice
    if relative <= cfg.subfundamental_trigger_db:
        return None, cutoff, relative, None
    voice_band = _band_db(vowel, sr, 0.8 * f0, 8000.0)
    if voice_band is None:
        return None, cutoff, relative, None
    sos = signal.butter(4, cutoff, btype="highpass", fs=sr, output="sos")
    filtered_vowel = signal.sosfiltfilt(sos, y)[stable]
    # Crossfade inside the measured region, leaving prevoicing, the attack,
    # and the release dry even when their pitch is below the stable vowel.
    fade_frames = min(max(2, round(0.02 * sr)), len(vowel) // 2)
    weight = np.ones(len(vowel))
    weight[:fade_frames] = _smoothstep(np.linspace(0, 1, fade_frames))
    weight[-fade_frames:] = weight[:fade_frames][::-1]
    mixed_vowel = vowel + (filtered_vowel - vowel) * weight
    change = _band_db(mixed_vowel, sr, 0.8 * f0, 8000.0) - voice_band
    if abs(change) > cfg.subfundamental_max_voice_change_db:
        return None, cutoff, relative, change
    filtered = y.copy()
    filtered[stable] = mixed_vowel
    return filtered, cutoff, relative, change


def _attenuate_artifacts(x, sr, row, onset, end):
    changes = []
    if onset is None or end is None:
        return changes
    lead_guard = 0.20 if "consonant_onset_uncertain" in (row.get("flags") or []) else 0.10
    duration = len(x) / sr
    for artifact in row.get("artifacts") or []:
        a, b = artifact.get("start_s"), artifact.get("end_s")
        if a is None or b is None or b <= a or b - a > 0.22:
            continue
        a, b = max(0, a), min(duration, b)
        left, right = max(0, a - 0.022), min(duration, b + 0.022)
        if not (right + lead_guard <= onset or left >= end + 0.12):
            continue
        i, j = round(left * sr), round(right * sr)
        if j <= i:
            continue
        t = np.arange(i, j) / sr
        change = 0.78 * _smoothstep((t - left) / 0.022) * _smoothstep((right - t) / 0.022)
        peak_before = _db(np.max(np.abs(x[i:j])))
        candidate = x[i:j] * (1 - change)
        peak_after = _db(np.max(np.abs(candidate)))
        if peak_before - peak_after >= 3:
            x[i:j] = candidate
            changes.append({
                "kind": artifact.get("kind"),
                "start_s": round(a, 5), "end_s": round(b, 5),
                "peak_reduction_db": round(peak_before - peak_after, 3),
            })
    return changes


def _write(destination, source, x, sr, target_rate, byte_copy):
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(dir=destination.parent, suffix=".wav")
    os.close(fd)
    temporary = Path(filename)
    try:
        if byte_copy:
            shutil.copyfile(source, temporary)
        else:
            if sr != target_rate:
                common = math.gcd(sr, target_rate)
                x = signal.resample_poly(x, target_rate // common, sr // common)
                if np.max(np.abs(x)) > 32767 / 32768:
                    x *= (32767 / 32768) / np.max(np.abs(x))
            pcm = np.round(x * 32768).clip(-32768, 32767).astype("<i2")
            wavfile.write(temporary, target_rate, pcm)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def restore(source, destination, row, config=None):
    """Restore one sample and return measurements and the acceptance decision.

    Source data and all landmarks remain in their original time coordinates.
    The profile holdout estimates objective noise reduction, not audibility.
    """
    cfg = RestoreConfig(**config) if isinstance(config, Mapping) else config or RestoreConfig()
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Restoration output must be separate from its original")
    sr, original = wavfile.read(source)
    if len(original) == 0:
        raise ValueError("Cannot restore an empty WAV")
    x = _audio(original)
    duration = len(x) / sr
    onset = _bounded_time(row, "consonant_onset_s", duration)
    protected_onset = _protected_onset(row, onset)
    vowel = _bounded_time(row, "vowel_onset_s", duration)
    stable_start = _bounded_time(row, "stable_start_s", duration)
    stable_end = _bounded_time(row, "stable_end_s", duration)
    useful_end = _bounded_time(row, "useful_end_s", duration)
    release_start = _bounded_time(row, "release_start_s", duration)
    speech_end = _bounded_time(row, "speech_end_s", duration)
    breath = bool(row.get("is_breath", row.get("breath", False)))
    stable = slice(0, 0)
    if stable_start is not None and stable_end is not None:
        stable = slice(round(stable_start * sr), round(stable_end * sr))
    enough_vowel = (stable.stop - stable.start) / sr >= 0.14
    actions = []
    is_compatible = sr == cfg.output_sample_rate and original.dtype == np.int16 and original.ndim == 1
    if not is_compatible:
        actions.append("PCM compatibility conversion")
    y = x.copy()
    state = "breath untouched" if breath else "disabled"
    interval = None
    evaluation = None
    residual = vowel_loss = candidate_snr_delta = None
    dc = 0.0
    gain_db = 0.0
    changes = []
    low_band_hz = None
    if not breath:
        windows = _windows(row, duration, cfg.min_profile_s, protected_onset)
        interval = _choose_profile(x, sr, windows, cfg.min_profile_s)
        f0 = row.get("median_f0_hz", row.get("f0_median_hz"))
        if interval is None and windows and cfg.denoise and cfg.low_band_fallback and f0 and f0 >= 180:
            cutoff = min(95.0, f0 * 0.36)
            sos = signal.butter(4, cutoff, btype="lowpass", fs=sr, output="sos")
            low = signal.sosfiltfilt(sos, x - np.median(x))
            interval = _choose_profile(x, sr, windows, cfg.min_profile_s, low)
            if interval is not None:
                low_band_hz = cutoff
        if interval is not None:
            quiet = x[round(interval[0] * sr):round(interval[1] * sr)]
            dc_estimate = float(np.median(quiet))
            half = len(quiet) // 2
            stable_dc = abs(np.median(quiet[:half]) - np.median(quiet[half:])) < cfg.dc_threshold / 2
            if abs(dc_estimate) >= cfg.dc_threshold and stable_dc:
                dc = dc_estimate
                y -= dc
                actions.append("DC offset removal")
            evaluation = slice(round((interval[0] + (interval[1] - interval[0]) * 0.66) * sr),
                               round(interval[1] * sr))
        if cfg.denoise:
            state = "no stationary profile"
            if interval is not None:
                state = "insufficient stable vowel"
                timed = all(t is not None for t in (onset, vowel, useful_end))
                if enough_vowel and timed and onset <= vowel <= useful_end:
                    snr = _db(_rms(y[stable])) - _db(_rms(y[evaluation]))
                    state = "outside conservative SNR range"
                    if cfg.min_snr_db <= snr <= cfg.max_snr_db:
                        wet = _reduce_noise(y, sr, interval, vowel, protected_onset, release_start or useful_end,
                                            speech_end, cfg, low_band_hz)
                        noise_gain = _db(_rms(y[evaluation])) - _db(_rms(wet[evaluation]))
                        vowel_loss = _db(_rms(y[stable])) - _db(_rms(wet[stable]))
                        candidate_snr_delta = noise_gain - vowel_loss
                        residual = _db(_rms(y[stable] - wet[stable])) - _db(_rms(y[stable]))
                        state = "withheld by metric guardrails"
                        if (candidate_snr_delta >= cfg.min_snr_improvement_db
                                and abs(vowel_loss) <= cfg.max_vowel_loss_db
                                and residual <= cfg.max_vowel_residual_db):
                            y = wet
                            state = "accepted"
                            actions.append("stationary noise reduction" if low_band_hz is None
                                           else "low-frequency noise reduction")
        if cfg.attenuate_external_artifacts:
            changes = _attenuate_artifacts(y, sr, row, protected_onset, speech_end)
            if changes:
                actions.append("external transient attenuation")
    rumble_cutoff = rumble_db = rumble_voice_change = None
    if not breath and cfg.subfundamental_highpass and enough_vowel and vowel is not None:
        timing_overrides = row.get("timing_overrides", {})
        measured_start = timing_overrides.get("stable_start_s", {}).get("measured", stable_start)
        measured_end = timing_overrides.get("stable_end_s", {}).get("measured", stable_end)
        filter_region = slice(0, 0)
        if measured_start is not None and measured_end is not None:
            # An override may shrink the safe region but cannot expand it past
            # the interval from which the minimum pitch was measured.
            filter_region = slice(round(max(vowel, stable_start, measured_start) * sr),
                                  round(min(stable_end, measured_end) * sr))
        f0 = row.get("minimum_stable_f0_hz")
        filtered, rumble_cutoff, rumble_db, rumble_voice_change = _subfundamental_highpass(y, sr, filter_region, f0, cfg)
        if filtered is not None:
            y = filtered
            actions.append("sub-fundamental rumble high-pass")
        else:
            rumble_cutoff = None
    if not breath:
        if cfg.level_quiet_samples and enough_vowel and evaluation is not None:
            vowel_level = _db(_rms(y[stable]))
            snr = vowel_level - _db(_rms(y[evaluation]))
            if vowel_level < cfg.quiet_threshold_dbfs and snr >= 20:
                peak_room = cfg.peak_headroom_dbfs - _db(np.max(np.abs(y)))
                gain_db = max(0.0, min(cfg.max_gain_db, cfg.quiet_target_dbfs - vowel_level, peak_room))
                if gain_db >= 0.5:
                    y *= 10 ** (gain_db / 20)
                    actions.append("quiet sample gain")
                else:
                    gain_db = 0.0
    if actions and (np.max(y) > 32767 / 32768 or np.min(y) < -1):
        peak_adjustment = cfg.peak_headroom_dbfs - _db(np.max(np.abs(y)))
        y *= 10 ** (peak_adjustment / 20)
        gain_db += peak_adjustment
        actions.append("peak headroom")
    _write(destination, source, y, sr, cfg.output_sample_rate, not actions)

    before_noise = _db(_rms(x[evaluation] - dc)) if evaluation is not None else None
    after_noise = _db(_rms(y[evaluation])) if evaluation is not None else None
    before_snr = _db(_rms(x[stable] - dc)) - before_noise if enough_vowel and before_noise is not None else None
    after_snr = _db(_rms(y[stable])) - after_noise if enough_vowel and after_noise is not None else None
    return {
        "applied": bool(actions),
        "actions": actions,
        "noise_profile_state": state,
        "restoration_snr_before_db": before_snr,
        "restoration_snr_after_db": after_snr,
        "restoration_noise_before_dbfs": before_noise,
        "restoration_noise_after_dbfs": after_noise,
        "restoration_peak_before_dbfs": _db(np.max(np.abs(x))),
        "restoration_peak_after_dbfs": _db(np.max(np.abs(y))),
        "restoration_residual_db": residual,
        "restoration_candidate_snr_delta_db": candidate_snr_delta,
        "restoration_candidate_vowel_loss_db": vowel_loss,
        "restoration_dc_removed": dc,
        "restoration_profile_start_s": interval[0] if interval else None,
        "restoration_profile_end_s": interval[1] if interval else None,
        "restoration_profile_low_band_hz": low_band_hz,
        "restoration_protected_onset_s": protected_onset,
        "restoration_gain_db": gain_db,
        "restoration_artifacts_attenuated": changes,
        "restoration_subfundamental_db": rumble_db,
        "restoration_highpass_hz": rumble_cutoff,
        "restoration_highpass_voice_change_db": rumble_voice_change,
    }
