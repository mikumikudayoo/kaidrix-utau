"""Deterministic synthetic recordings for public tests. No real voice data is used.

The voice model is a jittered pulse train through a spectral tilt and three
formant resonators, high-passed at 50 Hz like a phone microphone. It is not a
perceptual model of any singer; it gives the analysis realistic harmonic
structure, aspiration noise and amplitude envelopes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

RATE = 44100
FORMANTS = {
    "a": ((800, 80), (1200, 90), (2600, 120)),
    "i": ((300, 60), (2300, 100), (3000, 120)),
    "u": ((350, 60), (1300, 90), (2400, 120)),
    "e": ((450, 70), (1900, 100), (2600, 120)),
    "o": ((500, 70), (850, 80), (2600, 120)),
}


def timeline(seconds: float) -> np.ndarray:
    return np.arange(round(seconds * RATE)) / RATE


def vowel(seconds, f0, rng, kind="a", cents=None, peak=0.12):
    """A sustained vowel; cents(t) adds a pitch trajectory relative to f0."""
    n = round(seconds * RATE)
    t = np.arange(n) / RATE
    offset = np.zeros(n) if cents is None else cents(t)
    wander = 0.004 * np.cumsum(rng.standard_normal(n)) / np.sqrt(np.arange(1, n + 1))
    phase = np.cumsum(f0 * 2 ** (offset / 1200) * (1 + wander)) / RATE
    pulses = np.zeros(n)
    pulses[np.flatnonzero(np.diff(np.floor(phase)) > 0)] = 1.0
    y = signal.lfilter([1], [1, -0.85], pulses) + 0.02 * rng.standard_normal(n)
    for frequency, bandwidth in FORMANTS[kind]:
        radius = np.exp(-np.pi * bandwidth / RATE)
        theta = 2 * np.pi * frequency / RATE
        y = signal.lfilter([1 - radius], [1, -2 * radius * np.cos(theta), radius ** 2], y)
    y = signal.sosfiltfilt(signal.butter(2, 50, btype="highpass", fs=RATE, output="sos"), y)
    return peak * y / np.max(np.abs(y))


def voice_bar(seconds, f0, rng, peak=0.02, cutoff=400, order=4):
    """Closed-tract phonation: the pulse train low-passed near F0, as in prevoicing or a voiced /z/."""
    n = round(seconds * RATE)
    phase = np.cumsum(np.full(n, f0 * (1 + 0.002 * rng.standard_normal()))) / RATE
    pulses = np.zeros(n)
    pulses[np.flatnonzero(np.diff(np.floor(phase)) > 0)] = 1.0
    y = signal.sosfilt(signal.butter(order, cutoff, fs=RATE, output="sos"), signal.lfilter([1], [1, -0.85], pulses))
    y = signal.sosfiltfilt(signal.butter(2, 50, btype="highpass", fs=RATE, output="sos"), y)
    return peak * y / np.max(np.abs(y))


def envelope(t, start, end, rise=0.05, fall=0.25):
    return np.clip((t - start) / rise, 0, 1) * np.clip((end - t) / fall, 0, 1)


def place(total_s, start_s, audio):
    out = np.zeros(round(total_s * RATE))
    i = round(start_s * RATE)
    piece = audio[: max(0, len(out) - i)]
    out[i:i + len(piece)] += piece
    return out


def fan(n, rng, rms):
    """Low-pass broadband noise with a motor tone, a stand-in for an electric fan."""
    x = signal.sosfilt(signal.butter(2, 700, fs=RATE, output="sos"), rng.standard_normal(n))
    x = x + 0.4 * np.sin(2 * np.pi * 118 * np.arange(n) / RATE)
    return rms * x / np.sqrt(np.mean(x ** 2))


def take(total_s, f0, rng, kind="a", start=0.7, end=2.3, fall=0.25, cents=None, peak=0.12):
    """A complete vowel take with silence on both sides."""
    t = timeline(total_s)
    return place(total_s, start, vowel(end - start, f0, rng, kind, cents, peak)) * envelope(t, start, end, 0.05, fall)


def click(t, center, peak=0.3):
    """A 1.5 ms broadband handling click."""
    return peak * np.exp(-((t - center) / 0.0015) ** 2) * np.sign(np.sin(2 * np.pi * 90 * (t - center) + 0.5))


def bird_chirps(t, starts, peak=0.02, length=0.06, high=5200, low=2800):
    """Fast downward sweeps, the usual shape of a short bird call."""
    out = np.zeros_like(t)
    for start in starts:
        window = (t > start) & (t < start + length)
        out += peak * signal.chirp(t - start, high, length, low) * window
    return out


def write(path: Path, audio: np.ndarray) -> Path:
    pcm = np.round(np.clip(audio, -1, 32767 / 32768) * 32768).astype(np.int16)
    wavfile.write(path, RATE, pcm)
    return path
