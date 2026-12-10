"""Validate USTX generation and the optional pinned native synthesis path."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import yaml
from scipy.io import wavfile

from synthesis import (
    FRQ_HEADER, HOP, RATE, Worldline, frequency_amplitude, frequency_path, is_unpitched, make_frequency_data, make_tests,
    parse_freq, pitched_wavs, read_audio, read_oto, render_section, verify_frequency_source,
)


class SynthesisTest(unittest.TestCase):
    def test_ustx_contains_each_primary_alias(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            aliases = ["あ", "か", "さ", "ん", "息"]
            make_tests(out, aliases)
            project = yaml.safe_load((out / "kaidrix-test.ustx").read_text(encoding="utf-8"))
            self.assertEqual(project["ustx_version"], "0.6")
            self.assertEqual(project["tracks"][0]["phonemizer"], "OpenUtau.Core.DefaultPhonemizer")
            self.assertEqual(
                {n["lyric"] for n in project["voice_parts"][0]["notes"]}, set(aliases),
            )
            self.assertNotIn(
                "の", [n["lyric"] for part in project["voice_parts"] for n in part["notes"]],
            )
            # OpenUtau cannot load a note without pitch and vibrato blocks.
            for part in project["voice_parts"]:
                for note in part["notes"]:
                    self.assertEqual(len(note["pitch"]["data"]), 2)
                    self.assertIs(note["pitch"]["snap_first"], False)
                    self.assertEqual(note["vibrato"]["length"], 0)

    def test_decode_cache_follows_wav_bytes_with_unchanged_metadata(self):
        with TemporaryDirectory() as folder:
            wav = Path(folder) / "test.wav"
            original = np.full(RATE, 1000, dtype=np.int16)
            changed = np.full(RATE, -1000, dtype=np.int16)
            wavfile.write(wav, RATE, original)
            unmodified = wav.stat()
            before = read_audio(wav)
            wavfile.write(wav, RATE, changed)
            with patch.object(Path, "stat", return_value=unmodified):
                after = read_audio(wav)
            np.testing.assert_array_equal(after, -before)

    def test_frequency_format_detects_malformed_data(self):
        frame = np.array([[250, 1000], [0, 36]], dtype="<f8").tobytes()
        raw = FRQ_HEADER.pack(b"FREQ0003", HOP, 250, bytes(16), 2) + frame
        hop, mean, values = parse_freq(raw)
        self.assertEqual((hop, mean, values.shape), (HOP, 250, (2, 2)))
        with self.assertRaisesRegex(ValueError, "length"):
            parse_freq(raw[:-1])

    def test_frequency_generation_replaces_stale_frq_with_same_amplitudes(self):
        class TestEngine:
            def f0(self, audio):
                frequencies = np.fft.rfftfreq(audio.size, 1 / RATE)
                peak = frequencies[np.argmax(np.abs(np.fft.rfft(audio)))]
                return np.full(audio.size // HOP - 1, peak, dtype=float)

        with TemporaryDirectory() as folder:
            root = Path(folder)
            wav = root / "あ.wav"
            pcm = np.rint(6000 * np.sin(2 * np.pi * 250 * np.arange(RATE) / RATE)).astype(np.int16)
            wavfile.write(wav, RATE, pcm)
            (root / "oto.ini").write_text("あ.wav=あ,0,10,-500,5,2\n", encoding="utf-8")
            aliases = read_oto(root)
            engine = TestEngine()
            make_frequency_data(engine, aliases)
            frq = frequency_path(wav)
            stale = frq.read_bytes()
            _, old_pitch, _ = parse_freq(stale)
            self.assertEqual(old_pitch, 250)
            old_stat = wav.stat()
            old_audio = read_audio(wav)

            wavfile.write(wav, RATE, np.abs(pcm))
            os.utime(wav, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
            self.assertEqual(wav.stat().st_size, old_stat.st_size)
            np.testing.assert_array_equal(frequency_amplitude(read_audio(wav)), frequency_amplitude(old_audio))
            verify_frequency_source(stale, read_audio(wav))
            make_frequency_data(engine, aliases)
            _, new_pitch, _ = parse_freq(frq.read_bytes())
            self.assertEqual(new_pitch, 500)

    def test_unpitched_aliases_match_breath_and_geminate_labels(self):
        for alias in ("息", "br", "breath", "ぶれす", "inhale", "っ", "cl", "っ_alt2", "息_alt3"):
            self.assertTrue(is_unpitched(alias), alias)
        for alias in ("あ", "か", "a", "ka", "あ_alt2"):
            self.assertFalse(is_unpitched(alias), alias)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("あ.wav", "っ.wav", "ぶれす.wav"):
                wavfile.write(root / name, RATE, np.zeros(RATE, dtype=np.int16))
            (root / "oto.ini").write_text(
                "あ.wav=あ,0,10,-500,5,2\nあ.wav=a,0,10,-500,5,2\nっ.wav=っ,0,10,-500,5,2\n"
                "っ.wav=cl,0,10,-500,5,2\nぶれす.wav=ぶれす,0,10,-500,5,2\n", encoding="utf-8")
            self.assertEqual({(root / "あ.wav").resolve()}, pitched_wavs(read_oto(root)))

    @unittest.skipUnless(os.environ.get("KAIDRIX_TEST_WORLDLINE"), "Pinned Worldline engine unspecified")
    def test_native_frequency_and_synthesis_round_trip(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            t = np.arange(RATE * 2) / RATE
            env = np.minimum(np.clip((t - 0.3) * 40, 0, 1), np.clip((1.7 - t) * 20, 0, 1))
            wave = env * sum(np.sin(2 * np.pi * harmonic * 247 * t) / harmonic
                             for harmonic in range(1, 8)) * 0.14
            wav = root / "あ.wav"
            wavfile.write(wav, RATE, np.rint(wave * 32768).astype(np.int16))
            (root / "oto.ini").write_text("あ.wav=あ,285,65,-1300,20,8\n", encoding="utf-8")
            engine = Worldline(Path(os.environ["KAIDRIX_TEST_WORLDLINE"]))
            aliases = read_oto(root)
            result = make_frequency_data(engine, aliases)
            self.assertEqual(result[0]["status"], "validated")
            _, measured, _ = parse_freq(frequency_path(wav).read_bytes())
            self.assertAlmostEqual(measured, 247, delta=3)
            sections = make_tests(root, ["あ"])
            audio, notes = render_section(engine, aliases, sections["coverage"])
            self.assertTrue(np.all(np.isfinite(audio)))
            self.assertGreater(np.max(np.abs(audio)), 0.05)
            self.assertAlmostEqual(notes[0]["pitch_error_cents"], 0, delta=5)
            old = wav.stat()
            old_frq = frequency_path(wav).read_bytes()
            replacement = 0.16 * env * np.sin(2 * np.pi * 234 * t)
            wavfile.write(wav, RATE, np.rint(replacement * 32768).astype(np.int16))
            os.utime(wav, ns=(old.st_atime_ns, old.st_mtime_ns))
            self.assertEqual(wav.stat().st_size, old.st_size)
            with self.assertRaisesRegex(ValueError, "does not match its WAV"):
                verify_frequency_source(old_frq, read_audio(wav))
            make_frequency_data(engine, aliases)
            _, replaced_f0, _ = verify_frequency_source(frequency_path(wav).read_bytes(), read_audio(wav))
            self.assertAlmostEqual(replaced_f0, 234, delta=3)


if __name__ == "__main__":
    unittest.main()
