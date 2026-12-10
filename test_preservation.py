import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import unicodedata

import numpy as np
from scipy.io import wavfile

from preservation import checksum, preserve


class PreservationTests(unittest.TestCase):
    def test_replacement_keeps_historical_original(self):
        with TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / "source"
            source.mkdir()
            sample = source / "あ.wav"
            wavfile.write(sample, 44100, np.arange(600, dtype=np.int16))
            root = base / "private"
            first = preserve(source, root)["files"][0]
            before = sample.stat()
            wavfile.write(sample, 44100, -np.arange(600, dtype=np.int16))
            os.utime(sample, ns=(before.st_atime_ns, before.st_mtime_ns))
            self.assertEqual(sample.stat().st_size, before.st_size)
            self.assertEqual(sample.stat().st_mtime_ns, before.st_mtime_ns)
            second = preserve(source, root)["files"][0]
            self.assertNotEqual(first["sha256"], second["sha256"])
            original = root / first["original"]
            self.assertEqual(checksum(original), first["sha256"])
            self.assertEqual(original.stat().st_mode & 0o222, 0)
            self.assertEqual(checksum(root / second["working"]), second["sha256"])

    def test_nfc_collision_and_duplicate_pcm(self):
        with TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / "source"
            source.mkdir()
            names = ["が.wav", unicodedata.normalize("NFD", "が.wav"), "か.wav"]
            for name in names:
                wavfile.write(source / name, 44100, np.arange(600, dtype=np.int16))
            if len(list(source.iterdir())) != 3:
                self.skipTest("Filesystem merges canonical Unicode spellings")
            root = base / "private"
            result = preserve(source, root)
            self.assertEqual(set(result["normalization_collisions"]["が.wav"]), set(names[:2]))
            self.assertEqual(set(result["duplicate_pcm_groups"][0]), set(names))
            for row in result["files"]:
                self.assertEqual(checksum(root / row["working"]), row["sha256"])
