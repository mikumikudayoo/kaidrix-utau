"""Seal and revalidate the installable ZIP after generating frequency data."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from pipeline import package
from preservation import checksum, write_json
from synthesis import frequency_path, parse_freq, pitched_wavs, read_oto


def seal(root):
    os.umask(0o077)
    directory = root / "deliverables"
    bank = directory / "Kaidrix"
    summary_path = directory / "build-summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    frequency_files = set(bank.glob("*.frq"))
    # Use the same rule as synthesis.make_frequency_data: a WAV gets FRQ data
    # unless one of its oto aliases is a breath or the geminate closure.
    expected = {frequency_path(wav) for wav in pitched_wavs(read_oto(bank))}
    if frequency_files and frequency_files != expected:
        missing = sorted(path.name for path in expected - frequency_files)
        extra = sorted(path.name for path in frequency_files - expected)
        raise ValueError(f"Frequency files do not match the voiced WAV inventory. Missing {missing}, unexpected {extra}")
    for frequency_file in frequency_files:
        parse_freq(frequency_file.read_bytes())
    with TemporaryDirectory(dir=directory) as temporary:
        archive = Path(temporary) / "kaidrix-voicebank.zip"
        summary["validation"] = package(bank, archive)
        summary["archive_sha256"] = checksum(archive)
        summary["frequency_files"] = len(frequency_files)
        os.replace(archive, directory / archive.name)
    write_json(summary_path, summary)
    print(f"Verified {summary['validation']['oto_count']} entries, "
          f"{summary['frequency_files']} frequency files, SHA-256 {summary['archive_sha256']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    seal(parser.parse_args().root)
