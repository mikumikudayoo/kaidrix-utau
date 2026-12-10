"""Local acquisition inventory, append-only originals, and NFC working copies."""

from collections import defaultdict
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
import unicodedata
import warnings

import numpy as np

from scipy.io import wavfile


def checksum(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def write_json(path, payload):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
        temporary = Path(out.name)
        json.dump(payload, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")
    os.replace(temporary, path)


class RecordingInputError(ValueError):
    """A recording whose bytes cannot serve as a WAV input."""


def read_pcm(path):
    """Reject damaged data while accepting benign non-audio chunks."""
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=r"Reached EOF prematurely.*", category=wavfile.WavFileWarning)
            rate, pcm = wavfile.read(path)
    except (EOFError, ValueError, wavfile.WavFileWarning) as error:
        raise RecordingInputError(str(error)) from error
    except UnboundLocalError as error:
        # SciPy can reach its return statement without PCM for a RIFF
        # container that declares a format chunk but has no data chunk.
        raise RecordingInputError("WAV has no readable PCM data chunk") from error
    if not len(pcm):
        raise RecordingInputError("Empty recording")
    if rate <= 0 or len(pcm) / rate <= 0.001:
        raise RecordingInputError("Recording is too short to generate a valid oto entry")
    if pcm.dtype.kind == "f" and not np.all(np.isfinite(pcm)):
        raise RecordingInputError("Non-finite sample data")
    return rate, pcm


def pcm_checksum(path):
    rate, pcm = read_pcm(path)
    digest = sha256(f"{rate}|{pcm.shape}|{pcm.dtype.str}|".encode())
    digest.update(pcm.tobytes())
    return digest.hexdigest()


def persist(source, dest, digest, readonly=True):
    if dest.exists():
        if checksum(dest) != digest:
            raise ValueError(f"Existing copy failed verification: {dest}")
        if readonly and os.name == "nt":
            dest.chmod(0o400)
        return
    with NamedTemporaryFile(dir=dest.parent, delete=False) as temporary:
        staging = Path(temporary.name)
        with source.open("rb") as handle:
            shutil.copyfileobj(handle, temporary)
    try:
        if checksum(staging) != digest:
            raise ValueError(f"Source changed while being copied: {source.name}")
        if readonly and os.name != "nt":
            staging.chmod(0o400)
        try:
            if os.name == "nt":
                # Windows rename is exclusive and removes the staging name.
                # A read-only hard link could prevent staging cleanup.
                staging.rename(dest)
            else:
                os.link(staging, dest)
        except FileExistsError:
            if checksum(dest) != digest:
                raise
    finally:
        staging.unlink(missing_ok=True)
    if readonly and os.name == "nt":
        dest.chmod(0o400)


def inventory(source, metadata=None):
    if metadata:
        rows = json.loads(metadata.read_text(encoding="utf-8"))
        for row in rows:
            file_id = row["id"]
            if not file_id or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for char in file_id):
                raise ValueError("Invalid Drive ID in inventory")
            yield row["title"], source / f"{file_id}.wav", file_id, row.get("size")
    else:
        for path in sorted(source.iterdir()):
            if path.is_file() and path.suffix.lower() == ".wav":
                yield path.name, path, None, None


def preserve(source, root, metadata=None):
    originals = root / "originals"
    working = root / "working"
    for folder in (originals, working):
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    items = []
    names = defaultdict(list)
    groups = defaultdict(list)
    failures = []
    for title, path, file_id, size in inventory(source, metadata):
        if (
            Path(title).name != title or Path(title).suffix.lower() != ".wav"
            or any(char in title for char in "\\/=,\r\n\0")
        ):
            failures.append({"source_filename": title, "reason": "Unsupported WAV filename"})
            continue
        if not path.is_file() or (size is not None and path.stat().st_size != int(size)):
            failures.append({"source_filename": title, "reason": "Missing download or byte count differs from Drive"})
            continue
        normalized = unicodedata.normalize("NFC", Path(title).stem) + ".wav"
        digest = checksum(path)
        archive = originals / (digest + ".wav")
        persist(path, archive, digest)
        item = {
            "source_filename": title,
            "normalized_filename": normalized,
            "source_id": file_id,
            "sha256": digest,
            "bytes": path.stat().st_size,
            "original": archive.relative_to(root).as_posix(),
        }
        try:
            item["pcm_sha256"] = pcm_checksum(archive)
            groups[item["pcm_sha256"]].append(title)
        except RecordingInputError as error:
            item["pcm_sha256"] = None
            item["input_error"] = str(error)
        names[normalized.casefold()].append(item)
        items.append(item)

    collisions = {}
    for group in names.values():
        if len(group) > 1:
            collisions[group[0]["normalized_filename"]] = [item["source_filename"] for item in group]
        for item in group:
            normalized = item["normalized_filename"]
            version = working / item["sha256"]
            version.mkdir(mode=0o700, exist_ok=True)
            path = version / normalized
            persist(root / item["original"], path, item["sha256"], readonly=False)
            item["working"] = path.relative_to(root).as_posix()
            item["normalization_collision"] = len(group) > 1
            item["duplicate_pcm"] = len(groups[item["pcm_sha256"]]) > 1

    manifest = {
        "files": items,
        "normalization_collisions": collisions,
        "duplicate_pcm_groups": [value for value in groups.values() if len(value) > 1],
        "failures": failures,
    }
    write_json(root / "originals-manifest.json", manifest)
    return manifest
