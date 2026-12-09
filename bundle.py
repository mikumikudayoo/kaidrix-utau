"""Bundle verified private artifacts for download without mixing code and audio."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from preservation import checksum


def bundle(output, files):
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        stage = Path(handle.name)
    try:
        with ZipFile(stage, "w", ZIP_DEFLATED, compresslevel=5) as archive:
            for source, name in files:
                archive.write(source, name)
        with ZipFile(stage) as archive:
            invalid = archive.testzip()
            if invalid is not None:
                raise ValueError(f"Archive CRC check failed for {invalid}")
        os.replace(stage, output)
    finally:
        stage.unlink(missing_ok=True)


def export(root):
    os.umask(0o077)
    directory = root / "deliverables"
    tools = Path(__file__).resolve().parent
    sources = [(path, f"kaidrix-tools/{path.name}") for path in sorted(tools.iterdir())
               if path.is_file() and path.suffix in {".py", ".md", ".json", ".txt"}]
    bundle(directory / "kaidrix-tools.zip", sources)

    reports = [(directory / name, name) for name in (
        "quality-report.md", "retakes.md", "sample-analysis.json", "sample-analysis.csv", "alias-map.json",
        "build-summary.json",
    )]
    if (directory / "vowel-screen.json").is_file():
        reports.append((directory / "vowel-screen.json", "vowel-screen.json"))
    if (directory / "tests" / "render-report.json").is_file():
        reports.append((directory / "tests" / "render-report.json", "tests/render-report.json"))
    reports += [(root / "originals-manifest.json", "originals-manifest.json"),
                (directory / "Kaidrix" / "README.md", "Kaidrix/README.md")]
    reports += [(path, path.relative_to(directory).as_posix())
                for path in sorted((directory / "diagnostics").glob("*.png"))]
    bundle(directory / "kaidrix-assessment.zip", reports)

    tests = [(path, path.relative_to(directory / "tests").as_posix())
             for path in sorted((directory / "tests").rglob("*")) if path.is_file()]
    if tests:
        bundle(directory / "kaidrix-synthesis-tests.zip", tests)

    manifest_path = root / "originals-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verified = {}
    for item in manifest["files"]:
        name = item["original"]
        if name not in verified:
            verified[name] = checksum(root / name)
        if verified[name] != item["sha256"]:
            raise ValueError(f"Original SHA-256 mismatch for {item['source_filename']}")
    originals = [(root / name, name) for name in sorted(verified)]
    bundle(directory / "kaidrix-originals.zip", [(manifest_path, manifest_path.name), *originals])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    export(parser.parse_args().root)
