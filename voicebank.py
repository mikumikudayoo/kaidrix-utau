"""Japanese CV inventory, sample-aware oto timings, and package validation."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata
import wave

FIELD_ORDER = ("offset_ms", "consonant_ms", "cutoff_ms", "preutterance_ms", "overlap_ms")
SOURCES = {
    "OpenUtau installation": "https://github.com/openutau/OpenUtau/wiki/Install",
    "OpenUtau voicebank development": "https://github.com/openutau/OpenUtau/wiki/Voicebank-Development",
    "OpenUtau character.yaml specification": "https://github.com/openutau/OpenUtau/wiki/tech-note-%E2%80%90-character.yaml",
    "Classic oto parser": "https://github.com/openutau/OpenUtau/blob/master/OpenUtau.Core/Classic/VoicebankLoader.cs",
    "Classic timing validator": "https://github.com/openutau/OpenUtau/blob/master/OpenUtau.Core/Classic/VoicebankErrorChecker.cs",
    "OpenUtau transition logic": "https://github.com/openutau/OpenUtau/blob/master/OpenUtau.Core/Ustx/UPhoneme.cs",
    "Default phonemizer": "https://github.com/openutau/OpenUtau/blob/master/OpenUtau.Core/DefaultPhonemizer.cs",
}

# Modern Japanese core kana, including the standard yoon morae.
CORE = dict(zip(
    list("あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん"
         "がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽ"),
    ("a i u e o ka ki ku ke ko sa shi su se so ta chi tsu te to na ni nu ne no ha hi fu he ho "
     "ma mi mu me mo ya yu yo ra ri ru re ro wa wo n "
     "ga gi gu ge go za ji zu ze zo da di du de do ba bi bu be bo pa pi pu pe po").split(),
    strict=True,
))
YOON_BASES = {
    "き": "ky", "ぎ": "gy", "し": "sh", "じ": "j", "ち": "ch", "に": "ny",
    "ひ": "hy", "び": "by", "ぴ": "py", "み": "my", "り": "ry",
}
for base, onset in YOON_BASES.items():
    for suffix, vowel in (("ゃ", "a"), ("ゅ", "u"), ("ょ", "o")):
        CORE[base + suffix] = onset + vowel

# Declared comparison set. Japanese CV reclists differ in their extensions.
EXTENDED = {base + "ぇ": onset + "e" for base, onset in YOON_BASES.items()}
EXTENDED.update({
    "いぇ": "ye", "うぁ": "wha", "うぃ": "wi", "うぇ": "we", "うぉ": "who",
    "くぁ": "kwa", "くぃ": "kwi", "くぇ": "kwe", "くぉ": "kwo",
    "ぐぁ": "gwa", "ぐぃ": "gwi", "ぐぇ": "gwe", "ぐぉ": "gwo",
    "すぃ": "swi", "ずぃ": "zwi",
    "つぁ": "tsa", "つぃ": "tsi", "つぇ": "tse", "つぉ": "tso",
    "てぃ": "thi", "てゅ": "thu", "とぅ": "twu",
    "でぃ": "dhi", "でゅ": "dhu", "どぅ": "dwu",
    "ふぁ": "fa", "ふぃ": "fi", "ふぇ": "fe", "ふぉ": "fo",
    "ふゃ": "fya", "ふゅ": "fyu", "ふょ": "fyo",
    "ゔ": "vu", "ゔぁ": "va", "ゔぃ": "vi", "ゔぇ": "ve", "ゔぉ": "vo",
    "ゔゃ": "vya", "ゔゅ": "vyu", "ゔょ": "vyo",
    "ぢゃ": "dya", "ぢゅ": "dyu", "ぢょ": "dyo", "ぢぇ": "dye",
    "ゐ": "wyi", "ゑ": "wye", "っ": "cl",
})
# Extended syllables use Japanese IME spellings (thi, twu, swi, zwi, thu, dhi,
# dhu, dwu), which are unique. The spellings below name different syllables in
# different conventions: Kunrei and IME read si/zi/ti/tu/di/du as し じ ち つ ぢ
# づ and tyu/dyu as ちゅ ぢゅ, while many romaji UTAU lists read them as すぃ ずぃ
# てぃ とぅ でぃ どぅ てゅ でゅ. A lyric in one convention would silently play
# the other syllable, so the bank never emits them as aliases.
AMBIGUOUS_ROMAJI = frozenset({"si", "zi", "ti", "tu", "di", "du", "tyu", "dyu"})
EXTRA_ROMAJI = {
    "ふ": ("hu",), "じぇ": ("jye", "zye"), "しぇ": ("sye",), "ちぇ": ("tye",),
    "しょ": ("syo",), "しゃ": ("sya",), "しゅ": ("syu",), "じゃ": ("jya", "zya"),
    "じゅ": ("jyu", "zyu"), "じょ": ("jyo", "zyo"), "ちょ": ("tyo",), "ちゃ": ("tya",),
    "うぉ": ("uwo",), "ん": ("n'",), "息": ("br", "breath"),
}
# Near-universal modern standard Japanese pronunciation equivalents.
EQUIVALENT = {"ぢ": "じ", "づ": "ず", "を": "お"}
ROMAJI = CORE | EXTENDED
FROM_ROMAJI = {romaji: kana for kana, romaji in ROMAJI.items()}
FROM_ROMAJI.update({name: kana for kana, names in EXTRA_ROMAJI.items() for name in names})
# A source file named with an ambiguous spelling stays unmapped for review.
for _name in AMBIGUOUS_ROMAJI:
    FROM_ROMAJI.pop(_name, None)

# Onset pad base, pad cap, overlap ratio, vowel head base, vowel head cap.
# Durations are in milliseconds.
TIMING = {
    "vowel": (17, 36, 0.78, 27, 58),
    "plosive": (13, 25, 0.45, 26, 53),
    "fricative": (16, 29, 0.56, 23, 49),
    "affricate": (15, 28, 0.48, 25, 57),
    "nasal": (18, 34, 0.68, 25, 59),
    "approximant": (17, 33, 0.61, 28, 65),
    "extended": (14, 33, 0.53, 26, 60),
    "breath": (12, 21, 0.37, 0, 0),
}


def nfc(value: str) -> str:
    return unicodedata.normalize("NFC", value)


# Spacing voiced and semi-voiced sound marks do not compose under NFC or NFKC.
SPACING_MARKS = str.maketrans({"\u309b": "\u3099", "\u309c": "\u309a"})


def _recognize(raw: str) -> str:
    kana = "".join(chr(ord(ch) - 0x60) if "ァ" <= ch <= "ヶ" else ch for ch in raw)
    return nfc(FROM_ROMAJI.get(kana.casefold(), kana))


def normalize_alias(raw: str) -> str:
    """Normalize a filename label, recognizing supported katakana and romaji.

    NFC handles decomposed kana from macOS and iOS file names. Half-width
    katakana and full-width Latin letters are folded with NFKC only when the
    folded form is a known alias, so other compatibility characters are kept.
    """
    raw = nfc(raw.strip().translate(SPACING_MARKS))
    alias = _recognize(raw)
    if alias in ROMAJI or is_breath(alias):
        return alias
    folded = _recognize(unicodedata.normalize("NFKC", raw))
    return folded if folded in ROMAJI or is_breath(folded) else alias


def is_breath(alias: str) -> bool:
    return bool(re.fullmatch(r"(?:息(?:継ぎ)?|ブレス|ぶれす|br|breath|inhale)[\s_-]*\d*", alias, re.I))


def phoneme_class(alias: str) -> str:
    alias = normalize_alias(alias)
    if is_breath(alias):
        return "breath"
    if alias in {"あ", "い", "う", "え", "お"}:
        return "vowel"
    if not alias:
        return "extended"
    head = alias[0]
    if head in "たてとだでどかきくけこがぎぐげごばびぶべぼぱぴぷぺぽっ":
        return "plosive"
    if head in "ちつぢづじ":
        return "affricate"
    if head in "さしすせそざずぜぞはひふへほゔ":
        return "fricative"
    if head in "なにぬねのまみむめもん":
        return "nasal"
    if head in "やゆよらりるれろわをい" or alias in {"うぁ", "うぃ", "うぇ", "うぉ"}:
        return "approximant"
    return "extended"


@dataclass(frozen=True)
class Oto:
    offset_ms: float
    consonant_ms: float
    cutoff_ms: float
    preutterance_ms: float
    overlap_ms: float

    def values(self) -> tuple[float, ...]:
        return tuple(getattr(self, field) for field in FIELD_ORDER)


def _number(row: dict, field: str, fallback: float) -> float:
    value = row.get(field)
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else fallback


def make_oto(row: dict, duration_s: float | None = None) -> Oto:
    """Calculate timings from measured landmarks on the corresponding WAV."""
    duration = 1000 * (duration_s if duration_s is not None else row["duration_s"])
    if not math.isfinite(duration) or duration <= 1:
        raise ValueError("A recording needs a positive, measurable duration.")
    alias = normalize_alias(row["alias"])
    category = "breath" if row.get("breath") or row.get("is_breath") else phoneme_class(alias)
    pad_base, pad_cap, overlap_ratio, head_base, head_cap = TIMING[category]
    onset = max(0, min(duration - 1, 1000 * _number(row, "consonant_onset_s", 0)))
    end = min(duration, max(onset + 1, 1000 * _number(row, "useful_end_s", duration / 1000)))
    vowel = 1000 * _number(row, "vowel_onset_s", onset / 1000)
    vowel = max(onset, min(vowel, end - 0.5))
    stable_in = 1000 * _number(row, "stable_start_s", vowel / 1000)
    stable_out = 1000 * _number(row, "stable_end_s", end / 1000)
    gesture = vowel - onset
    # For CV, the note starts at the vowel while the sample retains the onset.
    anchor = onset if category == "breath" else vowel
    if category in {"vowel", "breath"} or alias == "ん":
        pad = min(pad_cap, pad_base + 0.08 * max(0, stable_in - anchor))
    else:
        pad = min(pad_cap, pad_base + 0.11 * gesture)
    offset = round(max(0, onset - pad), 3)

    if category == "breath":
        fixed = min(end - 0.2, anchor + min(23, 0.12 * (end - onset)))
    else:
        if any(c in alias for c in "ゃゅょ"):
            head_base += 9
            head_cap += 18
        head = min(head_cap, head_base + 0.13 * gesture + 0.22 * max(0, stable_in - anchor))
        # Protect the vowel head and leave a stable vowel body for stretching.
        tail = max(0.35, min(70, 0.32 * (end - anchor)))
        whole_end = max(anchor + 0.15, end - tail)
        stable_limit = max(anchor + 0.15, stable_out - min(45, tail))
        fixed = min(anchor + head, whole_end, stable_limit)
    preutterance = max(0, anchor - offset)
    overlap = max(0, min(preutterance, overlap_ratio * (onset - offset)))
    # Floor the length so rounding cannot advance the endpoint beyond the WAV.
    length = math.floor((end - offset) * 1000) / 1000
    consonant = min(length - 0.001, round(fixed - offset, 3))
    return Oto(offset, max(0.0, consonant), -length, round(preutterance, 3), round(overlap, 3))


def _safe(value: str, filename: bool = False) -> bool:
    if not value or value.strip() != value or nfc(value) != value:
        return False
    if any(c in value for c in '=,\r\n\x00'):
        return False
    if filename:
        return (
            not any(c in value for c in '/\\:*?"<>|')
            and Path(value).name == value
            and value.endswith(".wav")
        )
    return True


def _priority(row: dict) -> tuple:
    return (
        {"PASS": 0, "RESTORED": 0, "REVIEW": 1}.get(row.get("status"), 1),
        -_number(row, "snr_db", 0),
        -_number(row, "voiced_duration_s", 0),
        row["filename"],
    )


def _inspect_wav(path: Path, check_frames: bool = False) -> dict:
    try:
        with wave.open(str(path), "rb") as wav:
            frames = wav.getnframes()
            if check_frames and len(wav.readframes(frames)) != frames * wav.getnchannels() * wav.getsampwidth():
                raise ValueError(f"{path.name}: PCM data is shorter than the WAV header declares")
            return {
                "duration_ms": 1000 * frames / wav.getframerate(),
                "sample_rate": wav.getframerate(),
                "channels": wav.getnchannels(),
                "bit_depth": 8 * wav.getsampwidth(),
                "encoding": wav.getcomptype(),
            }
    except (OSError, EOFError, wave.Error) as exc:
        raise ValueError(f"{path.name}: unreadable PCM WAV ({exc})") from exc


def validate_voicebank(bank_dir: Path) -> dict:
    """Read the bank back and verify references, unique aliases, and timings."""
    wavs = {
        p.name: _inspect_wav(p, check_frames=True)
        for p in bank_dir.iterdir()
        if p.suffix.lower() == ".wav"
    }
    errors: list[str] = []
    for wav, info in wavs.items():
        if not _safe(wav, filename=True):
            errors.append(f"Unsafe or non-NFC filename {wav!r}")
        if (info["sample_rate"], info["channels"], info["bit_depth"], info["encoding"]) != (44100, 1, 16, "NONE"):
            errors.append(f"{wav}: expected 44.1 kHz mono 16-bit PCM")
    aliases: dict[str, str] = {}
    used: set[str] = set()
    folded: set[str] = set()
    for line_n, line in enumerate((bank_dir / "oto.ini").read_text(encoding="utf-8").splitlines(), 1):
        try:
            file, fields = line.split("=", 1)
            alias, *values = fields.split(",")
            if len(values) != len(FIELD_ORDER) or file not in wavs or not _safe(alias):
                raise ValueError("invalid alias, WAV reference, or field count")
            if alias.casefold() in folded:
                raise ValueError(f"duplicate alias {alias!r}")
            offset, consonant, cutoff, preutterance, overlap = (float(v) for v in values)
            if not all(math.isfinite(f) for f in (offset, consonant, cutoff, preutterance, overlap)):
                raise ValueError("nonfinite timing")
            duration = wavs[file]["duration_ms"]
            right = offset - cutoff if cutoff < 0 else duration - cutoff
            if min(offset, consonant, preutterance) < 0 or right > duration + 0.001:
                raise ValueError("onset timings or right boundary are outside the recording")
            if right <= offset + consonant or right + 0.001 < offset + max(preutterance, overlap):
                raise ValueError("cutoff falls before a timing landmark")
            # OpenUtau accepts signed overlap. This project's positive overlaps
            # remain within the measured attack.
            if overlap > preutterance + 0.001 or preutterance > consonant + 0.001:
                raise ValueError("overlap or preutterance is beyond the generated attack bounds")
            aliases[alias] = file
            folded.add(alias.casefold())
            used.add(file)
        except ValueError as exc:
            errors.append(f"oto.ini line {line_n}: {exc}")
    if set(wavs) - used:
        errors.append("Unreferenced WAVs: " + ", ".join(sorted(set(wavs) - used)))
    if not aliases:
        errors.append("No valid aliases")
    character = (bank_dir / "character.txt").read_text(encoding="utf-8")
    metadata = (bank_dir / "character.yaml").read_text(encoding="utf-8")
    if "name=Kaidrix" not in character.splitlines() or "text_file_encoding: utf-8" not in metadata.splitlines():
        errors.append("Missing Kaidrix character name or Unicode encoding declaration")
    if errors:
        raise ValueError("\n".join(errors))
    return {"aliases": aliases, "wav_count": len(wavs), "oto_count": len(aliases)}


def build_voicebank(bank_dir: Path, rows: list[dict]) -> dict:
    """Build a Classic OpenUtau bank for WAVs already staged in bank_dir."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for source in rows:
        if source.get("status") == "RETAKE" or not source.get("filename"):
            continue
        row = {**source, "alias": normalize_alias(source.get("alias") or Path(source["filename"]).stem)}
        if not _safe(row["filename"], filename=True) or not _safe(row["alias"]):
            raise ValueError(f"Unsafe alias or WAV filename: {row['alias']!r}, {row['filename']!r}")
        groups[row["alias"]].append(row)

    claimed_primary = {a.casefold() for a in groups}
    entries: dict[str, dict] = {}
    conflicts: list[dict] = []
    unmapped: list[str] = []
    folded: set[str] = set()
    for alias, group in sorted(groups.items()):
        canonical = unicodedata.normalize("NFKC", alias).casefold()
        ambiguous = canonical in AMBIGUOUS_ROMAJI
        base_alias = f"review_{canonical}" if ambiguous else alias
        for idx, row in enumerate(sorted(group, key=_priority), 1):
            path = bank_dir / row["filename"]
            primary = base_alias
            occupied = primary.casefold() in folded or (ambiguous and primary in claimed_primary)
            if idx > 1 or occupied:
                i = max(2, idx)
                primary = f"{base_alias}_alt{i}"
                while primary.casefold() in claimed_primary or primary.casefold() in folded:
                    i += 1
                    primary = f"{base_alias}_alt{i}"
                conflicts.append({"requested_alias": alias, "file": row["filename"], "assigned_alias": primary})
            if alias not in ROMAJI and not is_breath(alias):
                unmapped.append(row["filename"])
            kind = "recorded" if primary == alias else "alternate"
            if is_breath(alias):
                kind = "breath"
            if ambiguous:
                kind = "review"
            timing = make_oto(row, _inspect_wav(path)["duration_ms"] / 1000)
            with path.open("rb") as audio_file:
                digest = hashlib.file_digest(audio_file, "sha256").hexdigest()
            entries[primary] = {
                "filename": row["filename"],
                "source_filename": row.get("source_filename", row["filename"]),
                "primary_alias": primary,
                "kind": kind,
                "status": row.get("status"),
                "sha256": digest,
                **asdict(timing),
            }
            folded.add(primary.casefold())

    def add_alias(alias: str, ref: str, kind: str) -> None:
        if alias.casefold() in AMBIGUOUS_ROMAJI:
            return
        if alias.casefold() not in folded and ref in entries:
            entries[alias] = {**entries[ref], "kind": kind}
            folded.add(alias.casefold())
        elif alias in entries and ref in entries and entries[alias]["filename"] != entries[ref]["filename"]:
            conflicts.append({"requested_alias": alias, "file": entries[ref]["filename"], "kept_alias": alias})

    recorded = set(entries)
    for alias, src in EQUIVALENT.items():
        if alias not in entries:
            add_alias(alias, src, "equivalent")
    for kana in sorted(entries):
        if kana in ROMAJI:
            add_alias(ROMAJI[kana], kana, "romaji")
        for alternate in EXTRA_ROMAJI.get(kana, ()):
            add_alias(alternate, kana, "romaji")

    oto_lines = []
    for alias, entry in entries.items():
        timing = ",".join(f"{entry[field]:.3f}" for field in FIELD_ORDER)
        oto_lines.append(f"{entry['filename']}={alias},{timing}\n")
    (bank_dir / "oto.ini").write_text("".join(oto_lines), encoding="utf-8")
    (bank_dir / "character.txt").write_text("name=Kaidrix\nvoice=Kaidrix\n", encoding="utf-8")
    (bank_dir / "character.yaml").write_text(
        "name: Kaidrix\n"
        "voice: Kaidrix\n"
        "singer_type: utau\n"
        "text_file_encoding: utf-8\n"
        "use_filename_as_alias: false\n"
        "default_phonemizer: OpenUtau.Core.DefaultPhonemizer\n",
        encoding="utf-8",
    )
    coverage = {
        "essential_definitions": list(CORE),
        "optional_definitions": list(EXTENDED),
        "essential_recorded": [a for a in CORE if a in recorded],
        "essential_supported": [a for a in CORE if a in entries],
        "missing_essential": [a for a in CORE if a not in entries],
        "optional_recorded": [a for a in EXTENDED if a in recorded],
        "missing_optional": [a for a in EXTENDED if a not in entries],
        "equivalent_aliases": {a: entries[a]["primary_alias"] for a in EQUIVALENT if entries.get(a, {}).get("kind") == "equivalent"},
        "breath": [a for a in groups if is_breath(a)],
        "unmapped_recordings": sorted(set(unmapped)),
        "alias_conflicts": conflicts,
    }
    report = {"aliases": entries, "coverage": coverage, "timing_sources": SOURCES}
    (bank_dir / "alias-map.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_readme(bank_dir, entries, coverage)
    validate_voicebank(bank_dir)
    return report


def _write_readme(bank_dir: Path, entries: dict, coverage: dict) -> None:
    missing_optional = "、".join(coverage["missing_optional"]) or "None"
    missing_core = "、".join(coverage["missing_essential"]) or "None"
    table = "\n".join(
        f"| {alias} | {ROMAJI.get(alias, '—')} | {item['filename']} | {item['kind']} |"
        for alias, item in entries.items()
        if item["kind"] in {"recorded", "equivalent", "breath"}
    )
    (bank_dir / "README.md").write_text(
        "# Kaidrix\n\n"
        "Private Japanese CV voicebank for OpenUtau. Voice and recordings by Kaidrix.\n\n"
        "## Install and sing\n\n"
        "1. In OpenUtau, choose **Tools → Install Singer** and select the voicebank ZIP. "
        "Use UTF-8 if prompted. For manual installation, extract the Kaidrix folder into the OpenUtau Singers folder and refresh the singer list.\n"
        "2. Select **Kaidrix** on a track. Use **Default Phonemizer** with one supported hiragana or romaji alias per note.\n"
        "3. Render with the Classic renderer and a Classic resampler such as OpenUtau's bundled Worldline. "
        "The resampler converts the recording pitch to the note pitch.\n\n"
        "## Supported syllables\n\n"
        f"The bank supports {len(coverage['essential_supported'])} of {len(CORE)} forms in the modern Japanese "
        f"core list and includes {len(coverage['optional_recorded'])} recorded forms from the comparison list of optional extensions.\n\n"
        f"Missing core forms — {missing_core}.\n\n"
        f"Optional forms outside this recording inventory — {missing_optional}.\n\n"
        "| Hiragana or breath label | Main romaji | WAV | Source |\n"
        "| --- | --- | --- | --- |\n"
        f"{table}\n\n"
        "The complete alias inventory and timings are in **alias-map.json**. Romaji aliases follow Japanese IME "
        "spelling: **shi**, **ji**, **chi**, **tsu** for し, じ, ち, つ and **swi**, **zwi**, **thi**, **twu**, **thu**, "
        "**dhi**, **dhu**, **dwu** for すぃ, ずぃ, てぃ, とぅ, てゅ, でぃ, でゅ, どぅ. The spellings **si**, **zi**, **ti**, "
        "**tu**, **di**, **du**, **tyu** and **dyu** mean different syllables in different romanization systems, "
        "so they are not aliases and a note that uses one shows as missing. Use hiragana or an IME spelling instead. "
        "A recording named with an ambiguous spelling is listed in `alias-map.json` under a review alias. "
        "A breath can be entered as 息, **br**, or **breath** when available.\n\n"
        "## Timing\n\n"
        "The UTF-8 oto columns are alias, offset, fixed consonant, cutoff, preutterance, and overlap. "
        "Offset is measured from the WAV start. Fixed consonant, preutterance, and overlap are relative to offset. "
        "The negative cutoff represents the length from offset to the right boundary. "
        "Timing landmarks were estimated automatically. See the companion quality report for entries flagged for review.\n\n"
        + "\n".join(f"- [{label}]({url})" for label, url in SOURCES.items())
        + "\n",
        encoding="utf-8",
    )
