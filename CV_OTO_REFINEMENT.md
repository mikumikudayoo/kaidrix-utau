# CV oto refinement: voiced consonants, rumble, private overrides, romaji, installation

This note describes general changes. Recording-specific findings stay in private reports.

## Voiced consonants and the vowel landmark

Classic OpenUtau rendering puts `offset + preutterance` on the note start, so the vowel landmark decides where the vowel lands.

**Defect:**
- Voiced /z/ and /dz/ and prevoiced /g d b/ carry a voice bar: periodic energy 8–20 dB below the vowel, lasting 80–170 ms.
- The pitch tracker marks the bar as voiced, so voicing onset is not the vowel onset.
- The analysis corrected this with a midband (650–3500 Hz) search limited to 0.17 s past voicing onset. A /z/ of 150–170 ms, plus the three-frame plateau check, runs past that window. The vowel landmark then fell on the consonant: preutterance near 16 ms, and the fixed region and stretch region starting inside the /z/.
- For back vowels the midband test cannot separate bar from vowel at all.

**Effect in OpenUtau 0.1.539:**
- The Worldline time map plays the fixed region at consonant velocity, then stretches everything after it uniformly (never faster than 1×).
- With the vowel landmark on the consonant, a short note plays mostly /z/: the vowel arrives 150+ ms after the note start.
- With the landmark on the vowel, `UPhoneme.ValidateOverlap` shortens the consonant from its front when the previous note is short: preutterance minus overlap at most half the previous note, preutterance at most 90% of it, and at most the rest before the note. The vowel stays on the beat.

**Fix (`audio_analysis.py`):**
- The voiced-consonant search lasts 0.30 s.
- For plosives and affricates, `_voice_bar_release` moves the vowel landmark to the end of a voice bar: at least 40 ms below the vowel level by more than 7 dB, ending when the level is within 4 dB of the vowel for three frames. The 40 ms minimum leaves ordinary 20–30 ms vowel attacks alone.

**Validation:**
- Synthetic tests in `test_voice_bar.py`. The /z/ fixture reproduces the old 165 ms error and fails on the previous code.
- A level-contour test for prevoiced back vowels.
- A check that plain vowel attacks and short bars do not move.
- On a real 141-recording corpus the change moved 10 landmarks. Each was checked against burst and F1-band contours.
- `fixture_matrix.py` (below) compares versions on identical synthetic input.

**Trade-off:** with the vowel on the beat, the whole consonant plays before the note, taken from the end of the previous note. A recorded /z/ or prevoiced /g/ of 150–250 ms shortens a 500 ms previous vowel by about 150–200 ms in OpenUtau 0.1.539. On short previous notes, OpenUtau's overlap rules shorten the consonant from its front instead. If that is too much, an oto author can move `offset` later to trim the start of the consonant (the voice bar or early frication) without moving the vowel. That decision needs listening; the pipeline keeps the full recorded consonant.

## Sub-fundamental rumble

**Defect:** some takes carry low-frequency noise (handling, desk, breath on the microphone) below the voice's fundamental, at about the same level as the voice band. The recording itself sounds close to normal, but Worldline's analysis treats the rumble as part of the voice. The resynthesized vowel then comes out aperiodic: in a real corpus, sustained renders of the affected takes measured a harmonics-to-noise ratio near 0 dB, against about 20–30 dB for clean takes. High-passing the rendered output does not repair it; the source has to be clean before resynthesis.

**Fix (`restoration.py`, `_subfundamental_highpass`):**
- Measure, over the stable vowel, the level from 20 Hz to the cutoff relative to the level above it. The cutoff is 120 Hz or half the median F0, whichever is lower.
- Act only when the voice F0 is at least 200 Hz (so the cutoff stays well below the first harmonic), the stable vowel lasts at least 0.14 s, and the relative level is above −12 dB.
- Apply a 4th-order zero-phase Butterworth high-pass, and keep it only if the voice band (0.8 × F0 to 8 kHz) changes by at most 0.1 dB.
- Breath samples are never filtered. The action, cutoff and voice-band change are reported per sample.

**Validation:** `SubfundamentalRumbleTests` in `test_restoration.py` and the rumble rows of the fixture matrix: strong rumble under a 250 Hz voice is reduced by about 30 dB with no measurable voice-band change; weak rumble, and any rumble under a 150 Hz voice, are left alone.

## USTX notes need pitch and vibrato

OpenUtau 0.1.539 dereferences `note.pitch` and `note.vibrato` while validating a loaded project. A USTX note without them fails to load with a NullReferenceException. `synthesis.write_ustx` now writes both, with a 10 ms snap at the note start and vibrato length 0, so test projects add no portamento or vibrato of their own.

## Private per-recording overrides

`pipeline.py --overrides <file>` reads corrections that must not live in the repository. See the README for the format. Each entry:

- is pinned to the source SHA-256;
- states reason, evidence and confidence.

Each entry also records `previous`, the automatic values it replaced, and `needs_human_review`, which stays `true` until someone has listened. The build keeps the automatic measurement next to each override, notes when that measurement has moved away from `previous` (the analysis may have caught up, so the override may be unnecessary), and reports stale entries and entries still awaiting review. Overrides survive incremental rebuilds because they are part of the cache key. Use overrides for problems that are specific to one recording, such as handling noise before an onset. Fix anything that recurs across recordings in the analysis code instead.

## Romanization

Kunrei and IME romaji read `si zi ti tu tyu di du dyu` as し じ ち つ ちゅ ぢ づ ぢゅ. Many romaji UTAU lists read them as すぃ ずぃ てぃ とぅ てゅ でぃ どぅ でゅ. A bank that picks one reading plays the wrong syllable, without warning, for lyrics written in the other convention.

The bank:

- uses IME spellings, which are unique: `swi zwi thi twu thu dhi dhu dwu`;
- leaves the ambiguous spellings out, so OpenUtau reports them as missing;
- keeps hiragana for every recorded syllable.

## Installing: archive name encoding

OpenUtau 0.1.539 installs a ZIP with SharpCompress and forces the encoding chosen in its install dialog (Shift_JIS by default) for entry names, except where an entry sets ZIP flag bit 11, which marks its name as UTF-8. Consequences:

- A ZIP whose Japanese names are stored as UTF-8 **without** bit 11 installs with garbled names: most entries lose their `.wav` extension, every oto line reports a missing sound file, and the voicebank checker reports invalid oto entries. Choosing UTF-8 as the archive encoding in the dialog, or extracting with a tool told to use UTF-8, installs it correctly.
- A ZIP with bit 11 set installs correctly at the default setting. `seal.py` writes UTF-8-flagged entries with fixed timestamps.

ASCII-only file names (for example romaji `.wav` names, with hiragana kept as oto aliases) avoid the issue entirely. The cost: the folder no longer matches the recording script by eye, every rename has to be carried through oto.ini, manifests and overrides, and romaji names reintroduce the spelling ambiguity described above. With UTF-8 flags set, Japanese names install correctly with OpenUtau, Info-ZIP `unzip`, libarchive (`bsdtar` in a UTF-8 locale), 7-Zip and Python's `zipfile`, so the bank keeps them.

## OpenUtau render cache

OpenUtau names each cached resampler output by the singer, the WAV path and the note parameters, not by the WAV's content. Replacing WAVs inside an existing singer folder therefore keeps playing audio rendered from the old files until **Tools → Clear Cache** is run. Installing a revision under a new folder name also avoids it, and keeps the old bank available for comparison.

## Synthetic fixture matrix

`fixture_matrix.py` generates onset fixtures with known landmarks for gradual vowel attacks, short and long voiced fricatives, voiced and voiceless affricates, stops with weak aspiration, long-VOT stops, prevoiced stops, nasals, /w/ and /j/ glides and palatalized stops, each at 150, 250 and 400 Hz, plus sub-F0 rumble fixtures. `evaluate --code DIR` runs any checkout's analysis on the same files, so two versions can be compared on identical audio. `test_fixture_matrix.py` requires every onset fixture to land the oto beat within 30 ms of the true vowel onset.

Results of `compare` between the merged main branch before this change and this branch:

| fixture | main: vowel after beat (ms) | this branch (ms) |
|---|---|---|
| long voiced fricative (150 ms), F0 150 / 250 / 400 | +145 / +155 / +155 | −5 / −5 / −5 |
| every other onset fixture, every F0 (33 cases) | −5 | −5 |
| rumble at the voice-band level, 250 Hz voice | not filtered | −31 dB rumble, voice band unchanged |
| weaker rumble, or a 150 Hz voice | not filtered | not filtered |

The fixtures are simple source-filter models. They check landmark logic and filter guards, not how a particular voice sounds.

## Headless rendering

`synthesis.fit_preutterance` reproduces OpenUtau's preutterance fit. A/B renders therefore place notes the way the desktop app does. The desktop mixer, envelopes and editor pitch curves are still not reproduced, so listen in OpenUtau before accepting a timing change.

`tools/openutau-harness` goes further: a small .NET console program built against OpenUtau.Core and its built-in plugins at a pinned tag. It loads singers and USTX projects the way the app does, runs the real phonemizer, Classic renderer, Worldline resampler and wavtool, writes the mixdown, and prints where OpenUtau placed every phoneme (fitted preutterance and overlap). It can also run the app's own voicebank installer on a ZIP with a chosen archive encoding, and its singer checker. It does not draw the editor or play audio, so it confirms placement and loading, not how the result sounds.
