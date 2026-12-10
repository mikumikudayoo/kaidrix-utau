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
- For plosives, affricates and fricatives, `_voice_bar_release` can move the vowel landmark to the end of a voice bar. It looks for at least 40 ms more than 7 dB below the vowel, followed by a level within 4 dB of the vowel for approximately 30 ms. The calculation uses the configured analysis hop. The 40 ms minimum leaves ordinary 20–30 ms vowel attacks alone.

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
- Measure the power from 20 Hz to the cutoff relative to the voice band during the measured stable vowel. Use the smaller of 120 Hz and half the lowest reliable F0 measured in that interval.
- Act only when that F0 is at least 200 Hz, the stable vowel lasts at least 0.14 s, and the relative level is at least −6 dB.
- Crossfade a 4th-order zero-phase Butterworth high-pass within the stable vowel. Keep it only if the power in the voice band (0.8 × F0 to 8 kHz) changes by at most 0.05 dB. Compute power ratios using 10 log₁₀.
- The high-pass leaves the consonant, vowel attack and later tail dry. Breath samples are always dry. The action, cutoff and voice-band change are reported per sample.

**Validation:** `SubfundamentalRumbleTests` in `test_restoration.py` and the rumble rows of the fixture matrix. Strong rumble under a 250 Hz voice fell by about 31 dB within the stable vowel with a voice-band change below 0.001 dB. Weak rumble and rumble under a 150 Hz voice are left alone. The regression also checks a 110 Hz prevoice and a 150 Hz tail around a higher-pitched stable vowel.

## USTX notes need pitch and vibrato

OpenUtau dereferences `note.pitch` and `note.vibrato` while validating a loaded project. A USTX note without them fails to load with a `NullReferenceException`. `synthesis.write_ustx` writes both blocks with flat pitch points, `snap_first: false`, and zero vibrato. This also keeps adjacent notes of different pitches flat after project validation.

## Private per-recording overrides

`pipeline.py --overrides <file>` reads corrections that must not live in the repository. See the README for the format. Each entry:

- is pinned to the source SHA-256;
- states reason, evidence and confidence.

Each entry also records `previous`, the automatic values it replaced, and `needs_human_review`, which stays `true` until someone has listened. The build keeps the automatic measurement next to each override, notes when that measurement has moved away from `previous` (the analysis may have caught up, so the override may be unnecessary), and reports stale entries and entries still awaiting review. Overrides survive incremental rebuilds because they are part of the cache key. Use overrides for problems that are specific to one recording, such as handling noise before an onset. Fix anything that recurs across recordings in the analysis code instead.

## Romanization

Kunrei and IME romaji read `si zi ti tu tyu di du dyu` as し じ ち つ ちゅ ぢ づ ぢゅ. Many romaji UTAU lists read them as すぃ ずぃ てぃ とぅ てゅ でぃ どぅ でゅ. A bank that picks one reading plays the wrong syllable, without warning, for lyrics written in the other convention.

The bank:

- uses IME spellings, which are unique: `swi zwi thi twu thu dhi dhu dwu`;
- leaves the ambiguous spellings out, so OpenUtau reports them as missing. Literal source filenames using those spellings receive `review_*` aliases and remain unmapped pending human review;
- keeps hiragana for every recorded syllable.

## Installing: archive name encoding

Choose **UTF-8** as the archive filename encoding when installing this ZIP. `seal.py` writes fixed timestamps and uses the same UTF-8 flag behavior as the earlier packager. The installer behavior differs by version:

- OpenUtau 0.1.539 with SharpCompress 0.36.0 reads flag bit 11 before applying the filename encoding selected in the dialog.
- OpenUtau 0.1.576 with SharpCompress 0.48.1 honors the dialog's forced filename encoding first. Selecting Shift_JIS can garble UTF-8 entry names even when both ZIP headers set bit 11. Selecting UTF-8 preserves the WAV paths. Missing WAVs can also produce `Invalid oto format` in the singer checker.

The bank keeps its Japanese sample filenames. Extraction with a ZIP tool that honors UTF-8 flags is also supported. A missing-path error alone cannot establish which encoding was selected for an earlier installation.

## OpenUtau render cache

OpenUtau names each cached resampler output by the singer, the WAV path and the note parameters, not by the WAV's content. Replacing WAVs inside an existing singer folder therefore keeps playing audio rendered from the old files until **Tools → Clear Cache** is run. Installing a revision under a new folder name also avoids it, and keeps the old bank available for comparison.

## Synthetic fixture matrix

`fixture_matrix.py` generates onset fixtures with known landmarks for gradual vowel attacks, short and long voiced fricatives, voiced and voiceless affricates, stops with weak aspiration, long-VOT stops, prevoiced stops, nasals, /w/ and /j/ glides and palatalized stops, each at 150, 250 and 400 Hz, plus sub-F0 rumble fixtures. `evaluate --code DIR` runs any checkout's analysis on the same files, so two versions can be compared on identical audio. `test_fixture_matrix.py` requires every onset fixture to land the oto beat within 30 ms of the true vowel onset.

Results of `compare` between the merged main branch before this change and this branch:

| fixture | main: vowel after beat (ms) | this branch (ms) |
|---|---|---|
| long voiced fricative (150 ms), F0 150 / 250 / 400 | +145 / +155 / +155 | −5 / −5 / −5 |
| every other onset fixture, every F0 (33 cases) | −5 | −5 |
| rumble at the voice-band level, 250 Hz voice | not filtered | −31 dB rumble over the stable vowel, voice band unchanged |
| weaker rumble, or a 150 Hz voice | not filtered | not filtered |

The fixtures are simple source-filter models. They check landmark logic and filter guards, not how a particular voice sounds.

## Headless rendering

`synthesis.fit_preutterance` reproduces OpenUtau's preutterance fit. A/B renders therefore place notes the way the desktop app does. The desktop mixer, envelopes and editor pitch curves are still not reproduced, so listen in OpenUtau before accepting a timing change.

`tools/openutau-harness` goes further: a small .NET console program built against OpenUtau.Core and its built-in plugins at a pinned tag. It loads singers and USTX projects the way the app does, runs the real phonemizer, Classic renderer, Worldline resampler and wavtool, writes the mixdown, and prints where OpenUtau placed every phoneme (fitted preutterance and overlap). It can also run the app's own voicebank installer on a ZIP with a chosen archive encoding, and its singer checker. It does not draw the editor or play audio, so it confirms placement and loading, not how the result sounds.
