# CV oto refinement: voiced consonants, private overrides, romaji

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

## Private per-recording overrides

`pipeline.py --overrides <file>` reads corrections that must not live in the repository. See the README for the format. Each entry:

- is pinned to the source SHA-256;
- states reason, evidence and confidence.

The build keeps the automatic measurement next to each override and reports stale entries. Use overrides for problems that are specific to one recording, such as handling noise before an onset. Fix anything that recurs across recordings in the analysis code instead.

## Romanization

Kunrei and IME romaji read `si zi ti tu tyu di du dyu` as し じ ち つ ちゅ ぢ づ ぢゅ. Many romaji UTAU lists read them as すぃ ずぃ てぃ とぅ てゅ でぃ どぅ でゅ. A bank that picks one reading plays the wrong syllable, without warning, for lyrics written in the other convention.

The bank:

- uses IME spellings, which are unique: `swi zwi thi twu thu dhi dhu dwu`;
- leaves the ambiguous spellings out, so OpenUtau reports them as missing;
- keeps hiragana for every recorded syllable.

## Headless rendering

`synthesis.fit_preutterance` reproduces OpenUtau's preutterance fit. A/B renders therefore place notes the way the desktop app does. The desktop mixer, envelopes and editor pitch curves are still not reproduced, so listen in OpenUtau before accepting a timing change.
