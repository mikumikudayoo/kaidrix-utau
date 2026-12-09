# Independent audit of the Kaidrix CV pipeline

Scope: commit `55e03df`, every module, test and document in the repository. All measurements below come from synthetic fixtures (`synthetic_voice.py` and the scenario scripts described in the method). I did not access the private recordings, did not render the real bank, and did not run listening tests. Everything here was produced by code and was not heard by a person.

## Method

- Baseline before any change: `python -m unittest discover` gave 19 tests, 18 passed and 1 skipped (the native Worldline test). With the pinned `libworldline.so` (SHA-256 `33a41231…c490`, matching `ENGINE_SHA256`), all 3 synthesis tests passed.
- OpenUtau compatibility was checked against the source at tag `build/0.1.539`: `Core/Render/Worldline.cs`, `cpp/worldline/worldline.h`, `cpp/worldline/worldline.cpp`, `cpp/worldline/classic/frq.cpp`, `cpp/worldline/classic/resampler.cpp`, `Core/Classic/VoicebankLoader.cs`, `VoicebankErrorChecker.cs`, `VoicebankConfig.cs`, `ClassicSinger.cs`, `DefaultPhonemizer.cs`, `WorldlineResampler.cs` and `Ustx/USinger.cs`.
- A 25-case scenario suite ran analysis, restoration and classification on synthetic takes covering clean vowels at B3, C4 and A3, fan noise, long fades with pitch sag, drift, vibrato, chirps, taps, DC offset, `っ`, fricative, plosive, nasal, quiet, silent, breath, rub and clipping. I ran it against the original code and the changed code.
- False-positive sweeps: 60 seeded clean vowels (200 to 300 Hz, four vowels, vibrato up to 40 cents, end sag up to 150 cents, shimmer, fan noise), 30 drifting or sliding vowels, and 40 more takes with drift up to 300 cents for the chirp novelty margin.
- A VOT sweep crossed three stops, VOT from 20 to 100 ms, and aspiration from −20 to −60 dB relative to the vowel: 60 takes.
- A restoration timbre check compared harmonic levels in the restored, noisy and clean vowels across four fan-noise levels.
- End to end: 22 synthetic takes went through `pipeline.py`, `synthesis.py --worldline --frequency-data` with A/B, `seal.py` and `reports.py`, run with the old and the new code.

## Confirmed defects and fixes

| # | Severity | Defect | Evidence | Fix |
|---|---|---|---|---|
| 1 | High | `seal.py` expected an FRQ file for every WAV except `息.wav`, while `synthesis.make_frequency_data` skips `っ`, `br` and `breath`. Any bank containing `っ.wav`, or a breath stored under another name, could not be sealed. | The original `seal.py` raised `Frequency files do not match the voiced WAV inventory` on the synthetic bank containing `っ.wav`. | Both now use one predicate, `synthesis.is_unpitched` / `pitched_wavs`, built from oto aliases and `voicebank.is_breath`. The error lists missing and unexpected files. |
| 2 | High | One take that fails analysis stopped the whole build, even though `classify` already had an `analysis_error` path. A header-only WAV decodes in `preserve` and then raises in `analyze`. | The integration test with an empty `え.wav` failed the build before the change. | `process` records `analysis_error`, marks the take REVIEW with the cause, leaves it out of the bank and plots, and caches nothing, so the next build retries it. Override errors still stop the build (`ConfigurationError`). |
| 3 | High (false negative) | A click or a chirp over the held vowel was never reported. Every chirp rule required unvoiced frames, and the 24 ms crest and envelope rules dilute a 1.5 ms click on a loud vowel: the measured crest was 11.4 dB against a 12 dB threshold, and the envelope excess was 6 dB against 9 dB. | Scenario suite: "tap mid vowel", "bird chirp mid vowel" and "fast bird chirps mid vowel" were PASS or RESTORED. | Two new detectors over the sustained region only (`_sustained_mask`): `possible_click` (4 ms high-band level more than 12 dB over a 150 ms median) and an in-vowel `possible_chirp` (a novel narrowband peak against the vowel's own median spectrum, excluding moderate peaks on the frame's harmonics). Both count as "inside useful audio", so the take becomes REVIEW. |
| 4 | Medium (false positive) | A geminate `っ` take, which is mostly silence, became RETAKE through the "no voiced vowel, peak ≤ −48 dBFS" rule. | Scenario "geminate silence" gave RETAKE, and the synthetic bank build dropped `っ`. | Breath and geminate families skip the F0 rule. A `っ` with no detectable event is REVIEW. |
| 5 | Medium (false positive) | `dc_offset` forced REVIEW even after restoration removed the offset from the bank copy. | Scenario "dc offset 0.004": actions included `DC offset removal`, and the status was still REVIEW. | `classify` ignores `dc_offset` when `restoration_dc_removed` is non-zero. Without a usable noise profile the offset is not removed and REVIEW stays. |
| 6 | Medium | Weakly aspirated stops with a quiet closure-to-voicing gap of 80 ms or more had the burst classified as a handling tap. The onset was placed after the burst, so the oto would skip the /k/, /t/ or /p/, and the take was still PASS. | VOT sweep: 6 of 60 lost the burst, all at VOT ≥ 80 ms with aspiration at −60 dB. | Classification-only fix, with no timing change: a tap ending within 120 ms before a stop or affricate onset adds the reason "Transient just before the onset may be the consonant burst". The sweep result was 6 of 6 lost bursts flagged and 0 of 54 kept bursts newly reviewed. |
| 7 | Medium | Stationary noise reduction lowered harmonics adjacent to noise bins, because the gain mask is smoothed across frequency. | At 21 dB fan SNR, the fundamental was 0.66 dB below clean after restoration (0.15 dB before), and a weak harmonic was 1.13 dB below (0.21 dB before). | A 3-bin maximum of the gain keeps resolved harmonic peaks at their own gain. Worst deviations fell to 0.44 dB and 0.84 dB. The noise-error improvement (2 to 3 dB toward the clean vowel) changed by 0.1 to 0.4 dB in most cases and by 1.0 dB at most. |
| 8 | Medium | The installable ZIP stored filesystem mtimes, so two builds of identical input had different `archive_sha256`. | Two integration builds produced byte-identical bank files and different archive hashes. | `package` writes entries with a fixed timestamp and mode. The integration test now asserts that both builds give the same archive SHA-256. |
| 9 | Low | A corrupt or mismatched cache entry raised and stopped the build, although the cache is derived data. | Code inspection. The integration test truncates a cached WAV and tears a cached JSON file. | `_load_cache` treats an unreadable or inconsistent entry as a miss and recomputes it. |
| 10 | Low | `normalize_alias` used NFC only, so half-width katakana (`ｶﾞ`), full-width romaji (`ＫＡ`) and spacing dakuten (`か゛`) were reported as unmapped. | Direct calls returned the input unchanged. | Spacing marks are mapped to combining marks before NFC. NFKC folding is used only when it produces a known alias, so other labels keep their recorded spelling. Filenames stay NFC. |
| 11 | Low | `reports.py` raised `StopIteration` without an `あ` row, `KeyError` on rows lacking `actions` or `breath`, and stated that all files were measured even when analysis failed. | Code inspection, then the integration test with a failed take. | These fields are now optional, the あ sentence is conditional, and the report counts failed analyses. |

## Results after the changes

- Tests: 38 in total (19 original and 19 new). Without the native library 37 pass and 1 skips. With the pinned library all 38 pass.
- Scenario suite: 20 of 25 matched expectations with the original code, and 25 of 25 with the new code. The five changes are defects 3 (three cases), 4 and 5.
- False positives of the new detectors: 0 of 60 clean takes, 0 of 30 drifting takes, and 0 in the 10-seed property test. The largest click excess in a clean sustained vowel was 4.8 dB (threshold 12). The largest chirp novelty in clean, vibrato or drifting takes was 10.9 dB (threshold 12; harmonic exclusion applies below 24).
- Invariance: gains of ×0.25 and ×4 moved no landmark and changed no F0. A 0.3 s lead-in shifted every landmark by exactly 0.3 s. Repeated analysis was identical.
- `make_oto` property check: 200,000 random rows during the audit and 3,000 in the test suite. No case broke OpenUtau's `VoicebankErrorChecker` bounds or the project's stricter attack bounds.
- Regression on the 22-take synthetic bank: every oto line was identical to the original code's output. The only difference is the added `っ` entry, now REVIEW instead of excluded RETAKE. Landmarks, F0 and SNR were unchanged for every take.
- Headless native render of the synthetic bank (pinned Worldline, synthetic voices only) produced 47 aliases, 20 FRQ files within 0.4 cents of the analysis F0, no silent coverage notes and no pitch outliers over 50 cents. Seal passed. This shows the code path works. It says nothing about how the real voice sounds.

## Compatibility findings

- The `SynthRequest` field order and types match `Worldline.cs`. `Resample` and `F0` allocate with `new[]` in `worldline.cpp`, so the harness's `operator delete[]` is the matching release. OpenUtau itself frees `Resample` output with `Marshal.FreeCoTaskMem` and never frees `F0` output. Those are upstream issues and do not affect this harness.
- OpenUtau passes the sample as `double[]` from `ToMono(1, 0)`, which takes the first channel. The harness matches this.
- The FRQ layout (`FREQ0003`, int32 hop, float64 average, 16 bytes of padding, int32 count, then float64 pairs) and the `<stem>_wav.frq` name match `frq.cpp` and `resampler.cpp`.
- The oto parser splits on `=` and `,` and falls back to the WAV name when the alias is empty. `_safe` already rejects `=`, `,` and line breaks. The validator's bounds are a superset of `VoicebankErrorChecker`'s.
- `character.yaml` keys go through YamlDotNet's underscored naming convention. `singer_type: utau` maps to Classic, `text_file_encoding` selects UTF-8 (the default is Shift_JIS), and `default_phonemizer: OpenUtau.Core.DefaultPhonemizer` names the existing class. The DefaultPhonemizer does an exact-match lookup when no subbanks are defined, so every lyric must equal an alias exactly. The romaji aliases cover that.
- The OpenUtau error checker treats a sample rate other than 44.1 kHz as an error and stereo as information only. The pipeline converts both.

## Remaining limitations and uncertainties

- All thresholds, including the new ones, were tuned and checked on synthetic audio. Real phone recordings with creak, breathy onsets or room reflections may behave differently. Run the build on the private recordings and check the new `possible_click` and `possible_chirp` findings against the plots before trusting them.
- The click detector covers only the sustained vowel. It does not cover the consonant, the transition, or the release and fade, where creaky voice could otherwise trigger it.
- A steady, moderate whistle within about 62 Hz of a vowel harmonic is not reported. A slow 3.5 kHz whistle was detected only because its novelty exceeded 24 dB.
- In the synthetic fan case, noise reduction still lowers the fundamental by up to 0.44 dB. The guardrails measure total vowel RMS, not per-harmonic change. Whether 0.4 dB is audible was not tested.
- DC removal needs a stationary noise window. A take without enough lead or tail silence keeps its offset and stays REVIEW.
- Analysis (`audio_analysis.family`) and oto (`voicebank.phoneme_class`) classify ざ-row, を, ゐ/ゑ, ん and っ differently. Both stages use measured landmarks, so this changes only padding constants. I left it unchanged because retuning oto constants needs listening.
- `si`, `zi`, `ti` and `tu` resolve to すぃ, ずぃ, てぃ and とぅ, as documented. A file named in Kunrei-shiki (`si.wav` for し) would therefore be mislabeled. A kana filename avoids this.
- The pitch path assumes a voice above about 145 Hz. A low-voice path exists and is tested at 113 Hz. Takes near C4 and B3 are in range.
- The cache is never pruned. `bundle.py` archives still carry timestamps. They are private exports, not the installable bank.
- No OpenUtau desktop run, no render of the real bank and no listening test were done in this audit.
