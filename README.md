# Kaidrix processing tools

These scripts build and validate a private OpenUtau Japanese CV voicebank from WAVs supplied with the voice provider's permission. Keep downloaded WAVs, the output directory, and rendered tests in private storage.

## Setup

Use Python 3.12. Create an environment in the tools directory or another location separate from the audio data.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
```

For OpenUtau synthesis, use the native Worldline library from the official OpenUtau Linux x64 release specified in the synthesis instructions below. NumPy, SciPy, Praat, and Worldline run locally. Matplotlib uses a local non-interactive backend. Set `MPLCONFIGDIR` to a writable cache if needed.

## Build from local WAVs

Download the source WAVs through an authorized Drive session. Place the exact original files in a dedicated directory. Paths below are examples.

```sh
python pipeline.py --source /path/to/private/input --root /path/to/private/kaidrix --jobs 6
```

When a Drive connector download is named by file ID, supply its metadata using `--inventory /path/to/drive-inventory.json`. Each record supplies `id`, `title`, `size` and `mime_type`. The corresponding input WAV is `<id>.wav`. Download links and Google credentials are unnecessary for subsequent builds.

The build preserves originals by SHA-256 and creates separate NFC working copies. The original archive retains previous hashes on replacement. The manifest describes the current build. An input filename recorded twice after NFC normalization is excluded pending selection. Identical decoded PCM across distinct names is reported for review. By default, retake entries are excluded and usable review entries remain available. A take that cannot be decoded or analyzed is marked REVIEW with the error, left out of the bank, and retried on the next build; the rest of the bank is still built. A stable recording pitch away from C4, such as the B3 first sample, is reported but is not a review or retake reason. A `っ` closure without a voiced vowel is reviewed, never an automatic retake.

Clicks and narrowband chirps over the held vowel are reported as `possible_click` and `possible_chirp` artifacts inside useful audio, which makes the take REVIEW. A transient just before a stop or affricate onset is reviewed because it may be a release burst that the oto would skip. Detector thresholds and the measurements behind them are documented next to their constants in `audio_analysis.py` and in `AUDIT.md`.

To update a recording, substitute the new WAV in the private input directory and run the same command. The content-addressed cache reuses analysis and restoration for unchanged source hashes, analysis code, dependencies, and audio options. Output is rebuilt so aliases and artifacts reflect the full current input. An unreadable or inconsistent cache entry is recomputed from the working copy. The installable ZIP uses fixed entry timestamps, so identical inputs give an identical archive SHA-256. Keep the source name, including decomposed Unicode spelling, if preserving the original inventory. Use a configuration copy with `--config` to adjust restoration thresholds or specify evidence-backed per-file timing and status overrides. Any `status` override requires a written `reason`. Settings are keyed by NFC filename. Set `sha256` on an override to apply it only to that exact take. Keep recording-specific overrides in a private configuration file. Pitch is analyzed without modifying the samples' pitch.

Recording-specific landmark corrections can also live in a separate private file passed with `--overrides private/overrides.json`. Do not commit that file. Its format is `{"schema": 1, "overrides": {"<NFC filename>.wav": {...}}}`. Each entry needs:

- `sha256` of the source take, so a retake never inherits it;
- `timing` with any of `consonant_onset_s`, `vowel_onset_s`, `stable_start_s`, `stable_end_s`, `useful_end_s`;
- `reason`, `evidence`, and `confidence` (`low`, `medium` or `high`);
- `previous`: when available, the earlier automatic value of each changed field, so a reader can see what was replaced;
- `needs_human_review`: `true` until someone has listened and accepted the change, then `false`.

Private entries replace config entries for the same file. The build:

- refuses landmarks out of order;
- stores each automatic value next to its override under `timing_overrides` in `sample-analysis.json`;
- lists applied and stale overrides in `build-summary.json`, with `overrides_awaiting_review` (entries still marked `needs_human_review`) and `overrides_where_analysis_moved` (entries whose automatic value now differs from `previous`, so the override may no longer be needed).

Overrides are part of the cache key, so incremental rebuilds keep them.

Romaji aliases follow Japanese IME spelling. `si zi ti tu di du tyu dyu` name different syllables in Kunrei/IME and in romaji UTAU lists, so these lyrics are unavailable. A WAV whose name uses one of those spellings keeps its filename and gets a `review_*` alias pending label review. Use hiragana, or `swi zwi thi twu dhi dwu thu dhu` for すぃ ずぃ てぃ とぅ でぃ どぅ てゅ でゅ. See `CV_OTO_REFINEMENT.md`.

## Synthesis and sealing

`synthesis.py` can create USTX test projects without a renderer. To render locally, use `--worldline` with the official Linux x64 native library from OpenUtau [build/0.1.539](https://github.com/stakira/OpenUtau/releases/tag/build%2F0.1.539) for the pinned headless reproduction. Use the Linux release's `libworldline.so` or the pinned library below. The script checks the library hash before calling native code. [Official pinned Worldline library](https://raw.githubusercontent.com/openutau/OpenUtau/build/0.1.539/runtimes/linux-x64/native/libworldline.so) The headless test exercises OpenUtau's actual Classic resampler through its native API.

```sh
PRIVATE_ROOT=/path/to/private/kaidrix
python synthesis.py \
  --bank "$PRIVATE_ROOT/deliverables/Kaidrix" \
  --original-bank "$PRIVATE_ROOT/cache/original-bank" \
  --analysis "$PRIVATE_ROOT/deliverables/sample-analysis.json" \
  --output "$PRIVATE_ROOT/deliverables/tests" \
  --worldline /path/to/libworldline.so \
  --frequency-data --ab-alias あ --ab-alias な --ab-alias ぱ --ab-alias し --ab-alias ちょ --ab-alias きょ
python seal.py "$PRIVATE_ROOT"
python reports.py "$PRIVATE_ROOT"
```

The `--frequency-data` option generates fresh frequency files on the working bank from its current WAVs. The sealing step requires frequency files for pitched recordings, recreates the installable ZIP and verifies the extracted file bytes and oto entries. The source voicebank WAVs remain at their original pitch.

## Test in OpenUtau

1. Choose **Tools → Install Singer**, select `kaidrix-voicebank.zip`, and choose **UTF-8** as the archive filename encoding. The ZIP flags its Japanese entry names as UTF-8. OpenUtau 0.1.576 on Windows gives the dialog's explicit selection precedence over the flag, so choose UTF-8 even for a sealed archive. Then open a supplied `.ustx` project. See “Installing” in `CV_OTO_REFINEMENT.md`.
   After replacing WAVs inside an existing singer folder, run **Tools → Clear Cache** before rendering. OpenUtau names cached resampler output by file path and note settings, not by file content, so it can otherwise reuse audio rendered from the old WAVs.
2. Select **Kaidrix** and **Default Phonemizer** on the track if your installation prompts for either. Choose **Classic** with the bundled **WORLDLINE** resampler, then render.
3. Use the full coverage part to verify name resolution, then listen to vowels, quick CV transitions, repeated notes, pitch changes, and the melody. The A/B renders use identical notes and gain. Pay particular attention to pronunciation and the audio identified in the quality report.
4. In **Tools → Singers**, open **Kaidrix** and inspect preutterance, overlap, and consonant landmarks for any suspicious entry.
