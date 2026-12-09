# Render and audition the Kaidrix CV tests

Install `kaidrix-voicebank.zip` from OpenUtau’s **Tools → Install Singer** menu. Open `kaidrix-test.ustx` and select Kaidrix if the track does not automatically load the singer. The track uses the Default phonemizer and Classic renderer with the built-in `worldline` resampler. The five score parts cover each primary alias, sustained vowels, consonant transitions, rapid and repeated notes, and an original melody. The pitch stress test ranges from A3 to F4. The separate alternate-alias project checks the romaji and extra kana mappings.

Play the short sequences and use **File → Export Audio** to render the full score. Listen for missing syllables, clipped consonants, pauses between adjacent notes, changes in vowel color, and chirps or low-frequency noise. Use headphones at a comfortable volume. Compare `ab-original.wav` and `ab-restored.wav` from the same score and compare `coverage.wav` to the appropriate kana in the piano roll. The A/B files use the same export gain. The resampler applies its built-in gain compensation per note.

## Reproduce the headless render

The Python harness uses the pinned Linux x86-64 build of OpenUtau’s native Worldline resampler. It applies a deterministic overlap-and-fade mixer to the notes. The USTX can be played in OpenUtau to check its native wavtool and full playback path.

Install the Python dependencies listed in `requirements.txt`, then download the 0.1.539 native library from the OpenUtau repository:

```bash
curl -fL https://raw.githubusercontent.com/openutau/OpenUtau/build/0.1.539/runtimes/linux-x64/native/libworldline.so -o libworldline.so
sha256sum libworldline.so
```

The expected digest is `33a4123188bcf7b0b8fec4ae6c5bf882fb16b1aaa5aec6cd3391eccb5a69c490`. The harness checks this digest before loading the binary.

```bash
python synthesis.py \
  --bank /private/path/Kaidrix \
  --original-bank /private/path/original-bank \
  --analysis /private/path/sample-analysis.json \
  --output /private/path/tests \
  --worldline ./libworldline.so \
  --frequency-data \
  --ab-alias あ --ab-alias な --ab-alias ぱ --ab-alias し --ab-alias ちょ --ab-alias きょ
```

The optional original-bank directory uses untouched WAV contents with a matching oto. Omit this argument for processed-bank-only tests. The optional analysis JSON adds frequency cross-checks. Add `--refresh-frequency` to rebuild all FRQ files after changing frequency-analysis settings. The measured outputs and per-note diagnostics are in `render-report.json`.

The native round-trip fixture can be reproduced with `KAIDRIX_TEST_WORLDLINE=./libworldline.so python -m unittest test_synthesis -v` from the tools directory.
