# OpenUtau.Core harness

A console program that drives OpenUtau.Core 0.1.539 without the desktop UI. It uses the app's own code for loading singers, installing voicebank ZIPs, phonemizing and rendering, so results match the desktop app for those steps. It does not draw the editor or play audio.

## Build (Linux x64)

The project file expects an OpenUtau checkout named `src` next to this folder:

```sh
mkdir openutau-run && cd openutau-run
git clone --depth 1 --branch build/0.1.539 https://github.com/openutau/OpenUtau.git src
cp -r /path/to/kaidrix-utau/tools/openutau-harness harness
dotnet build -c Release harness/harness.csproj
H=harness/bin/Release/net8.0/linux-x64/harness
```

Requires the .NET 8 SDK. For another platform, change `RuntimeIdentifier` and the native runtime folder in `harness.csproj`.

## Use

OpenUtau keeps singers under `$XDG_DATA_HOME/OpenUtau/Singers` and its render cache under `$XDG_CACHE_HOME/OpenUtau` on Linux. Point both at scratch folders so the harness never touches a real installation, and use a fresh cache folder whenever WAVs change under an existing singer folder (the cache is keyed by file path, not content).

```sh
export XDG_DATA_HOME=/tmp/ou-data XDG_CACHE_HOME=/tmp/ou-cache
$H install bank.zip "$XDG_DATA_HOME/OpenUtau/Singers" shift_jis shift_jis   # the install dialog's defaults
$H check                                    # otos, missing WAVs, voicebank checker errors per singer
$H decode bank.zip shift_jis                # entry names as the installer would read them
$H render project.ustx out.wav > placement.tsv
```

`render` waits for phonemization, renders the mixdown with the track's renderer, resampler and wavtool, and prints one line per phoneme:

| column | meaning |
|---|---|
| 1 | part name |
| 2 | note lyric |
| 3 | phoneme |
| 4 | oto alias used, `-` if none |
| 5 | note start (ms) |
| 6 | phoneme start (ms) |
| 7, 8 | preutterance and overlap OpenUtau applied (ms) |
| 9, 10 | automatic preutterance and overlap before user edits (ms) |
| 11, 12, 13 | oto preutterance, overlap and consonant (ms) |
| 14 | `ok` or `ERROR` |

Column 6 is the phoneme's position on the timeline (the beat). OpenUtau starts the sample the applied preutterance (column 7) earlier, so a CV sample's vowel lands on the beat when its oto preutterance ends at the vowel onset.
