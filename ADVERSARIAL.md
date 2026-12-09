# Independent synthetic artifact review

The corpus in `adversarial_audio.py` labels events at generation time. It uses its own source and noise models. Each of 16 modes reuses 28 seeded source conditions to isolate the effect of changes and produce 448 recordings. Sample rates span 16–48 kHz and sample formats include PCM16, PCM24, and float32. Conditions include F0 from about 104 to 415 Hz, pitch drift and vibrato, moving formants, gain and noise variation, modulated fan tones, band-limited room noise, mild compression, breathiness and fades. Consonants include stops with varied bursts and aspiration, fricatives, affricates, nasal and approximant transitions. Known defects include sharp and quiet clicks, low-frequency rubs, chirps, pitch-synchronous tones, low whistles, and external broadband rustle at different positions. Some recordings mix several defects.

## Run the comparison

Run once per implementation, pointing to its own worktree. Use the same pinned Python dependencies for all three.

```sh
python adversarial_audio.py /path/to/original original-synthetic.json
python adversarial_audio.py /path/to/audited audited-synthetic.json
python adversarial_audio.py /path/to/review review-synthetic.json
```

A returned event must match the expected category and be localized within the labeled event or 32 ms of its endpoints. Overlong findings and duplicate predictions count as false positives. Each event and prediction can match at most once. Precision and recall are event-level measures. The false-positive rate counts recordings that had zero target events for that detector, including some recordings with another injected defect.

## Event results

The first version is `55e03df`. The PR is `566baf9`. The review column uses the narrower chirp and broadband click rules.

| Detector | Implementation | Matched / labeled | False predictions | Precision | Recall | Negative recordings flagged |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Chirp / whistle | Original | 57 / 196 | 0 | 100% | 29.1% | 0 / 252 |
| Chirp / whistle | PR | 122 / 196 | 2 | 98.4% | 62.2% | 2 / 252 |
| Chirp / whistle | Review | 86 / 196 | 0 | 100% | 43.9% | 0 / 252 |
| Sustained broadband click | Original | 0 / 196 | 0 | — | 0.0% | 0 / 252 |
| Sustained broadband click | PR | 3 / 196 | 52 | 5.5% | 1.5% | 40 / 252 |
| Sustained broadband click | Review | 3 / 196 | 0 | 100% | 1.5% | 0 / 252 |
| Handling or tap | Original and PR | 80 / 308 | 21 | 79.2% | 26.0% | 14 / 224 |
| Handling or tap | Review | 81 / 308 | 21 | 79.4% | 26.3% | 14 / 224 |
| External transient | All three | 29 / 56 | 23 | 55.8% | 51.8% | 19 / 420 |

The sustained click scope includes 112 injected clicks. Three were detected. The other 84 clicks fall before consonants, near vowel onset, or after release and exercise the handling detector. Combined handling and click detections found 80, 83 and 84 of 308 targets, respectively. Combined false predictions were 21, 73 and 21. A broad rustle sometimes triggered the handling label. This is a scored category mismatch even when both labels would direct a listener to the event. Handling recall for rubs was 38 of 112 in the original and PR and 39 of 112 in the review. No rub during the vowel was caught. None of the 28 whistles below the tested high-frequency detection band was caught.

| Chirp subgroup | Labeled | Original found | PR found | Review found |
| --- | ---: | ---: | ---: | ---: |
| Sustained, independently swept | 28 | 2 | 19 | 11 |
| Sustained, phase synchronized to a voice harmonic | 28 | 1 | 22 | 1 |
| Mixed defects, including independently swept chirps | 28 | 3 | 21 | 13 |
| Short sweeps under 30 ms nominal duration | 28 | 0 | 9 | 7 |
| Before and after the voice | 56 | 51 | 51 | 54 |

## Observations and evidence

- **Broadband click decision, `audio_analysis._click_series` (medium).** The PR's 4 ms high-band envelope also responds strongly to a narrow sweep. Fifty of its 52 unmatched clicks came from labeled narrow tonal injections. The remaining two came from clean vocal spectrum changes. Guard the strongest short windows against spectral concentration before peak expansion. The regression fixtures cover a narrow sweep detected as a chirp and a short broadband impulse that must still be detected.
- **Chirp harmonic and band limits, `audio_analysis._vowel_chirp` (medium).** The cascaded three-bin and five-bin smoothing uses seven FFT bins, roughly 290 Hz with a 24 ms analysis frame. Near the limits of the band, the original novelty comparison reused edge data, and its selected peak could be a clipped vocal harmonic. Require full neighborhood support and estimate the peak between bins. A rise greater than 24 dB can occur in a natural voice-synchronous resonance. The revised detector requires repeated off-harmonic evidence within a coherent candidate span. This retains some sweeps crossing a harmonic and stops the confirmed clean resonant cases from becoming chirps.
- **Upper-band thresholds and scope (limitation).** The 12 dB click excess, 12 dB chirp novelty and 24 dB strong novelty settings are heuristic and still miss many injected defects. Quiet taps, rubbing under a vowel, low whistles, short sweeps, and narrow sweeps close to voice harmonics remain difficult. An added tone synchronized exactly to the vocal oscillator can be expressed as a change in that oscillator's harmonic amplitude and phase. The synthetic label is known from construction, but the mixed waveform does not establish which source produced it.
- **Fixture assumptions (limitation).** The PR's favorable clean test thresholds establish behavior on one synthetic generator. They do not establish a universal margin over natural recording variability. These fixtures also simplify vocal acoustics and phone signal chains. Seeds are intentionally paired across modes, so counts should not be treated as independent population estimates. Precision and recall describe these injected signals only. They do not establish real-recording accuracy, audibility, or pronunciation.

The regression suite uses labeled sound sources and checks emitted events. The broader corpus is behavioral evidence about the methods' tradeoffs.
