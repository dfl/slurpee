# slurpee

Slurp audio from YouTube (or any yt-dlp site) or a local file, then:

- transcribe speech (faster-whisper, with VAD and repeat-loop removal)
- extract MIDI: Spotify basic-pitch (fast, raw + filtered) or YourMT3+ (multi-instrument + drums)
- analyze tuning, key/mode, tempo, pitch classes, bass
- remove echo/delay: cepstrum detect + inverse comb, or UVR de-echo models
- dereverberate: WPE (DSP), or neural MelBand/BS-Roformer and UVR models via audio-separator
- separate any sound by text prompt (Meta SAM-Audio), e.g. `"harp"`, `"speech"`

## Install

Needs [uv](https://docs.astral.sh/uv/). ffmpeg is used from PATH if present, otherwise a bundled static build.

```sh
uv tool install git+https://github.com/dfl/slurpee
slurpee doctor
```

Heavy backends install themselves on first use into separate uv venvs under
`~/.cache/slurpee/envs/` (override with `SLURPEE_HOME`), so their pinned
dependencies never clash:

| env | used by | packages |
|---|---|---|
| `whisper` | transcribe | faster-whisper |
| `music` | `--midi`, `--analyze` | basic-pitch (onnx), librosa, pretty_midi |
| `sam` | `--separate` | sam-audio (torch, several GB) |
| `separator` | `--dereverb roformer` etc, `--deecho uvr` | audio-separator (models cached in `~/.cache/slurpee/models`) |
| `yourmt3` | `--midi-engine yourmt3` | torch, lightning; code + 536 MB checkpoint from HF Space `mimbres/YourMT3` (or set `SLURPEE_YOURMT3_DIR` to an existing clone) |

Pre-install with `slurpee setup` (all) or `slurpee setup music whisper`.

## Use

```sh
slurpee "https://www.youtube.com/watch?v=lXJaRmZCmi4"
slurpee song.mp3 --no-transcribe --separate "harp"
slurpee lecture.m4a --no-midi --no-analyze --lang en
slurpee live.wav --deecho --dereverb
slurpee band.mp3 --dereverb roformer --midi-engine yourmt3
```

Engines:

| flag | value | what |
|---|---|---|
| `--dereverb` | `wpe` (default) | DSP linear prediction, no model; mild |
| | `roformer` | MelBand Roformer de-reverb (anvuew), strongest |
| | `roformer-gentle` | same, less aggressive |
| | `roformer-echo` | MelBand Roformer de-reverb + echo (Sucial v2) |
| | `uvr` | UVR-DeEcho-DeReverb (VR arch, fast) |
| `--deecho` | `cepstrum` (default) | one discrete echo, exact inverse |
| | `uvr`, `uvr-aggressive` | UVR de-echo models |
| `--midi-engine` | `basic-pitch` (default), `yourmt3` | |

Any other audio-separator model file name also works for `--dereverb`/`--deecho`
(list: `~/.cache/slurpee/envs/separator/bin/audio-separator --list_models`).

Processing chain for the music steps: `source -> deecho -> dereverb -> separate -> midi/analyze`.
Transcription always uses the untouched source.

Output in `./slurped/<title-slug>/` (change with `-o`):

```
REPORT.md          summary: key/mode, tuning, tempo, steps run
source.wav         original audio (source.url has the link + title)
transcript.txt / .srt / .json
deecho.wav  dereverb.wav  stems/<prompt>.wav  stems/not-<prompt>.wav
midi/raw.mid  midi/clean.mid  midi/notes.csv     (basic-pitch)
midi/yourmt3.mid  midi/notes.csv                  (yourmt3; notes.csv has program + is_drum)
analysis.json
```

## Notes and limits

- SAM-Audio weights are gated: accept the license at
  https://huggingface.co/facebook/sam-audio-large, then log in once with
  `~/.cache/slurpee/envs/sam/bin/hf auth login` (after `slurpee setup sam`).
- WPE removes the linearly predictable late tail (about 6 to 9 dB on comb-style
  reverb in tests). It does little on short or diffuse rooms, and it works better on
  stereo than on mono.
- `--deecho` handles one discrete echo (slapback / single delay tap, 20 ms to 1 s).
  It skips quietly when the cepstral peak is not clear.
- basic-pitch merges ringing notes and can mark speech as notes. `clean.mid` drops
  notes below velocity 40 or shorter than 80 ms (`--min-velocity`, `--min-dur`).
- The mode guess picks the best-fitting 7-note collection, then the tonic by
  pitch-class plus bass weight. Check `out_of_scale_weight` in the report: higher
  values mean the music is chromatic or speech-heavy.

## Develop

```sh
uv sync
uv run pytest
```

## License

MIT. Backends keep their own licenses (SAM-Audio and YourMT3 weights have their own terms).
