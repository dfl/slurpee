# slurpee

Slurp audio from YouTube (or any yt-dlp site) or a local file, then:

- transcribe speech (faster-whisper, with VAD and repeat-loop removal)
- extract MIDI (Spotify basic-pitch), raw and filtered
- analyze tuning, key/mode, tempo, pitch classes, bass
- remove a discrete echo/delay (cepstrum detect + inverse comb)
- dereverberate (WPE)
- separate any sound by text prompt (Meta SAM-Audio), e.g. `"harp"`, `"speech"`

## Install

Needs [uv](https://docs.astral.sh/uv/). ffmpeg is used from PATH if present, otherwise a bundled static build.

```sh
uv tool install /path/to/slurpee      # or: uv tool install git+<repo url>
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

Pre-install with `slurpee setup` (all) or `slurpee setup music whisper`.

## Use

```sh
slurpee "https://www.youtube.com/watch?v=lXJaRmZCmi4"
slurpee song.mp3 --no-transcribe --separate "harp"
slurpee lecture.m4a --no-midi --no-analyze --lang en
slurpee live.wav --deecho --dereverb
```

Processing chain for the music steps: `source -> deecho -> dereverb -> separate -> midi/analyze`.
Transcription always uses the untouched source.

Output in `./slurped/<title-slug>/` (change with `-o`):

```
REPORT.md          summary: key/mode, tuning, tempo, steps run
source.wav         original audio (source.url has the link + title)
transcript.txt / .srt / .json
deecho.wav  dereverb.wav  stems/<prompt>.wav  stems/not-<prompt>.wav
midi/raw.mid  midi/clean.mid  midi/notes.csv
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
