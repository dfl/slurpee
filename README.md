# slurpee

**Slurp the audio out of a YouTube video (or any file) and find out what's in it.**

One command downloads the audio (all of it, or just a time range), transcribes the
speech, turns the music into MIDI, works out the key and mode, and can strip echo and
reverb, pull out a single instrument by name, or split a conversation into one track
per voice.

```sh
slurpee "https://www.youtube.com/watch?v=lXJaRmZCmi4"
```

That gives you a folder with the transcript, MIDI files, and a `REPORT.md`:

```markdown
## Analysis

- Key/mode: **G Mixolydian** (notes of C major; out-of-scale weight 0.032)
- Tuning: A4 = 439.75 Hz (-1.0 cents)
- Tempo estimate: 103.4 BPM
- Pitch classes: G 1.0, D 0.781, F 0.673, A 0.515, C 0.294, B 0.245, E 0.219, ...
- Bass: G 1.0, F 0.651, A 0.335, B 0.171, E 0.108
```

## Features

| | What | Powered by |
|---|---|---|
| Fetch | YouTube and [~1800 other sites](https://github.com/yt-dlp/yt-dlp/blob/master/supportedsites.md), or any local audio/video file; `--start`/`--end` downloads only that range | yt-dlp, ffmpeg |
| Transcribe | Timestamped `.txt` / `.srt` / `.json`, with voice detection and removal of Whisper's repeat loops | faster-whisper (large-v3-turbo) |
| MIDI | Single-instrument (fast) or multi-instrument with drums | basic-pitch, YourMT3+ |
| Analyze | Key and mode (all 7 modes), tuning (A4 in Hz), tempo, pitch-class and bass profiles | librosa |
| De-echo | Exact removal of one discrete echo, or neural de-echo | cepstrum + inverse comb, UVR |
| Dereverb | DSP or neural reverb removal | WPE, MelBand/BS-Roformer, UVR |
| Separate | Pull out any sound by describing it: `"harp"`, `"crowd noise"`, `"speech"` | Meta SAM-Audio |
| Speakers | One track per voice, who-spoke-when, and speaker names in the transcript | pyannote speech separation |

## Install

You need [uv](https://docs.astral.sh/uv/). That's it.

```sh
uv tool install git+https://github.com/dfl/slurpee
slurpee doctor
```

The heavy tools are not installed up front. Each one installs itself the first time
you use it (see [How it works](#how-it-works)), so a plain transcription never pulls in
PyTorch. ffmpeg is used from your PATH if present, otherwise a bundled build.

## Usage

```sh
# default: transcript + MIDI + analysis
slurpee "https://youtu.be/VIDEO_ID"

# a lecture: just the words
slurpee lecture.m4a --no-midi --no-analyze --lang en

# isolate the harp, then turn only the harp into MIDI
slurpee song.mp3 --no-transcribe --separate "harp"

# a reverberant live recording with a band
slurpee live.mp3 --deecho --dereverb roformer --midi-engine yourmt3

# just 1:23 to 2:45 of a video (only that part is downloaded)
slurpee "https://youtu.be/VIDEO_ID" --start 1:23 --end 2:45

# an interview: one track per voice, transcript labelled by speaker
slurpee "https://youtu.be/VIDEO_ID" --start 10:00 --end 12:00 --speakers --no-midi --no-analyze
```

`--start` and `--end` take seconds (`83.5`), `M:SS` or `H:MM:SS`; either one can be left out.
`--speakers` detects how many people talk; `--speakers 3` tells it.

Run `slurpee run --help` for every option.

### Processing chain

```
source --+--> transcribe              (from the untouched source, or with --speakers
         |                           from each speaker's stem, merged by time)
         |
         +--> deecho --> dereverb --> separate --> MIDI --> analyze
              (each step optional; MIDI and analysis use the last output)
```

### Engines

| Flag | Value | Notes |
|---|---|---|
| `--midi-engine` | `basic-pitch` *(default)* | Fast, any pitched instrument, writes `raw.mid` and a filtered `clean.mid` |
| | `yourmt3` | Multi-instrument with GM programs and drums; slower, 536 MB model |
| `--dereverb` | `wpe` *(default)* | DSP, no model. Mild; works best on stereo |
| | `roformer` | MelBand Roformer de-reverb (anvuew), strongest |
| | `roformer-gentle` | Same, less aggressive |
| | `roformer-echo` | Removes reverb and echo together (Sucial v2) |
| | `uvr` | UVR-DeEcho-DeReverb, fast |
| `--deecho` | `cepstrum` *(default)* | One discrete echo (20 ms to 1 s); skips quietly if none is found |
| | `uvr`, `uvr-aggressive` | UVR de-echo models |
| `--overlaps` | `auto` *(default)* | With `--speakers`: tests both separators on a clip cut from the recording and splits overlapping speech with the better one |
| | `pyannote` | Skips the test and SepFormer |
| | `sepformer` | Always SepFormer (speechbrain, Libri2Mix): best on dry recordings, poor with room reverb |

`--dereverb` and `--deecho` also accept any
[audio-separator](https://github.com/nomadkaraoke/python-audio-separator) model file name.

## Output

Everything for one source lands in `./slurped/<title>/` (change the root with `-o`).
A range gets its own folder, e.g. `./slurped/<title>-1m23s-2m45s/`.

```
REPORT.md              key/mode, tuning, tempo, which steps ran
source.wav             the original audio
source.url             link and title (for URLs)
transcript.txt         plain text
transcript.srt         subtitles
transcript.json        segments with start/end times
deecho.wav             only if --deecho ran
dereverb.wav           only if --dereverb ran
stems/harp.wav         only if --separate ran (plus stems/not-harp.wav)
stems/speaker1.wav     only if --speakers ran: one file per voice (source sample rate and channels), in order of first appearance
speakers.json          who spoke when: [{start, end, speaker}]
midi/clean.mid         basic-pitch, checked against the audio (see Notes and limits)
midi/clean_dropped.csv notes removed from clean.mid, with the reason
midi/raw.mid           basic-pitch, everything
midi/yourmt3.mid       YourMT3 (multi-track)
midi/notes.csv         start, end, pitch, velocity (+ program, is_drum for YourMT3)
analysis.json          full analysis, including the top notes per 30 s section
```

## How it works

slurpee itself is small: yt-dlp, numpy/scipy and the DSP code (cepstral echo
removal, WPE). Every heavy backend lives in **its own uv virtual environment** under
`~/.cache/slurpee/envs/`, built the first time it is needed and rebuilt automatically
if its package list changes. The main process calls a small worker script inside that
environment. This keeps incompatible pins (basic-pitch wants old setuptools, YourMT3
wants an exact transformers version, SAM-Audio wants a recent torch) from colliding.

| Env | Used by | Contents |
|---|---|---|
| `whisper` | transcription | faster-whisper |
| `music` | basic-pitch MIDI, analysis | basic-pitch (ONNX), librosa, pretty_midi |
| `separator` | `--dereverb` / `--deecho` models | audio-separator; models cached in `~/.cache/slurpee/models` |
| `yourmt3` | `--midi-engine yourmt3` | torch, lightning; code + checkpoint from the HF Space `mimbres/YourMT3` |
| `sam` | `--separate` | SAM-Audio (several GB) |
| `speakers` | `--speakers` | pyannote.audio 4 with separation extras, speechbrain (SepFormer) |

```sh
slurpee setup                 # pre-install every backend
slurpee setup whisper music   # or just some
slurpee doctor                # what's installed, where
```

Set `SLURPEE_HOME` to keep envs and models somewhere other than `~/.cache/slurpee`.
Set `SLURPEE_YOURMT3_DIR` to reuse an existing YourMT3 clone instead of downloading.

## Notes and limits

- **Two features need a free Hugging Face account.** Their models are gated: you accept
  a license on each model page once, while logged in.

  | Feature | Accept the license at |
  |---|---|
  | `--separate` | [facebook/sam-audio-large](https://huggingface.co/facebook/sam-audio-large) |
  | `--speakers` | [pyannote/speech-separation-ami-1.0](https://huggingface.co/pyannote/speech-separation-ami-1.0) and [pyannote/separation-ami-1.0](https://huggingface.co/pyannote/separation-ami-1.0) |

  Log in once with `uvx --from huggingface_hub hf auth login` (a read token is enough;
  all backends share it). slurpee checks the login and every license before loading a
  model, and if one is missing it stops and prints the page to open.
- **`--speakers` keeps the original audio wherever one person talks**: each track is the
  source cut at that speaker's turns, at the source's sample rate and channels. Where
  voices overlap, the original is split between the speakers with masks from a
  separator, so some of the other voice remains there. With `--overlaps auto` slurpee
  mixes two speakers' solo speech from the recording, runs pyannote and SepFormer on it,
  and uses SepFormer only if it is clearly better (dry recordings); it needs a few
  seconds of solo speech from two speakers, otherwise it stays with pyannote. A speaker who starts talking over
  someone else is often detected late, so their turn is extended back up to 1 s over the
  other speaker (skipped where the separation shows no second voice). Strong room reverb
  can confuse the turns.
- **With `--speakers`, each speaker's track is transcribed separately**, so words spoken
  over someone else are kept. This runs Whisper once per speaker.
- **WPE is mild.** It shortens a predictable reverb tail but does little to a long,
  diffuse room. Use `--dereverb roformer` for real cleanup.
- **basic-pitch hears speech as notes.** `clean.mid` drops notes under velocity 40
  or shorter than 80 ms (`--min-velocity`, `--min-dur`). Separate the instrument
  first for the cleanest MIDI.
- **`clean.mid` keeps only notes with an attack.** Each note's pitch has to get at
  least 6 dB louder at its onset. A repeat of a string that is still ringing is
  merged into the earlier note, a note with no attack is dropped, and so is an
  octave (or 12th, 2 octaves, 17th) above a louder, longer note struck at the same
  moment. It does not catch speech that happens to rise at a note's pitch, or
  out-of-key notes.
- **The mode guess** picks the best-fitting 7-note scale, then the tonic by note and
  bass weight. A high `out_of_scale_weight` means chromatic music or lots of talking.
- audio-separator models return 44.1 kHz audio whatever the input rate.

## Development

```sh
git clone https://github.com/dfl/slurpee && cd slurpee
uv sync
uv run pytest
```

The core DSP (echo detection and removal, WPE, transcript and MIDI cleanup) is covered by
tests on synthetic signals. Backend workers live in `src/slurpee/workers/` and run
only inside their own envs, so they import nothing from slurpee. `workers/midi_cleanup.py`
is numpy only, so both `midi_worker.py` and the tests can import it.

## License

MIT. The backends and their model weights have their own licenses; SAM-Audio and
YourMT3 weights in particular come with their own terms.
