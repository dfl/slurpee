import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from slurpee import envs
from slurpee.text import collapse_repeats, parse_time, to_srt

COMMANDS = {"run", "setup", "doctor"}


def parse(argv):
    if argv and argv[0] not in COMMANDS and not argv[0].startswith("-"):
        argv = ["run", *argv]
    p = argparse.ArgumentParser(prog="slurpee", description="Slurp audio from a URL or file and analyze it.")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="fetch + process (default when given a URL or file)")
    r.add_argument("src", help="YouTube (any yt-dlp) URL or local audio/video file")
    r.add_argument("--start", type=parse_time, metavar="TIME", help="start of the clip: seconds, M:SS or H:MM:SS")
    r.add_argument("--end", type=parse_time, metavar="TIME", help="end of the clip: seconds, M:SS or H:MM:SS")
    r.add_argument("-o", "--out", default="slurped", help="output root (default: ./slurped)")
    r.add_argument("--transcribe", action=argparse.BooleanOptionalAction, default=True, help="whisper transcript")
    r.add_argument("--midi", action=argparse.BooleanOptionalAction, default=True, help="basic-pitch MIDI")
    r.add_argument("--analyze", action=argparse.BooleanOptionalAction, default=True, help="tuning/key/mode/tempo")
    r.add_argument("--midi-engine", choices=["basic-pitch", "yourmt3"], default="basic-pitch",
                   help="basic-pitch (fast, one instrument) or yourmt3 (multi-instrument + drums, slower)")
    r.add_argument("--deecho", nargs="?", const="cepstrum", metavar="ENGINE",
                   help="cepstrum (default, single discrete echo), uvr, uvr-aggressive, or an audio-separator model file")
    r.add_argument("--dereverb", nargs="?", const="wpe", metavar="ENGINE",
                   help="wpe (default), roformer, roformer-gentle, roformer-echo, uvr, or an audio-separator model file")
    r.add_argument("--separate", metavar="PROMPT", help='SAM-Audio text-prompted separation, e.g. "harp"')
    r.add_argument("--whisper-model", default="large-v3-turbo")
    r.add_argument("--lang", default="auto", help="language code or auto")
    r.add_argument("--min-velocity", type=int, default=40, help="clean.mid velocity floor")
    r.add_argument("--min-dur", type=float, default=0.08, help="clean.mid min note length (s)")

    s = sub.add_parser("setup", help="pre-install backend envs")
    s.add_argument("envs", nargs="*", default=list(envs.ENVS), choices=list(envs.ENVS))

    sub.add_parser("doctor", help="show tool and backend status")
    return p.parse_args(argv)


def log(msg):
    print(f"slurpee: {msg}", file=sys.stderr, flush=True)


def transcribe(wav, workdir, model, lang):
    raw = workdir / "transcript.raw.json"
    envs.run_worker("whisper", "whisper_worker", wav, raw, model, lang)
    data = json.loads(raw.read_text())
    segs = collapse_repeats(data["segments"])
    (workdir / "transcript.json").write_text(json.dumps({**data, "segments": segs}, indent=1))
    (workdir / "transcript.srt").write_text(to_srt(segs))
    (workdir / "transcript.txt").write_text("\n".join(s["text"].strip() for s in segs) + "\n")
    raw.unlink()
    log(f"transcript: {len(segs)} segments ({len(data['segments']) - len(segs)} repeated dropped)")


def separator(wav, workdir, engine, kind):
    from slurpee.separator import pick_dry, resolve_model

    model = resolve_model(engine, kind)
    log(f"{kind}: audio-separator {model}")
    files = envs.run_worker("separator", "separator_worker", wav, model, workdir / kind, envs.home() / "models", capture=True)
    out = workdir / f"{kind}.wav"
    Path(pick_dry(files)).replace(out)
    return out


def deecho(wav, workdir):
    from slurpee.echo import detect_echo, remove_echo

    x, sr = sf.read(wav, always_2d=True)
    found = detect_echo(x.mean(1), sr)
    if not found:
        log("deecho: no discrete echo found, skipping")
        return wav, None
    delay, gain = found
    log(f"deecho: echo at {1000 * delay / sr:.1f} ms, gain {gain:.2f} ({20 * np.log10(gain):.1f} dB)")
    y = np.stack([remove_echo(x[:, c], delay, gain) for c in range(x.shape[1])], 1)
    out = workdir / "deecho.wav"
    sf.write(out, y / max(1.0, np.abs(y).max()), sr, subtype="PCM_24")
    return out, {"delay_ms": round(1000 * delay / sr, 2), "gain": round(gain, 3)}


def dereverb(wav, workdir):
    from slurpee.dereverb import dereverb as wpe

    x, sr = sf.read(wav, always_2d=True)
    log(f"dereverb: WPE on {x.shape[1]} ch, {len(x) / sr:.0f} s")
    y = wpe(x, sr)
    out = workdir / "dereverb.wav"
    sf.write(out, y / max(1.0, np.abs(y).max()), sr, subtype="PCM_24")
    return out


def separate(wav, workdir, prompt):
    stems = workdir / "stems"
    stems.mkdir(exist_ok=True)
    slug = "".join(c if c.isalnum() else "-" for c in prompt.lower()).strip("-")
    target, residual = stems / f"{slug}.wav", stems / f"not-{slug}.wav"
    log(f'separate: SAM-Audio "{prompt}" (needs Hugging Face access to facebook/sam-audio-large)')
    envs.run_worker("sam", "sam_worker", wav, prompt, target, residual)
    return target


def report(workdir, info):
    lines = [f"# {workdir.name}", ""]
    if (workdir / "source.url").exists():
        lines += [f"Source: {(workdir / 'source.url').read_text().splitlines()[0]}", ""]
    lines += ["## Steps", ""] + [f"- {k}: {v}" for k, v in info.items()] + [""]
    a = workdir / "analysis.json"
    if a.exists():
        d = json.loads(a.read_text())
        k = d["key"]
        lines += [
            "## Analysis",
            "",
            f"- Key/mode: **{k['tonic']} {k['mode']}** (notes of {k['parent_major']} major; out-of-scale weight {k['out_of_scale_weight']})",
            f"- Tuning: A4 = {d['a4_hz']} Hz ({d['tuning_cents']:+} cents)",
            f"- Tempo estimate: {d['tempo_bpm']} BPM",
            "- Pitch classes: " + ", ".join(f"{n} {w}" for n, w in d["pitch_classes"].items()),
            "- Bass: " + ", ".join(f"{n} {w}" for n, w in d["bass"].items()),
            "",
        ]
    (workdir / "REPORT.md").write_text("\n".join(lines))


def run(a):
    from slurpee.fetch import fetch

    workdir, src_wav = fetch(a.src, a.out, a.start, a.end)
    log(f"fetched -> {src_wav}")
    info = {"source": src_wav.name}
    if a.transcribe:
        transcribe(src_wav, workdir, a.whisper_model, a.lang)
        info["transcript"] = "transcript.txt / .srt / .json"
    music = src_wav
    if a.deecho == "cepstrum":
        music, echo = deecho(music, workdir)
        info["deecho"] = echo or "no echo found"
    elif a.deecho:
        music = separator(music, workdir, a.deecho, "deecho")
        info["deecho"] = f"{music.name} ({a.deecho})"
    if a.dereverb == "wpe":
        music = dereverb(music, workdir)
        info["dereverb"] = f"{music.name} (wpe)"
    elif a.dereverb:
        music = separator(music, workdir, a.dereverb, "dereverb")
        info["dereverb"] = f"{music.name} ({a.dereverb})"
    if a.separate:
        music = separate(music, workdir, a.separate)
        info["separate"] = f"stems/{music.name}"
    if a.midi and a.midi_engine == "yourmt3":
        repo = Path(os.environ.get("SLURPEE_YOURMT3_DIR", envs.home() / "src" / "YourMT3"))
        envs.run_worker("yourmt3", "yourmt3_worker", music, workdir / "midi", repo)
        info["midi"] = f"midi/yourmt3.mid (from {music.name})"
    elif a.midi:
        envs.run_worker("music", "midi_worker", music, workdir / "midi", a.min_velocity, a.min_dur)
        info["midi"] = f"midi/raw.mid, midi/clean.mid (from {music.name})"
    if a.analyze:
        extra = [workdir / "midi" / "notes.csv"] if a.midi else []
        envs.run_worker("music", "analyze_worker", music, workdir / "analysis.json", *extra)
        info["analysis"] = f"analysis.json (from {music.name})"
    report(workdir, info)
    log(f"done -> {workdir}/REPORT.md")


def doctor():
    import shutil

    from slurpee.fetch import ffmpeg

    print(f"uv:     {shutil.which('uv') or 'MISSING (needed for backends)'}")
    print(f"ffmpeg: {ffmpeg()}")
    print(f"home:   {envs.home()}")
    for name in envs.ENVS:
        marker = envs.env_dir(name) / ".slurpee-spec"
        print(f"env {name:8s} {'installed' if marker.exists() else 'not installed (auto on first use)'}")


def main(argv=None):
    a = parse(sys.argv[1:] if argv is None else argv)
    if a.cmd == "run":
        run(a)
    elif a.cmd == "setup":
        for name in a.envs:
            envs.ensure_env(name)
    elif a.cmd == "doctor":
        doctor()
