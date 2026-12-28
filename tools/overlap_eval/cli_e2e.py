"""Run the real `slurpee --speakers` on each test mix and score the transcript against LibriSpeech.
usage: cli_e2e.py mixes_dir out_dir [extra slurpee args ...]"""
import difflib
import json
import re
import subprocess
import sys
from pathlib import Path

mixes, out, extra = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]


def words(t):
    return re.sub(r"[^a-z0-9' ]", " ", t.lower()).split()


def errors(ref, hyp):
    ops = difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes()
    return sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in ops if op != "equal")


total = errs = 0
for m in json.loads((mixes / "mixes.json").read_text()):
    name = m["name"]
    subprocess.run(["slurpee", str(mixes / f"{name}.wav"), "-o", str(out), "--speakers", "2", "--no-midi",
                    "--no-analyze", "--lang", "en", *extra], check=True, stderr=subprocess.DEVNULL)
    d = out / name
    segs = json.loads((d / "transcript.json").read_text())["segments"]
    by = {}
    for s in segs:
        by.setdefault(s["speaker"], []).append(s["text"])
    hyp = {k: words(" ".join(v)) for k, v in by.items()}
    ra, rb = words(m["a"]["text"]), words(m["b"]["text"])
    ks = sorted(hyp) + [None, None]
    best = min(((ka, kb) for ka in ks for kb in ks if ka != kb or ka is None),
               key=lambda p: errors(ra, hyp.get(p[0], [])) + errors(rb, hyp.get(p[1], [])))
    ea, eb = errors(ra, hyp.get(best[0], [])), errors(rb, hyp.get(best[1], []))
    total, errs = total + len(ra) + len(rb), errs + ea + eb
    method = json.loads((d / "speakers.json").read_text()).get("overlaps")
    print(f"{name} rt60={m['rt60']}: {ea}/{len(ra)} + {eb}/{len(rb)} word errors; overlaps: {method}", flush=True)
print(f"total {errs}/{total} = {100 * errs / total:.1f}%")
