"""Whisper each stem and score word errors against the LibriSpeech text. Runs in slurpee's 'whisper' env.
usage: wer.py mixes_dir stems_dir method_slug [method_slug ...]"""
import json
import re
import sys
from pathlib import Path

from faster_whisper import WhisperModel

mixes, stems, slugs = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
model = WhisperModel("large-v3-turbo", device="auto", compute_type="int8")


def words(t):
    return re.sub(r"[^a-z0-9' ]", " ", t.lower()).split()


def edits(r, h):
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return d[-1]


meta = json.loads((mixes / "mixes.json").read_text())
res = {}
for slug in slugs:
    err = tot = 0
    per = []
    for m in meta:
        for spk in "ab":
            segs, _ = model.transcribe(str(stems / f"{m['name']}_{slug}_{spk.upper()}.wav"), language="en", vad_filter=True,
                                       condition_on_previous_text=False, beam_size=5)
            hyp, ref = words(" ".join(s.text for s in segs)), words(m[spk]["text"])
            e = edits(ref, hyp)
            err, tot = err + e, tot + len(ref)
            per.append(f"{100 * e / len(ref):.0f}")
    res[slug] = 100 * err / tot
    print(f"{slug:24s} WER {res[slug]:5.1f}%   per mix A/B: {' '.join(a + '/' + b for a, b in zip(per[::2], per[1::2]))}", flush=True)
(stems / "wer.json").write_text(json.dumps(res, indent=1))
