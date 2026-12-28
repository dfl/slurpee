"""Calibration clips from each speaker's longest solo stretch in the diarized mix: A alone, A+B, B alone.
usage: calib_clips.py mixes_dir pyannote_dir out_dir [max_seconds]"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from slurpee.speakers import _regions, activities, drop_short_turns

mixes, pya, out = map(Path, sys.argv[1:4])
max_s = float(sys.argv[4]) if len(sys.argv) > 4 else 6.0
out.mkdir(parents=True, exist_ok=True)
for m in json.loads((mixes / "mixes.json").read_text()):
    name = m["name"]
    x, sr = sf.read(mixes / f"{name}.wav")
    turns = drop_short_turns(json.loads((pya / f"{name}.json").read_text())["turns"], 0.1)
    names = sorted({t["speaker"] for t in turns})
    act = activities(turns, names, len(x), sr, pad=0.3)
    count = sum(act.values())
    solos = {}
    for k in names:
        regs = _regions((act[k] > 0) & (count == 1))
        s, e = max(regs, key=lambda r: r[1] - r[0]) if regs else (0, 0)
        solos[k] = x[s:e]
    L = min(int(max_s * sr), *(len(v) for v in solos.values()))
    h = L // 2
    k0, k1 = names
    a, b = solos[k0][:L], solos[k1][:L]
    # A alone, then A and B together, then B alone; truths are each voice in place, scored in the middle
    ta, tb = np.concatenate([a, np.zeros(L - h)]), np.concatenate([np.zeros(h), b])
    sf.write(out / f"{name}_{k0}.wav", ta, sr, subtype="FLOAT")
    sf.write(out / f"{name}_{k1}.wav", tb, sr, subtype="FLOAT")
    sf.write(out / f"{name}.wav", ta + tb, sr, subtype="FLOAT")
    (out / f"{name}.json").write_text(json.dumps({"overlap": [h / sr, L / sr]}))
    print(f"{name}: calibration clip {(L + L - h) / sr:.1f} s, overlap {(L - h) / sr:.1f} s")
