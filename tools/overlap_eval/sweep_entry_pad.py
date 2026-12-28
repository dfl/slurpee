"""Sweep hybrid_stems(entry_pad=...) on the overlap test set.
usage: sweep_entry_pad.py mixes_dir pyannote_dir out_dir pad [pad ...]"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from slurpee.speakers import drop_short_turns, hybrid_stems

mixes, pya, out = map(Path, sys.argv[1:4])
pads = [float(p) for p in sys.argv[4:]]
out.mkdir(parents=True, exist_ok=True)
SR = 16000


def sisdr(est, ref):
    c = est @ ref / (ref @ ref)
    return 10 * np.log10(np.sum((c * ref) ** 2) / (np.sum((est - c * ref) ** 2) + 1e-20) + 1e-20)


def onset(x):
    e = 10 * np.log10(np.mean(x[: len(x) // 160 * 160].reshape(-1, 160) ** 2, 1) + 1e-12)
    return int(np.argmax(e > e.max() - 30) * 160)


def offset(x):
    return len(x) - onset(x[::-1])


rows = []
for m in json.loads((mixes / "mixes.json").read_text()):
    name = m["name"]
    x = sf.read(mixes / f"{name}.wav")[0]
    ra, rb = sf.read(mixes / f"{name}_a.wav")[0], sf.read(mixes / f"{name}_b.wav")[0]
    turns = drop_short_turns(json.loads((pya / f"{name}.json").read_text())["turns"], 0.1)
    names = sorted({t["speaker"] for t in turns})
    sep = {k: sf.read(pya / name / f"{k}.wav")[0] for k in names}
    b_on, a_off = onset(rb), offset(ra)
    solo_a, solo_b, ov = slice(int(0.5 * SR), b_on), slice(a_off, offset(rb)), slice(b_on, a_off)
    ka = max(names, key=lambda k: abs(sep[k][solo_a] @ ra[solo_a]) / (np.linalg.norm(sep[k][solo_a]) + 1e-9))
    kb = next(k for k in names if k != ka)
    for p in pads:
        st = {k: v[:, 0] for k, v in hybrid_stems(x[:, None], SR, sep, SR, turns, entry_pad=p).items()}
        for spk, k in (("A", ka), ("B", kb)):
            sf.write(out / f"{name}_pad{p:g}_{spk}.wav", st[k], SR, subtype="FLOAT")
        rows.append({"mix": name, "pad": p,
                     "ov_a": sisdr(st[ka][ov], ra[ov]) - sisdr(x[ov], ra[ov]), "ov_b": sisdr(st[kb][ov], rb[ov]) - sisdr(x[ov], rb[ov]),
                     "solo_a": sisdr(st[ka][solo_a], ra[solo_a]), "solo_b": sisdr(st[kb][solo_b], rb[solo_b])})

(out / "sweep.json").write_text(json.dumps(rows, indent=1))
print(f"{'entry pad':>9s} {'overlap SI-SDRi':>16s} {'A solo SI-SDR (median)':>23s} {'B solo':>7s}")
for p in pads:
    r = [x for x in rows if x["pad"] == p]
    print(f"{p:9g} {np.mean([x['ov_a'] for x in r] + [x['ov_b'] for x in r]):16.1f} {np.median([x['solo_a'] for x in r]):23.1f} {np.median([x['solo_b'] for x in r]):7.1f}")
print("\nper mix overlap SI-SDRi A/B and A solo:")
for p in pads:
    r = [x for x in rows if x["pad"] == p]
    print(f"pad {p:<4g}", " ".join(f"{x['mix'][3:]}:{x['ov_a']:+.1f}/{x['ov_b']:+.1f}|{x['solo_a']:.0f}" for x in r))
