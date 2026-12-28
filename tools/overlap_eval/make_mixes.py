"""Build two-speaker overlap test mixes from LibriSpeech utterances.
usage: make_mixes.py utts_dir out_dir"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

utts, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
meta = json.loads((utts / "meta.json").read_text())
SR = 16000
rng = np.random.default_rng(7)


def f0_median(x):
    """Median autocorrelation pitch over voiced 40 ms frames; enough to split male/female."""
    f = []
    for i in range(0, len(x) - 640, 320):
        fr = x[i : i + 640] * np.hanning(640)
        if np.sqrt(np.mean(fr**2)) < 0.02:
            continue
        ac = np.correlate(fr, fr, "full")[639:]
        lo, hi = SR // 400, SR // 60
        k = lo + np.argmax(ac[lo:hi])
        if ac[k] > 0.5 * ac[0]:
            f.append(SR / k)
    return float(np.median(f))


def active_rms(x):
    fr = x[: len(x) // 320 * 320].reshape(-1, 320)
    e = np.sqrt(np.mean(fr**2, 1))
    return float(np.sqrt(np.mean(e[e > 0.1 * e.max()] ** 2)))


def rir(rt60):
    n = int(rt60 * SR)
    h = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    h[:80] = 0
    h[0] = 1.0
    return h / np.sqrt(np.sum(h**2))


speakers = {}
for m in meta:
    speakers.setdefault(m["speaker"], []).append(m)
gender = {s: ("F" if f0_median(sf.read(utts / f"{ms[0]['id']}.wav")[0]) > 165 else "M") for s, ms in speakers.items()}
F = [s for s in speakers if gender[s] == "F"]
M = [s for s in speakers if gender[s] == "M"]
print(f"{len(F)} female, {len(M)} male speakers")

plan = [  # (genders, B level vs A in dB, overlap s, reverb rt60)
    ("FM", 0, 3.0, 0), ("FM", 5, 3.0, 0), ("FM", -5, 3.0, 0), ("MM", 0, 3.0, 0),
    ("FF", 0, 3.0, 0), ("MF", 0, 1.5, 0), ("MM", 5, 1.5, 0), ("FM", 0, 3.0, 0.6),
    ("FM", 0, 3.0, 0.3), ("MM", 0, 3.0, 0.4), ("FF", 5, 2.0, 0.3),
]
pools = {"F": list(F), "M": list(M)}
for p in pools.values():
    rng.shuffle(p)
mixes = []
for i, (g, db, ov, rt) in enumerate(plan, 1):
    sa, sb = pools[g[0]].pop(), pools[g[1]].pop()
    ua, ub = speakers[sa][0], speakers[sb][0]
    a, b = sf.read(utts / f"{ua['id']}.wav")[0], sf.read(utts / f"{ub['id']}.wav")[0]
    a, b = a / active_rms(a), b / active_rms(b) * 10 ** (db / 20)
    if rt:
        a, b = fftconvolve(a, rir(rt))[: len(a) + int(0.3 * SR)], fftconvolve(b, rir(rt))[: len(b) + int(0.3 * SR)]
    start_b = len(a) - int(ov * SR)
    n = start_b + len(b) + SR // 2
    A, B = np.zeros(n), np.zeros(n)
    A[: len(a)], B[start_b : start_b + len(b)] = a, b
    k = 0.9 / np.abs(A + B).max()
    A, B = A * k, B * k
    name = f"mix{i}"
    sf.write(out / f"{name}.wav", A + B, SR, subtype="FLOAT")
    sf.write(out / f"{name}_a.wav", A, SR, subtype="FLOAT")
    sf.write(out / f"{name}_b.wav", B, SR, subtype="FLOAT")
    mixes.append({"name": name, "genders": g, "b_db": db, "rt60": rt,
                  "a": {"speaker": sa, "text": ua["text"], "start": 0.0, "end": len(a) / SR},
                  "b": {"speaker": sb, "text": ub["text"], "start": start_b / SR, "end": (start_b + len(b)) / SR},
                  "overlap": [start_b / SR, len(a) / SR]})
    print(name, g, f"B {db:+d} dB", f"overlap {ov} s", f"rt60 {rt}", f"{n / SR:.1f} s")
(out / "mixes.json").write_text(json.dumps(mixes, indent=1))
