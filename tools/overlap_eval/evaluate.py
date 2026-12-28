"""Build stems with several overlap methods and score them inside the true overlap.
usage: evaluate.py mixes_dir pyannote_dir sepformer_dir out_dir"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import istft, stft

from slurpee.filters import highpass
from slurpee.speakers import _activity, _ramp, drop_short_turns, hybrid_stems

mixes, pya, sep, out = map(Path, sys.argv[1:5])
out.mkdir(parents=True, exist_ok=True)
SR, PAD, FADE = 16000, 0.1, 0.02
NPS, HOP = 1024, 256


def masked(x, ests, p=2.0, band_hz=None):
    """Soft masks |S_k|^p / sum |S_j|^p from the estimates, applied to the original x. Above band_hz the
    mask is the per-frame ratio of the estimates' energy below band_hz (for band-limited separators)."""
    _, _, X = stft(x, SR, nperseg=NPS, noverlap=NPS - HOP)
    P = [np.abs(stft(e, SR, nperseg=NPS, noverlap=NPS - HOP)[2]) ** p for e in ests]
    if band_hz:
        f = np.fft.rfftfreq(NPS, 1 / SR)
        lo = f < band_hz
        for k in range(len(P)):
            P[k][~lo] = P[k][lo].sum(0, keepdims=True)
            P[k][~lo] /= max(lo.sum(), 1)
        tot_lo = sum(q[lo].sum(0, keepdims=True) for q in P)
    total = sum(P) + 1e-12
    res = []
    for k in range(len(P)):
        M = P[k] / total
        if band_hz:
            M[~lo] = (P[k][lo].sum(0, keepdims=True) / (tot_lo + 1e-12)).repeat((~lo).sum(), 0)
        res.append(istft(M * X, SR, nperseg=NPS, noverlap=NPS - HOP)[1][: len(x)])
    return res


def masks_for(x, ests, p, band_hz):
    """Return (masked signals, per-frame contrast) so a caller can pick per region."""
    return masked(x, ests, p, band_hz)


def contrast(ests, sl):
    """Energy-weighted mean |M_0 - M_1| of the p=2 masks over a region: 0 = estimates identical, 1 = disjoint."""
    P = [np.abs(stft(e[sl], SR, nperseg=NPS, noverlap=NPS - HOP)[2]) ** 2 for e in ests]
    tot = P[0] + P[1] + 1e-12
    return float(np.sum(np.abs(P[0] - P[1])) / np.sum(tot))


def assemble(x, turns, names, overlap_audio):
    """Original where one speaker talks, overlap_audio[k] where 2+ talk, crossfaded (same rules as hybrid_stems)."""
    n = len(x)
    act = {k: _activity(turns, k, n, SR, PAD) for k in names}
    count = sum(act.values())
    return {k: x * _ramp(act[k] * (count == 1), SR, FADE) + overlap_audio[k] * _ramp(act[k] * (count > 1), SR, FADE)
            for k in names}


def sisdr(est, ref):
    c = est @ ref / (ref @ ref)
    return 10 * np.log10(np.sum((c * ref) ** 2) / np.sum((est - c * ref) ** 2) + 1e-20)


def scores(stem, own, other, mix, sl):
    s, o, t, m = stem[sl], own[sl], other[sl], mix[sl]
    c, *_ = np.linalg.lstsq(np.stack([o, t], 1), s, rcond=None)
    return {"sisdri": sisdr(s, o) - sisdr(m, o), "level_db": 20 * np.log10(abs(c[0]) + 1e-12),
            "leak_db": 20 * np.log10(abs(c[0]) * np.linalg.norm(o) / (abs(c[1]) * np.linalg.norm(t) + 1e-12))}


rows = []
for m in json.loads((mixes / "mixes.json").read_text()):
    name = m["name"]
    x = sf.read(mixes / f"{name}.wav")[0]
    ra, rb = sf.read(mixes / f"{name}_a.wav")[0], sf.read(mixes / f"{name}_b.wav")[0]
    turns = drop_short_turns(json.loads((pya / f"{name}.json").read_text())["turns"], 0.1)
    names = sorted({t["speaker"] for t in turns})
    pyan = {k: highpass(sf.read(pya / name / f"{k}.wav")[0][: len(x)], SR, 60) for k in names}
    # which pyannote speaker is reference A: the one that correlates with A in A's solo region
    solo_a = slice(int(1 * SR), int((m["b"]["start"] - 0.5) * SR))
    ka = max(names, key=lambda k: abs(pyan[k][solo_a] @ ra[solo_a]) / (np.linalg.norm(pyan[k][solo_a]) + 1e-9))
    kb = next(k for k in names if k != ka)
    # SepFormer outputs: match to pyannote speakers per detected overlap region
    sf2 = sf.read(sep / f"{name}.wav")[0][: len(x)]
    act = {k: _activity(turns, k, len(x), SR, PAD) for k in names}
    ovm = (sum(act.values()) > 1).astype(int)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ovm, [0]])))
    sep_k = {k: np.zeros(len(x)) for k in names}
    for s, e in zip(edges[::2], edges[1::2]):
        c = [[abs(sf2[s:e, j] @ pyan[k][s:e]) / (np.linalg.norm(sf2[s:e, j]) + 1e-9) for j in (0, 1)] for k in (ka, kb)]
        j_a = 0 if c[0][0] + c[1][1] >= c[0][1] + c[1][0] else 1
        sep_k[ka][s:e], sep_k[kb][s:e] = sf2[s:e, j_a], sf2[s:e, 1 - j_a]
    # (neighbouring samples of the excerpt are needed for the STFT masks)
    pad = int(0.2 * SR)
    for s, e in zip(edges[::2], edges[1::2]):
        a, b = max(0, s - pad), min(len(x), e + pad)
        j_a = 0 if np.allclose(sep_k[ka][s:e], sf2[s:e, 0]) else 1
        sep_k[ka][a:b], sep_k[kb][a:b] = sf2[a:b, j_a], sf2[a:b, 1 - j_a]

    methods = {
        "mix (no separation)": assemble(x, turns, names, {k: x for k in names}),
        "slurpee hybrid_stems (new)": {k: v[:, 0] for k, v in hybrid_stems(x[:, None], SR, {k: sf.read(pya / name / f"{k}.wav")[0] for k in names}, SR, turns).items()},
    }
    for p_ in (1, 2, 4):
        methods[f"pyannote masks p={p_}"] = assemble(x, turns, names, dict(zip(names, masked(x, [pyan[k] for k in names], p_))))
        methods[f"sepformer masks p={p_}"] = assemble(x, turns, names, dict(zip(names, masked(x, [sep_k[k] for k in names], p_, band_hz=3800))))
    # per overlap region: whichever separator's masks are more decisive
    pm, sm = methods["pyannote masks p=2"], methods["sepformer masks p=2"]
    chosen = {k: pm[k].copy() for k in names}
    for s_, e_ in zip(edges[::2], edges[1::2]):
        a_, b_ = max(0, s_ - pad), min(len(x), e_ + pad)
        sl = slice(s_, e_)
        cs, cp = contrast([sep_k[k] for k in names], sl), contrast([pyan[k] for k in names], sl)
        print(f"  {name} overlap {s_ / SR:.2f}-{e_ / SR:.2f}s contrast sepformer {cs:.2f} pyannote {cp:.2f}")
        if cs > cp:
            for k in names:
                chosen[k][a_:b_] = sm[k][a_:b_]
    methods["pick per region p=2"] = chosen
    # blend: geometric mean of the two magnitude estimates (agree -> keep, disagree -> soften)
    blend = [np.sqrt(np.abs(stft(pyan[k], SR, nperseg=NPS, noverlap=NPS - HOP)[2]) * np.abs(stft(sep_k[k], SR, nperseg=NPS, noverlap=NPS - HOP)[2])) for k in names]
    blend_t = [istft(b, SR, nperseg=NPS, noverlap=NPS - HOP)[1][: len(x)] for b in blend]  # magnitude-only proxy signals
    methods["blend masks p=2"] = assemble(x, turns, names, dict(zip(names, masked(x, blend_t, 2))))
    true_ov = slice(int(m["overlap"][0] * SR), int(m["overlap"][1] * SR))
    for meth, stems in methods.items():
        for spk, k, own, oth in (("A", ka, ra, rb), ("B", kb, rb, ra)):
            slug = "".join(c if c.isalnum() else "-" for c in meth.split(" (")[0]).strip("-")
            sf.write(out / f"{name}_{slug}_{spk}.wav", stems[k], SR, subtype="FLOAT")
            rows.append({"mix": name, "method": meth, "spk": spk, **scores(stems[k], own, oth, x, true_ov)})

(out / "scores.json").write_text(json.dumps(rows, indent=1))
print(f"{'method':34s} {'SI-SDRi dB':>11s} {'level dB':>9s} {'leak dB':>8s}   (mean over {len(rows) // len(methods) // 2} mixes x 2 speakers, true overlap)")
for meth in dict.fromkeys(r["method"] for r in rows):
    r = [x for x in rows if x["method"] == meth]
    print(f"{meth:34s} {np.mean([x['sisdri'] for x in r]):11.1f} {np.mean([x['level_db'] for x in r]):9.1f} {np.mean([x['leak_db'] for x in r]):8.1f}")
print()
print("per mix SI-SDRi A/B:", " ".join(dict.fromkeys(r["mix"] for r in rows)))
for meth in dict.fromkeys(r["method"] for r in rows):
    print(f"{meth:34s}", " ".join(f"{a['sisdri']:+5.1f}/{b['sisdri']:+5.1f}" for a, b in zip(*[[x for x in rows if x["method"] == meth and x["spk"] == s] for s in "AB"])))
