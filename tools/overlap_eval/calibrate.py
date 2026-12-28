"""Pick pyannote or SepFormer per mix from its calibration clip, and build SepFormer stems with hybrid_stems.
usage: calibrate.py work_dir"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

from slurpee.speakers import activities, drop_short_turns, hybrid_stems

W = Path(sys.argv[1])
SR, MIN_CLIP = 16000, 2.0
out = W / "calib_stems"
out.mkdir(exist_ok=True)
lp = butter(8, 3800, "low", fs=SR, output="sos")


def sisdr(est, ref):
    c = est @ ref / (ref @ ref)
    return 10 * np.log10(np.sum((c * ref) ** 2) / (np.sum((est - c * ref) ** 2) + 1e-20) + 1e-20)


def calib_score(ests, truths, mix, ov):
    """Best-permutation mean SI-SDR improvement below 3.8 kHz, inside the clip's overlap."""
    sl = slice(int(ov[0] * SR), int(ov[1] * SR))
    e = [sosfiltfilt(lp, x[: len(mix)])[sl] for x in ests]
    t = [sosfiltfilt(lp, x)[sl] for x in truths]
    m = sosfiltfilt(lp, mix)[sl]
    base = np.mean([sisdr(m, x) for x in t])
    return max(np.mean([sisdr(e[0], t[0]), sisdr(e[1], t[1])]), np.mean([sisdr(e[1], t[0]), sisdr(e[0], t[1])])) - base


choice = {}
for m in json.loads((W / "mixes" / "mixes.json").read_text()):
    name = m["name"]
    x = sf.read(W / "mixes" / f"{name}.wav")[0]
    ra = sf.read(W / "mixes" / f"{name}_a.wav")[0]
    turns = drop_short_turns(json.loads((W / "pyannote_noleak" / f"{name}.json").read_text())["turns"], 0.1)
    names = sorted({t["speaker"] for t in turns})
    pyan = {k: sf.read(W / "pyannote_noleak" / name / f"{k}.wav")[0] for k in names}
    # SepFormer whole-file tracks -> pyannote speakers, by correlation where each speaker talks alone
    sep8 = sf.read(W / "sepformer_full" / f"{name}.wav")[0]
    up = resample_poly(sep8, 2, 1, axis=0)[: len(x)]
    act = activities(turns, names, len(x), SR, 0.1)
    count = sum(act.values())
    k0, k1 = names
    solo0, solo1 = (act[k0] > 0) & (count == 1), (act[k1] > 0) & (count == 1)
    corr = lambda a, b, s: abs(a[s] @ b[s]) / (np.linalg.norm(a[s]) * np.linalg.norm(b[s]) + 1e-12)  # noqa: E731
    straight = corr(up[:, 0], pyan[k0], solo0) + corr(up[:, 1], pyan[k1], solo1)
    swapped = corr(up[:, 1], pyan[k0], solo0) + corr(up[:, 0], pyan[k1], solo1)
    j0 = 0 if straight >= swapped else 1
    sep = {k0: sep8[:, j0], k1: sep8[:, 1 - j0]}
    stems = {k: v[:, 0] for k, v in hybrid_stems(x[:, None], SR, sep, 8000, turns, entry_pad=1.0).items()}
    solo_a = slice(int(0.5 * SR), int(m["b"]["start"] * SR))
    ka = max(names, key=lambda k: abs(pyan[k][solo_a] @ ra[solo_a]) / (np.linalg.norm(pyan[k][solo_a]) + 1e-9))
    kb = next(k for k in names if k != ka)
    for spk, k in (("A", ka), ("B", kb)):
        sf.write(out / f"{name}_sepformer_{spk}.wav", stems[k], SR, subtype="FLOAT")
        sf.write(out / f"{name}_pyannote_{spk}.wav", sf.read(W / "entry_pad_guard2" / f"{name}_pad1_{spk}.wav")[0], SR, subtype="FLOAT")
    # calibration
    clip = sf.read(W / "calib" / f"{name}.wav")[0]
    truths = [sf.read(W / "calib" / f"{name}_{k}.wav")[0] for k in names]
    ov = json.loads((W / "calib" / f"{name}.json").read_text())["overlap"]
    if ov[1] - ov[0] < MIN_CLIP / 2:
        pick, sp, ss = "pyannote", float("nan"), float("nan")
    else:
        cp = [sf.read(W / "calib_pyannote" / name / f"{k}.wav")[0] for k in sorted(p.stem for p in (W / "calib_pyannote" / name).glob("*.wav"))]
        cp = (cp + [np.zeros(len(clip))] * 2)[:2]
        cs = resample_poly(sf.read(W / "calib_sepformer" / f"{name}.wav")[0], 2, 1, axis=0)
        sp, ss = calib_score(cp, truths, clip, ov), calib_score([cs[:, 0], cs[:, 1]], truths, clip, ov)
        pick = "sepformer" if ss > sp else "pyannote"
    choice[name] = pick
    for spk in "AB":
        sf.write(out / f"{name}_calibrated_{spk}.wav", sf.read(out / f"{name}_{pick}_{spk}.wav")[0], SR, subtype="FLOAT")
    print(f"{name} rt60={m['rt60']}: clip {len(clip) / SR:.1f} s, calibration SI-SDRi pyannote {sp:5.1f} sepformer {ss:5.1f} -> {pick}")
(out / "choice.json").write_text(json.dumps(choice, indent=1))
