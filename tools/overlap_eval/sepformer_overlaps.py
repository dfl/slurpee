"""Run speechbrain SepFormer (Libri2Mix, 8 kHz) on each detected overlap (+ context) of each mix.
Runs in slurpee's 'speakers' env. usage: sepformer_overlaps.py mixes_dir pyannote_dir out_dir"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from speechbrain.inference.separation import SepformerSeparation

mixes, pya, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
model = SepformerSeparation.from_hparams(source="speechbrain/sepformer-libri2mix", savedir=str(out / "model"))
PAD, CONTEXT = 0.1, 1.5

for m in json.loads((mixes / "mixes.json").read_text()):
    x, sr = sf.read(mixes / f"{m['name']}.wav", dtype="float32")
    turns = json.loads((pya / f"{m['name']}.json").read_text())["turns"]
    n = len(x)
    count = np.zeros(n)
    for spk in {t["speaker"] for t in turns}:
        act = np.zeros(n)
        for t in turns:
            if t["speaker"] == spk and t["end"] - t["start"] >= 0.1:
                act[max(0, int((t["start"] - PAD) * sr)) : int((t["end"] + PAD) * sr)] = 1
        count += act
    ov = np.flatnonzero(np.diff(np.concatenate([[0], (count > 1).astype(int), [0]])))
    est = np.zeros((n, 2), dtype=np.float32)
    for s, e in zip(ov[::2], ov[1::2]):
        a, b = max(0, s - int(CONTEXT * sr)), min(n, e + int(CONTEXT * sr))
        w = torchaudio.functional.resample(torch.from_numpy(x[a:b])[None], sr, 8000)
        with torch.no_grad():
            y = model.separate_batch(w)[0].cpu()
        y = torchaudio.functional.resample(y.T, 8000, sr).T.numpy()[: b - a]
        est[a : a + len(y)] = y
        print(f"{m['name']}: overlap {s / sr:.2f}-{e / sr:.2f} s, separated {a / sr:.2f}-{b / sr:.2f} s")
    sf.write(out / f"{m['name']}.wav", est, sr, subtype="FLOAT")
