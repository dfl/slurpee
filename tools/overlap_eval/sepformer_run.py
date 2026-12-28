"""SepFormer (Libri2Mix, 8 kHz) on whole files; writes 2-channel 8 kHz output per input.
Runs in slurpee's 'speakers' env. usage: sepformer_run.py out_dir in.wav [in.wav ...]"""
import sys
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from speechbrain.inference.separation import SepformerSeparation

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
model = SepformerSeparation.from_hparams(source="speechbrain/sepformer-libri2mix", savedir=str(out / "model"))
for f in map(Path, sys.argv[2:]):
    x, sr = sf.read(f, dtype="float32")
    w = torchaudio.functional.resample(torch.from_numpy(x)[None], sr, 8000)
    with torch.no_grad():
        y = model.separate_batch(w)[0].cpu().numpy()
    sf.write(out / f.name, y, 8000, subtype="FLOAT")
    print(f.name, y.shape, flush=True)
