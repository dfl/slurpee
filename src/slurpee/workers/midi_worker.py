"""Runs in the 'music' env. usage: midi_worker.py in.wav out_dir min_velocity min_dur"""
import contextlib
import io
import sys
from pathlib import Path

import pretty_midi
from basic_pitch.inference import predict

src, out_dir, min_vel, min_dur = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
out_dir.mkdir(parents=True, exist_ok=True)
with contextlib.redirect_stdout(io.StringIO()):
    _, pm, events = predict(src)
pm.write(str(out_dir / "raw.mid"))
with open(out_dir / "notes.csv", "w") as f:
    f.write("start,end,pitch,velocity\n")
    for start, end, pitch, amp, _ in events:
        f.write(f"{start:.3f},{end:.3f},{pitch},{int(round(127 * amp))}\n")
clean = pretty_midi.PrettyMIDI()
inst = pretty_midi.Instrument(program=0, name="basic-pitch clean")
for i in pm.instruments:
    inst.notes += [n for n in i.notes if n.velocity >= min_vel and n.end - n.start >= min_dur]
clean.instruments.append(inst)
clean.write(str(out_dir / "clean.mid"))
print(f"midi: {sum(len(i.notes) for i in pm.instruments)} raw notes, {len(inst.notes)} after filter", file=sys.stderr)
