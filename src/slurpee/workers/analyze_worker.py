"""Runs in the 'music' env. usage: analyze_worker.py in.wav out.json [notes.csv]"""
import json
import sys

import librosa
import numpy as np

NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MODES = ["Ionian (major)", "Dorian", "Phrygian", "Lydian", "Mixolydian", "Aeolian (minor)", "Locrian"]
MAJOR = [0, 2, 4, 5, 7, 9, 11]


def mode_guess(pc, bass):
    """Pick the 7-note white-key-style collection that best fits pc, then the tonic by pc+bass weight."""
    scores = [(np.dot(pc, np.isin(np.arange(12), [(r + i) % 12 for i in MAJOR])), r) for r in range(12)]
    _, parent = max(scores)
    members = [(parent + i) % 12 for i in MAJOR]
    tonic = max(members, key=lambda p: pc[p] + bass[p])
    mode = MODES[members.index(tonic)]
    outside = float(sum(pc[p] for p in range(12) if p not in members) / pc.sum())
    return {"tonic": NAMES[tonic], "mode": mode, "parent_major": NAMES[parent], "out_of_scale_weight": round(outside, 3)}


src, out = sys.argv[1], sys.argv[2]
y, sr = librosa.load(src, sr=22050, mono=True)
tuning = float(librosa.estimate_tuning(y=y, sr=sr))
hop = 2048
chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop, tuning=tuning)
low = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop, tuning=tuning, fmin=librosa.note_to_hz("C1"), n_octaves=3)
pc, bass = chroma.mean(1), low.mean(1)
pc_n, bass_n = pc / pc.max(), bass / bass.max()

if len(sys.argv) > 3:
    notes = np.genfromtxt(sys.argv[3], delimiter=",", names=True)
    pc_midi, bass_midi = np.zeros(12), np.zeros(12)
    for n in np.atleast_1d(notes):
        if "is_drum" in notes.dtype.names and n["is_drum"]:
            continue
        w = (n["end"] - n["start"]) * n["velocity"]
        pc_midi[int(n["pitch"]) % 12] += w
        if n["pitch"] < 60:
            bass_midi[int(n["pitch"]) % 12] += n["end"] - n["start"]
    if pc_midi.sum() > 0:
        pc_n = pc_midi / pc_midi.max()
        bass_n = bass_midi / max(bass_midi.max(), 1e-9)

tempo = float(np.atleast_1d(librosa.beat.beat_track(y=y, sr=sr)[0])[0])
step = 30
sections = []
for s in range(0, int(len(y) / sr), step):
    p = chroma[:, int(s * sr / hop) : int((s + step) * sr / hop)].mean(1)
    sections.append({"start": s, "top": [NAMES[i] for i in np.argsort(-p)[:7]]})

result = {
    "duration_s": round(len(y) / sr, 2),
    "tuning_cents": round(100 * tuning, 1),
    "a4_hz": round(440 * 2 ** (tuning / 12), 2),
    "tempo_bpm": round(tempo, 1),
    "pitch_classes": {NAMES[i]: round(float(pc_n[i]), 3) for i in np.argsort(-pc_n)},
    "bass": {NAMES[i]: round(float(bass_n[i]), 3) for i in np.argsort(-bass_n)[:5]},
    "key": mode_guess(pc_n, bass_n),
    "sections_30s": sections,
}
json.dump(result, open(out, "w"), indent=1)
print(json.dumps(result["key"]), file=sys.stderr)
