"""Transcribe each stem once (cached) and print the word-level differences to the LibriSpeech text.
Runs in slurpee's 'whisper' env. usage: wer_detail.py mixes_dir stems_dir method_slug [--no-vad]"""
import difflib
import json
import re
import sys
from pathlib import Path

mixes, stems, slug = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
vad = "--no-vad" not in sys.argv
cache = stems / f"transcripts_{slug}{'' if vad else '_novad'}.json"
meta = json.loads((mixes / "mixes.json").read_text())
if cache.exists():
    hyps = json.loads(cache.read_text())
else:
    from faster_whisper import WhisperModel

    model = WhisperModel("large-v3-turbo", device="auto", compute_type="int8")
    hyps = {}
    for m in meta:
        for spk in "AB":
            segs, _ = model.transcribe(str(stems / f"{m['name']}_{slug}_{spk}.wav"), language="en", vad_filter=vad,
                                       condition_on_previous_text=False, beam_size=5)
            hyps[f"{m['name']}_{spk}"] = " ".join(s.text for s in segs)
    cache.write_text(json.dumps(hyps, indent=1))


def words(t):
    return re.sub(r"[^a-z0-9' ]", " ", t.lower()).split()


total = errs = 0
for m in meta:
    for spk in "AB":
        ref, hyp = words(m[spk.lower()]["text"]), words(hyps[f"{m['name']}_{spk}"])
        ops = [o for o in difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes() if o[0] != "equal"]
        e = sum(max(i2 - i1, j2 - j1) for _, i1, i2, j1, j2 in ops)
        total, errs = total + len(ref), errs + e
        diffs = "; ".join(f"{' '.join(ref[i1:i2]) or '-'} -> {' '.join(hyp[j1:j2]) or '-'}" for _, i1, i2, j1, j2 in ops)
        print(f"{m['name']}{spk} ({len(ref)} words, {e} err): {diffs}")
print(f"total {errs}/{total} = {100 * errs / total:.1f}%")
