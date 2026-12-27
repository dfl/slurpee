from slurpee.text import collapse_repeats, slugify


def seg(t, s=0.0, e=1.0):
    return {"start": s, "end": e, "text": t}


def test_collapse_repeats_drops_hallucinated_loops():
    segs = [seg("Hello."), seg("And you're using the harmonics.")] + [seg(" and you're using the harmonics") for _ in range(50)] + [seg("Bye.")]
    out = collapse_repeats(segs, keep=2)
    texts = [s["text"] for s in out]
    assert texts[0] == "Hello."
    assert texts[-1] == "Bye."
    assert len(out) == 4


def test_slugify_strips_youtube_id_and_punctuation():
    assert slugify("The Magic Mixolydian Mode [lXJaRmZCmi4]") == "the-magic-mixolydian-mode"
