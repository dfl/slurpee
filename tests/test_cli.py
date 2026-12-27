from slurpee.cli import parse


def test_bare_source_means_run_with_default_steps():
    a = parse(["https://youtu.be/lXJaRmZCmi4"])
    assert a.cmd == "run"
    assert a.src == "https://youtu.be/lXJaRmZCmi4"
    assert (a.transcribe, a.midi, a.analyze) == (True, True, True)
    assert (a.dereverb, a.deecho, a.separate) == (False, False, None)


def test_flags_toggle_steps():
    a = parse(["run", "song.mp3", "--no-transcribe", "--separate", "harp", "--dereverb", "--deecho"])
    assert a.transcribe is False
    assert a.separate == "harp"
    assert a.dereverb and a.deecho


def test_setup_lists_envs():
    a = parse(["setup", "music", "whisper"])
    assert a.cmd == "setup" and a.envs == ["music", "whisper"]
