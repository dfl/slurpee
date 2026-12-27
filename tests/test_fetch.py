import numpy as np
import soundfile as sf

from slurpee.fetch import fetch, is_url


def test_is_url():
    assert is_url("https://www.youtube.com/watch?v=lXJaRmZCmi4")
    assert not is_url("song.mp3")


def test_fetch_local_file_converts_to_wav(tmp_path):
    src = tmp_path / "My Song [lXJaRmZCmi4].flac"
    sf.write(src, np.zeros((8000, 2)), 8000)
    workdir, wav = fetch(str(src), tmp_path / "out")
    assert workdir == tmp_path / "out" / "my-song"
    data, sr = sf.read(wav)
    assert sr == 8000 and data.shape == (8000, 2)
