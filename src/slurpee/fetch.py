import shutil
import subprocess
import sys
from pathlib import Path

from slurpee.text import slugify


def ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def is_url(src):
    return src.startswith(("http://", "https://"))


def to_wav(src, dst):
    subprocess.run([ffmpeg(), "-loglevel", "error", "-y", "-i", str(src), "-vn", "-c:a", "pcm_s16le", str(dst)], check=True)
    return dst


def js_runtimes():
    """yt-dlp needs a JS runtime for YouTube challenges; the bundled deno lives next to our python."""
    bundled = Path(sys.executable).parent / "deno"
    if bundled.exists():
        return {"deno": {"path": str(bundled)}}
    for name in ("deno", "node", "bun"):
        if shutil.which(name):
            return {name: {"path": shutil.which(name)}}
    return {}


def _download(url, tmp):
    import yt_dlp

    opts = {
        "js_runtimes": js_runtimes(),
        "format": "bestaudio/best",
        "outtmpl": str(tmp / "%(title)s [%(id)s].%(ext)s"),
        "ffmpeg_location": ffmpeg(),
        "quiet": True,
        "noprogress": True,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        return Path(ydl.prepare_filename(info)), info


def fetch(src, out_root):
    """Get `src` (URL or file) into <out_root>/<slug>/source.wav. Returns (workdir, wav)."""
    out_root = Path(out_root)
    if is_url(src):
        tmp = out_root / ".download"
        tmp.mkdir(parents=True, exist_ok=True)
        path, info = _download(src, tmp)
        workdir = out_root / slugify(info.get("title") or path.stem)
    else:
        path, info = Path(src), None
        workdir = out_root / slugify(path.stem)
    workdir.mkdir(parents=True, exist_ok=True)
    wav = to_wav(path, workdir / "source.wav")
    if info:
        (workdir / "source.url").write_text(f"{info.get('webpage_url', src)}\n{info.get('title', '')}\n")
        shutil.rmtree(tmp, ignore_errors=True)
    return workdir, wav
