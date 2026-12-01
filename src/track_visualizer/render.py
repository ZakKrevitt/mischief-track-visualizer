"""Everything that shells out to ffmpeg: preparing stills, free preview clips, the cut, the GIF."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from .beats import Window
from .plan import Segment

OUT_FPS = 30  # mischief clips are 16 fps; the cut runs at 30 so cuts land within 33 ms of the beat

# Free stand-in moves for --preview, so the cut can be checked before paying for clips.
# Each is a zoompan expression over the clip's frames (on = output frame number).
PREVIEW_MOVES = [
    "z='min(1+on*0.012,1.5)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'",  # push in
    "z='max(1.5-on*0.012,1)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'",  # pull back
    "z='1.25':x='(iw-iw/zoom)*on/48':y='ih/2-(ih/zoom/2)'",  # pan right
    "z='1.25':x='(iw-iw/zoom)*(1-on/48)':y='ih/2-(ih/zoom/2)'",  # pan left
    "z='1.25':x='iw/2-(iw/zoom/2)':y='(ih-ih/zoom)*(1-on/48)'",  # tilt up
]


def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise RuntimeError(f"{tool} is not installed. On macOS: brew install ffmpeg. On Ubuntu: apt install ffmpeg.")


def run(args: list[str]) -> None:
    res = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args],
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {res.stderr.strip()[-800:]}")


def probe_duration(path: Path) -> float:
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(json.loads(res.stdout)["format"]["duration"])


def count_frames(path: Path) -> int:
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    return int(json.loads(res.stdout)["streams"][0]["nb_read_frames"])


def prepare_still(photo: Path, out: Path) -> Path:
    """Scales and centre-crops a photo to 1280x720 JPEG, the shape mischief wants.
    mischief would centre-crop anyway; doing it here keeps uploads small and previews honest."""
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    run(["-i", str(photo), "-vf", "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720",
         "-frames:v", "1", "-q:v", "2", str(out)])
    return out


def preview_clip(still: Path, out: Path, seconds: int, move: int, size: tuple[int, int]) -> Path:
    """A free zoom-and-pan clip made locally, standing in for a mischief clip."""
    w, h = size
    frames = seconds * 16
    expr = PREVIEW_MOVES[move % len(PREVIEW_MOVES)]
    run(["-loop", "1", "-i", str(still),
         "-vf", f"scale={w * 2}:{h * 2}:force_original_aspect_ratio=increase,crop={w * 2}:{h * 2},zoompan={expr}:d={frames}:s={w}x{h}:fps=16,setsar=1",
         "-frames:v", str(frames), "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(out)])
    return out


def render_cut(segments: list[Segment], clips: list[Path], window: Window, track: Path, out: Path,
               size: tuple[int, int]) -> Path:
    """Trims each segment to an exact frame count and joins them over the track.

    Frame counts come from rounding each cut time to the output frame grid, so the
    edit never drifts off the beat however many segments there are.
    """
    w, h = size
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        parts: list[Path] = []
        for i, seg in enumerate(segments):
            frames = round(seg.end * OUT_FPS) - round(seg.start * OUT_FPS)
            if frames <= 0:
                continue
            part = Path(tmp) / f"part{i:04d}.mp4"
            run(["-ss", f"{seg.offset:.3f}", "-i", str(clips[seg.clip]),
                 "-vf", f"fps={OUT_FPS},scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1,"
                        "tpad=stop_mode=clone:stop_duration=10",
                 "-frames:v", str(frames), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                 "-pix_fmt", "yuv420p", "-r", str(OUT_FPS), str(part)])
            parts.append(part)
        listing = Path(tmp) / "parts.txt"
        listing.write_text("".join(f"file '{p}'\n" for p in parts))
        silent = Path(tmp) / "silent.mp4"
        run(["-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(silent)])
        length = window.length
        run(["-i", str(silent), "-ss", f"{window.start:.3f}", "-t", f"{length:.3f}", "-i", str(track),
             "-map", "0:v", "-map", "1:a",
             "-af", f"afade=t=in:d=0.02,afade=t=out:st={max(0.0, length - 0.3):.3f}:d=0.3",
             "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)])
    return out


def make_gif(video: Path, out: Path, width: int = 400, fps: int = 10, seconds: float | None = None) -> Path:
    """A README-sized GIF (no sound, so keep it short and punchy)."""
    trim = ["-t", f"{seconds:.2f}"] if seconds else []
    run([*trim, "-i", str(video), "-vf",
         f"fps={fps},scale={width}:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
         str(out)])
    return out
