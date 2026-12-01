"""Shared fixtures. Nothing here touches the network or needs a key."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

SR = 22050


def techno(path: Path, bpm: float = 128.0, seconds: float = 40.0, quiet_until: float = 0.0, offset: float = 0.0) -> Path:
    """A synthetic four-on-the-floor loop: a kick on every beat, a hat on every off-beat.
    Before quiet_until the kick is at a quarter volume, so there is an obvious drop."""
    n = int(seconds * SR)
    y = np.zeros(n)
    t = np.arange(int(0.25 * SR)) / SR
    kick = np.sin(2 * np.pi * (50 + 120 * np.exp(-t * 30)) * t) * np.exp(-t * 18)
    rng = np.random.default_rng(1)
    hat = rng.standard_normal(int(0.04 * SR)) * np.exp(-np.arange(int(0.04 * SR)) / SR * 120) * 0.25
    period = 60.0 / bpm
    beat = offset
    while beat < seconds:
        i = int(beat * SR)
        gain = 0.25 if beat < quiet_until else 1.0
        y[i:i + len(kick)] += kick[: max(0, min(len(kick), n - i))] * gain
        j = int((beat + period / 2) * SR)
        if j < n:
            y[j:j + len(hat)] += hat[: max(0, min(len(hat), n - j))]
        beat += period
    pcm = (np.clip(y, -1, 1) * 32000).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return path


@pytest.fixture
def techno_track(tmp_path):
    return techno(tmp_path / "track.wav", bpm=128.0, seconds=40.0, quiet_until=12.0)


needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


@pytest.fixture
def photos(tmp_path):
    """Three small test-pattern photos, one of them portrait, made with ffmpeg."""
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    folder = tmp_path / "photos"
    folder.mkdir()
    for name, src, size in [("a.png", "testsrc2", "640x360"), ("b.jpg", "smptebars", "640x360"), ("c.png", "rgbtestsrc", "360x640")]:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"{src}=size={size}",
                        "-frames:v", "1", str(folder / name)], check=True)
    return folder
