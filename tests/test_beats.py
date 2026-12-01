"""Beat tracking on synthetic techno, and the window and tempo arithmetic."""

from __future__ import annotations

import numpy as np
import pytest

from track_visualizer.beats import Analysis, analyze, choose_window, downbeat_phase, fold_tempo
from conftest import techno


@pytest.mark.parametrize("bpm", [124.0, 128.0, 140.0])
def test_detects_techno_tempo(tmp_path, bpm):
    a = analyze(str(techno(tmp_path / "t.wav", bpm=bpm, seconds=30.0)))
    assert abs(a.bpm - bpm) < 2.0
    period = np.median(np.diff(a.beats))
    assert abs(period - 60.0 / bpm) < 0.02


def test_beats_line_up_with_the_kicks(tmp_path):
    a = analyze(str(techno(tmp_path / "t.wav", bpm=128.0, seconds=30.0, offset=0.2)))
    period = 60.0 / 128.0
    errors = [abs(((t - 0.2) / period - round((t - 0.2) / period)) * period) for t in a.beats[4:-4]]
    assert max(errors) < 0.035  # within one 30 fps frame


def test_window_skips_the_quiet_intro(techno_track):
    a = analyze(str(techno_track))
    w = choose_window(a, target_s=20.0)
    assert w.start >= 11.0  # the kick is quiet until 12 s
    assert 18.0 <= w.length <= 20.0
    assert len(w.beats) % 4 == 0


def test_window_respects_start_and_short_tracks():
    beats = [i * 0.5 for i in range(40)]  # 120 BPM, 20 s
    a = Analysis(bpm=120, beats=beats, strength=[1.0] * 40, downbeat_phase=0, duration=20.0)
    w = choose_window(a, target_s=30.0)  # longer than the track: shrinks to whole bars that fit
    assert w.length <= 20.0 and len(w.beats) % 4 == 0
    w2 = choose_window(a, target_s=8.0, start_s=6.1)
    assert w2.start == 6.0 and w2.length == 8.0


def test_fold_tempo_doubles_and_halves():
    beats = [i * 1.0 for i in range(10)]  # 60 BPM
    b2, s2, bpm = fold_tempo(beats, [1.0] * 10, 60.0)
    assert bpm == 120.0 and len(b2) == 19 and b2[1] == 0.5
    fast = [i * 0.25 for i in range(20)]  # 240 BPM
    b3, _, bpm3 = fold_tempo(fast, [1.0] * 20, 240.0)
    assert bpm3 == 120.0 and b3[1] == 0.5


def test_downbeat_is_the_loudest_phase():
    strength = [0.2, 0.3, 1.0, 0.3] * 4
    assert downbeat_phase(strength) == 2
