"""Find the beat grid of a track and pick the window to cut to.

librosa does the tracking. Everything after that is plain arithmetic on beat times,
so it is easy to test and to change.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Techno sits around 120 to 150 BPM. Trackers often lock to half or double the tempo;
# fold the result into this range so cuts land on the beat a listener hears.
BPM_RANGE = (90.0, 180.0)


@dataclass
class Analysis:
    bpm: float
    beats: list[float]  # beat times in seconds
    strength: list[float]  # onset strength at each beat, 0 to 1
    downbeat_phase: int  # index of the first beat that starts a bar (4/4 assumed)
    duration: float  # track length in seconds


@dataclass
class Window:
    start: float
    end: float
    beats: list[float]  # beat times inside the window, absolute, first one == start
    strength: list[float]

    @property
    def length(self) -> float:
        return self.end - self.start


def analyze(path: str, bpm_hint: float | None = None) -> Analysis:
    import librosa  # imported here so the rest of the kit loads fast

    y, sr = librosa.load(path, sr=22050, mono=True)
    hop = 256  # about 12 ms per analysis frame
    # Track the kick: onsets below 250 Hz. On the full spectrum, hi-hats on the
    # off-beat can pull the grid half a beat late.
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, fmax=250, n_mels=32)
    frames = _track(librosa, onset, sr, hop, bpm_hint)
    if len(frames) < 8:  # no kick to speak of: fall back to the full spectrum
        onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
        frames = _track(librosa, onset, sr, hop, bpm_hint)
    times = librosa.frames_to_time(frames, sr=sr, hop_length=hop).tolist()
    # Loudness at each beat picks the window and the faster-cut bars.
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    loud = rms[np.clip(frames, 0, len(rms) - 1)].tolist() if len(frames) else []
    hits = onset[np.clip(frames, 0, len(onset) - 1)].tolist() if len(frames) else []
    phase = downbeat_phase(hits)
    beats, loud, bpm = fold_tempo(times, loud, tempo_from_beats(times))
    return Analysis(
        bpm=round(bpm, 2),
        beats=beats,
        strength=normalize(loud),
        downbeat_phase=phase if len(beats) == len(times) else 0,
        duration=float(len(y) / sr),
    )


def _track(librosa, onset, sr, hop, bpm_hint):
    _, frames = librosa.beat.beat_track(onset_envelope=onset, sr=sr, hop_length=hop,
                                        start_bpm=bpm_hint or 128.0, units="frames")
    return np.asarray(frames, dtype=int)


def tempo_from_beats(beats: list[float]) -> float:
    """BPM from a straight-line fit through the beat times. More precise than the tracker's
    own tempo or any single gap, which are rounded to its analysis frames."""
    if len(beats) < 2:
        return 0.0
    slope = float(np.polyfit(np.arange(len(beats)), np.asarray(beats), 1)[0])
    return 60.0 / slope


def fold_tempo(beats: list[float], strength: list[float], bpm: float,
               bpm_range: tuple[float, float] = BPM_RANGE) -> tuple[list[float], list[float], float]:
    """Doubles or halves the grid until the tempo is inside bpm_range."""
    lo, hi = bpm_range
    while bpm < lo and len(beats) >= 2:
        doubled, s2 = [], []
        for i, t in enumerate(beats):
            doubled.append(t)
            s2.append(strength[i])
            if i + 1 < len(beats):
                doubled.append((t + beats[i + 1]) / 2)
                s2.append(min(strength[i], strength[i + 1]) * 0.5)
        beats, strength, bpm = doubled, s2, bpm * 2
    while bpm > hi and len(beats) >= 4:
        beats, strength, bpm = beats[::2], strength[::2], bpm / 2
    return beats, strength, bpm


def normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    arr = np.asarray(values, dtype=float)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-9:
        return [1.0] * len(values)
    return ((arr - lo) / (hi - lo)).round(4).tolist()


def downbeat_phase(strength: list[float], beats_per_bar: int = 4) -> int:
    """Guesses which beat starts a bar: the phase whose beats are loudest on average.
    A rough rule, but in four-on-the-floor music the one is usually the strongest hit."""
    if len(strength) < beats_per_bar * 2:
        return 0
    arr = np.asarray(strength, dtype=float)
    means = [arr[p::beats_per_bar].mean() for p in range(beats_per_bar)]
    return int(np.argmax(means))


def choose_window(a: Analysis, target_s: float = 30.0, start_s: float | None = None,
                  beats_per_bar: int = 4) -> Window:
    """Picks whole bars that fit in target_s. With no start_s, takes the loudest stretch,
    so a quiet intro is skipped. The window starts and ends on a beat."""
    beats = a.beats
    if len(beats) < 2:
        raise ValueError("Found fewer than two beats; is this a music track?")
    period = float(np.median(np.diff(beats)))
    bars = max(1, int(target_s // (period * beats_per_bar)))
    span = bars * beats_per_bar  # beats in the window

    starts = list(range(a.downbeat_phase, len(beats), beats_per_bar)) or [0]
    valid = [i for i in starts if i + span < len(beats)]
    while not valid and span > beats_per_bar:
        span -= beats_per_bar  # track shorter than the target: shrink by a bar
        valid = [i for i in starts if i + span < len(beats)]
    if not valid:
        valid, span = [0], len(beats) - 1

    if start_s is not None:
        first = min(valid, key=lambda i: abs(beats[i] - start_s))
    else:
        strength = np.asarray(a.strength or [1.0] * len(beats))
        first = max(valid, key=lambda i: (float(strength[i:i + span].mean()), -i))
    last = first + span
    return Window(start=beats[first], end=beats[last], beats=beats[first:last],
                  strength=list(a.strength[first:last]) if a.strength else [1.0] * span)
