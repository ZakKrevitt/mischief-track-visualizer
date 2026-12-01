"""Make a backing track with Google's Lyria 3 on OpenRouter.

Lyria is a chat model with audio output, so it goes through /api/v1/chat/completions
with modalities ["text", "audio"]. OpenRouter streams audio output as server-sent events,
and its docs say streamed audio is pcm16 only, asked for with audio: {"format": "pcm16"}.
Each chunk carries base64 audio in choices[0].delta.audio.data. This module decodes the
chunks, names the container from its bytes, and wraps headerless PCM16 as WAV.

PCM has no header, so the sample rate and channel count are a guess (48 kHz stereo, from
Lyria's description). A wrong guess would give a half- or double-speed track and the wrong
BPM, so the length is checked against what the model makes (about 30 s for a clip) and a
mismatch fails loudly, with the raw audio kept.

  google/lyria-3-clip-preview   a 30 second clip, $0.04
  google/lyria-3-pro-preview    a full-length song, $0.08

The models list reports both prices as 0; the real prices are in the model
descriptions. Each call is paid and is never retried automatically.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from dataclasses import dataclass

from .mischief import OPENROUTER_BASE_URL, USER_AGENT, MischiefError


def not_sent(message: str) -> MischiefError:
    """An error raised before any request left this machine: free, and not a paid call to log."""
    err = MischiefError(message)
    err.sent = False
    return err

MUSIC_MODELS = {
    "clip": "google/lyria-3-clip-preview",
    "pro": "google/lyria-3-pro-preview",
}
MUSIC_PRICE_USD = {"clip": 0.04, "pro": 0.08}


@dataclass
class Track:
    audio: bytes
    ext: str  # mp3, wav, flac, ogg or m4a
    text: str  # any text the model sent alongside the audio (Lyria may describe the track)
    cost_usd: float | None
    estimated_cost_usd: float
    wall_time_s: float
    model: str


def generate_track(prompt: str, size: str = "clip", seed: int | None = None, api_key: str | None = None,
                   base_url: str = OPENROUTER_BASE_URL, audio_format: str | None = None,
                   pcm_rate: int = 48_000, pcm_channels: int = 2) -> Track:
    if size not in MUSIC_MODELS:
        raise not_sent(f"size must be one of {', '.join(MUSIC_MODELS)}, got {size}.")
    if not prompt.strip():
        raise not_sent("A music prompt is required.")
    key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise not_sent("OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key.")
    body: dict = {
        "model": MUSIC_MODELS[size],
        "messages": [{"role": "user", "content": prompt}],
        "modalities": ["text", "audio"],
        "stream": True,
        "usage": {"include": True},
    }
    if seed is not None:
        body["seed"] = seed
    if audio_format:
        body["audio"] = {"format": audio_format}
    req = urllib.request.Request(
        urllib.parse.urljoin(base_url, "/api/v1/chat/completions"),
        data=json.dumps(body).encode(),
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
            "X-Title": USER_AGENT,
        },
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=600) as res:
            chunks, text, cost = parse_stream(res)
    except urllib.error.HTTPError as err:
        raw = err.read().decode(errors="replace")
        raise MischiefError(f"OpenRouter {err.code} on music request: {raw[:500]}", status=err.code, body=raw) from None
    if not chunks:
        # Seen on 2026-12-01: a stream with only the text "<instrumental>" and no audio. It may
        # still be billed, so the error carries the cost (if sent) and what the stream held.
        raise NoAudioError(f"The music model sent no audio, only the text {text[:200]!r}." if text
                           else "The music model sent no audio and no text.", text=text, cost_usd=cost,
                           shapes=_shapes)
    raw = decode_chunks(chunks)
    audio, ext = to_audio_file(raw)
    if ext == "pcm":
        audio, ext = wrap_pcm(raw, pcm_rate, pcm_channels), "wav"
        check_pcm_length(raw, pcm_rate, pcm_channels, size)
    return Track(audio=audio, ext=ext, text=text, cost_usd=cost, estimated_cost_usd=MUSIC_PRICE_USD[size],
                 wall_time_s=time.monotonic() - started, model=MUSIC_MODELS[size])


_shapes: list[str] = []


def parse_stream(lines) -> tuple[list[str], str, float | None]:
    """Reads an SSE response. Returns base64 audio chunks, the text, and usage.cost if sent.

    Also accepts a plain (non-streamed) JSON body, in case a provider ignores stream.
    """
    chunks: list[str] = []
    text: list[str] = []
    cost: float | None = None
    raw_lines = list(lines)
    if raw_lines and _decode(raw_lines[0]).lstrip().startswith("{"):
        payloads = [json.loads(b"".join(raw_lines))]
    else:
        payloads = []
        for raw in raw_lines:
            line = _decode(raw).strip()
            if not line.startswith("data:"):
                continue  # comments such as ": OPENROUTER PROCESSING"
            data = line[5:].strip()
            if data == "[DONE]":
                break
            payloads.append(json.loads(data))
    _shapes.clear()
    for payload in payloads:
        _shapes.append(_shape(payload))
        if "error" in payload:
            raise MischiefError(f"Music generation failed: {payload['error'].get('message', payload['error'])}")
        for choice in payload.get("choices") or []:
            part = choice.get("delta") or choice.get("message") or {}
            audio = part.get("audio")
            if isinstance(audio, dict) and audio.get("data"):
                chunks.append(audio["data"])
            elif isinstance(audio, str):
                chunks.append(audio)
            content = part.get("content")
            if isinstance(content, str):
                text.append(content)
            elif isinstance(content, list):  # content parts: some providers put audio here
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    if isinstance(item.get("text"), str):
                        text.append(item["text"])
                    for key in ("audio", "output_audio", "input_audio"):
                        inner = item.get(key)
                        if isinstance(inner, dict) and inner.get("data"):
                            chunks.append(inner["data"])
        usage = payload.get("usage") or {}
        if isinstance(usage.get("cost"), (int, float)):
            cost = float(usage["cost"])
    return chunks, "".join(text).strip(), cost


def decode_chunks(chunks: list[str]) -> bytes:
    """Decodes streamed base64 audio. Chunks padded one by one must be decoded one by one:
    joining "QQ==" and "Qg==" first would silently corrupt the audio."""
    if all(len(c) % 4 == 0 for c in chunks):
        return b"".join(base64.b64decode(c) for c in chunks)
    return base64.b64decode("".join(chunks))


def to_audio_file(data: bytes) -> tuple[bytes, str]:
    """Names the container from its magic bytes. Returns ext "pcm" for headerless audio."""
    if data[:3] == b"ID3" or (len(data) > 1 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0):
        return data, "mp3"
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return data, "wav"
    if data[:4] == b"fLaC":
        return data, "flac"
    if data[:4] == b"OggS":
        return data, "ogg"
    if data[4:8] == b"ftyp":
        return data, "m4a"
    return data, "pcm"


def wrap_pcm(data: bytes, sample_rate: int = 48_000, channels: int = 2) -> bytes:
    """Wraps headerless PCM16 as WAV. The rate and channels cannot be read from the bytes."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(data)
    return buf.getvalue()


EXPECTED_SECONDS = {"clip": (20.0, 40.0), "pro": (60.0, 400.0)}
COMMON_PCM = [(48_000, 2), (44_100, 2), (24_000, 1), (24_000, 2), (48_000, 1)]


def check_pcm_length(data: bytes, rate: int, channels: int, size: str) -> None:
    """A wrong rate or channel count would make a half- or double-speed track, and the
    cutter would then find the wrong BPM with no error. Fail loudly instead."""
    lo, hi = EXPECTED_SECONDS[size]
    seconds = len(data) / (2 * rate * channels)
    if lo <= seconds <= hi:
        return
    options = ", ".join(f"{r} Hz x{c}: {len(data) / (2 * r * c):.1f} s" for r, c in COMMON_PCM)
    raise PcmLengthError(
        f"The headerless audio is {seconds:.1f} s as {rate} Hz x{channels}, outside the expected {lo:.0f} to {hi:.0f} s. "
        f"Other readings: {options}.", data)


class NoAudioError(MischiefError):
    """A reply with no audio in it. Carries the text, the reported cost (None if not sent) and
    the shape of each stream event (keys only, no data), so the cause can be found later."""

    def __init__(self, message: str, text: str = "", cost_usd: float | None = None, shapes: list[str] | None = None):
        super().__init__(message)
        self.text = text
        self.cost_usd = cost_usd
        self.shapes = list(shapes or [])


def _shape(value, depth: int = 0) -> str:
    """The keys of a stream event, nested, with values left out: safe to save and share."""
    if depth > 5:
        return "..."
    if isinstance(value, dict):
        return "{" + ",".join(f"{k}:{_shape(v, depth + 1)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + (_shape(value[0], depth + 1) if value else "") + "]"
    return type(value).__name__


class PcmLengthError(MischiefError):
    """Carries the raw bytes, so a paid track is never thrown away."""

    def __init__(self, message: str, data: bytes):
        super().__init__(message)
        self.data = data


def _decode(raw: bytes | str) -> str:
    return raw.decode(errors="replace") if isinstance(raw, bytes) else raw
