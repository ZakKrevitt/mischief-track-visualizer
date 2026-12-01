"""The Lyria client's stream parsing and file naming, offline."""

from __future__ import annotations

import base64
import json
import wave
import io

import pytest

from track_visualizer.mischief import MischiefError
from track_visualizer.music import (
    PcmLengthError, check_pcm_length, decode_chunks, generate_track, parse_stream, to_audio_file, wrap_pcm,
)

MP3 = b"ID3\x04\x00" + b"\x00" * 64


def sse(*payloads):
    lines = [b": OPENROUTER PROCESSING\n"]
    for p in payloads:
        lines.append(f"data: {json.dumps(p)}\n".encode())
        lines.append(b"\n")
    lines.append(b"data: [DONE]\n")
    return lines


def test_stream_audio_chunks_are_joined_and_cost_read():
    b64 = base64.b64encode(MP3).decode()
    lines = sse(
        {"choices": [{"delta": {"content": "A dark 130 BPM track."}}]},
        {"choices": [{"delta": {"audio": {"data": b64[:20]}}}]},
        {"choices": [{"delta": {"audio": {"data": b64[20:]}}}]},
        {"choices": [], "usage": {"cost": 0.04}},
    )
    chunks, text, cost = parse_stream(lines)
    assert base64.b64decode("".join(chunks)) == MP3
    assert text == "A dark 130 BPM track."
    assert cost == 0.04


def test_non_streamed_body_is_accepted():
    body = json.dumps({"choices": [{"message": {"content": "", "audio": {"data": base64.b64encode(MP3).decode()}}}],
                       "usage": {"cost": 0.08}}).encode()
    chunks, _, cost = parse_stream([body])
    assert base64.b64decode("".join(chunks)) == MP3 and cost == 0.08


def test_error_in_stream_raises():
    with pytest.raises(MischiefError, match="quota"):
        parse_stream(sse({"error": {"message": "quota exceeded"}}))


def test_containers_are_named_from_bytes():
    assert to_audio_file(MP3)[1] == "mp3"
    assert to_audio_file(b"RIFF\x00\x00\x00\x00WAVEfmt ")[1] == "wav"
    assert to_audio_file(b"fLaC\x00")[1] == "flac"
    assert to_audio_file(b"OggS\x00")[1] == "ogg"


def test_headerless_audio_is_named_pcm_and_wraps_to_wav():
    assert to_audio_file(b"\x01\x00" * 4800)[1] == "pcm"
    with wave.open(io.BytesIO(wrap_pcm(b"\x01\x00" * 4800, 24000, 1))) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (24000, 1, 2)


def test_chunks_padded_one_by_one_decode_correctly():
    assert decode_chunks(["QQ==", "Qg=="]) == b"AB"
    whole = base64.b64encode(b"hello world").decode()
    assert decode_chunks([whole[:5], whole[5:]]) == b"hello world"  # split mid-quantum: joined first


def test_pcm_length_check_fails_loudly_and_keeps_the_audio():
    thirty_s_24k_mono = b"\x00\x00" * 24000 * 30
    check_pcm_length(thirty_s_24k_mono, 24000, 1, "clip")
    with pytest.raises(PcmLengthError) as err:
        check_pcm_length(thirty_s_24k_mono, 48000, 2, "clip")  # would be a 7.5 s, 4x-speed track
    assert "7.5 s" in str(err.value) and "24000 Hz x1: 30.0 s" in str(err.value)
    assert err.value.data == thirty_s_24k_mono


def test_generate_track_end_to_end_against_a_fake_stream(monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading

    pcm = b"\x00\x00" * 48000 * 2 * 30  # 30 s at 48 kHz stereo
    b64 = base64.b64encode(pcm).decode()
    seen = {}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for line in sse({"choices": [{"delta": {"audio": {"data": b64[:4000]}}}]},
                            {"choices": [{"delta": {"audio": {"data": b64[4000:]}}}]},
                            {"choices": [], "usage": {"cost": 0.04}}):
                self.wfile.write(line)

    server = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        track = generate_track("techno", api_key="k", base_url=f"http://127.0.0.1:{server.server_address[1]}",
                               audio_format="pcm16")
    finally:
        server.shutdown()
    assert seen["body"]["audio"] == {"format": "pcm16"} and seen["body"]["stream"] is True
    assert seen["body"]["model"] == "google/lyria-3-clip-preview"
    assert track.ext == "wav" and track.cost_usd == 0.04
    with wave.open(io.BytesIO(track.audio)) as w:
        assert abs(w.getnframes() / w.getframerate() - 30.0) < 0.01
