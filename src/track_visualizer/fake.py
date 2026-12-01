"""A fake OpenRouter on localhost, for --mock and the tests. Nothing it does is billed.

It answers the four kinds of call the kit makes, with real files so the free pipeline is
the same code path as the paid one:
  chat   director replies (a music prompt, or a visual plan with the asked number of scenes)
  music  a Lyria-shaped SSE stream carrying a synthetic four-on-the-floor WAV
  image  a 1280x720 gradient PNG made with ffmpeg
  video  the async video API; the clip is a local zoom over the submitted still

Failures can be injected per kind: FakeOpenRouter(fail={"video": [503, 503]}) answers the
first two video submits with 503. {"music": ["no-audio"]} sends Lyria's text-only reply.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import subprocess
import tempfile
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from . import render
from .mischief import ClientOptions

REAL_COSTS = {"chat": 0.0004, "music": 0.04, "image": 0.138, "video": 0.015}
NO_COSTS = {k: 0.0 for k in REAL_COSTS}
SR = 22050


def techno_wav(bpm: float = 124.0, seconds: float = 30.0, quiet_until: float = 6.0) -> bytes:
    """A four-on-the-floor loop: a kick on every beat, a hat on every off-beat, quieter intro."""
    n = int(seconds * SR)
    y = np.zeros(n)
    t = np.arange(int(0.25 * SR)) / SR
    kick = np.sin(2 * np.pi * (50 + 120 * np.exp(-t * 30)) * t) * np.exp(-t * 18)
    rng = np.random.default_rng(1)
    hat = rng.standard_normal(int(0.04 * SR)) * np.exp(-np.arange(int(0.04 * SR)) / SR * 120) * 0.25
    period = 60.0 / bpm
    beat = 0.0
    while beat < seconds:
        i = int(beat * SR)
        gain = 0.3 if beat < quiet_until else 1.0
        y[i:i + len(kick)] += kick[: max(0, min(len(kick), n - i))] * gain
        j = int((beat + period / 2) * SR)
        if j < n:
            y[j:j + len(hat)] += hat[: max(0, min(len(hat), n - j))]
        beat += period
    pcm = (np.clip(y, -1, 1) * 32000).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def music_reply(user: str) -> dict:
    return {"prompt": "A driving 124 BPM synthwave instrumental: a punchy kick on every beat from the first bar, "
                      "arpeggiated analog synths, a deep rolling bass and bright claps. No vocals.", "bpm": 124}


SUBJECTS = [
    "a lone astronaut rising out of a glowing crater",
    "a giant jellyfish drifting through a ring of planets",
    "a robot hand opening to release a swarm of light",
    "a winged figure ascending through a column of stars",
    "a cosmic whale breaching a sea of nebula",
    "a crystal eye opening at the centre of a galaxy",
]


def plan_reply(system: str) -> dict:
    found = re.search(r"exactly (\d+) scenes", system)
    count = int(found.group(1)) if found else 5
    scenes = [{"scene": SUBJECTS[i % len(SUBJECTS)],
               "motions": [f"Slow push in while the subject glows, take {i}", "Stars streak past as the camera rises",
                           "Gentle orbit to the right with halftone shimmer"]} for i in range(count)]
    reply: dict = {"title": "Neon ascent", "scenes": scenes}
    if "shared style line" in system:
        reply["style"] = "Flat neon poster illustration, ink lines, halftone grain, magenta and cobalt on black."
    return reply


class FakeOpenRouter:
    def __init__(self, fail: dict[str, list] | None = None, costs: dict[str, float] | None = None,
                 chat=None, music_bpm: float = 124.0):
        self.fail = {k: list(v) for k, v in (fail or {}).items()}
        self.costs = dict(REAL_COSTS if costs is None else costs)
        self.chat = chat  # optional fn(system, user) -> dict or str, replacing the director replies
        self.music_bpm = music_bpm
        self.calls: list[dict] = []
        self.jobs: dict[str, dict] = {}
        self._clips: dict[str, bytes] = {}
        self._lock = threading.Lock()
        self._tmp = tempfile.TemporaryDirectory(prefix="fake-openrouter-")
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype="application/json"):
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _authorized(self):
                if not (self.headers.get("Authorization") or "").startswith("Bearer "):
                    self._send(401, {"error": {"message": "No auth credentials found"}})
                    return False
                return True

            def do_POST(self):
                if not self._authorized():
                    return
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path.startswith("/api/v1/videos"):
                    kind = "video"
                elif "lyria" in body.get("model", ""):
                    kind = "music"
                elif "image" in (body.get("modalities") or []):
                    kind = "image"
                else:
                    kind = "chat"
                with fake._lock:
                    fake.calls.append({"kind": kind, "body": body})
                    queue = fake.fail.get(kind)
                    status = queue.pop(0) if queue else 200
                if status == "no-audio":  # Lyria's text-only reply, seen on 2026-12-01
                    return fake._music_text_only(self)
                if status != 200:
                    return self._send(status, {"error": {"message": f"fake {status}"}})
                getattr(fake, f"_{kind}")(self, body)

            def do_GET(self):
                if not self._authorized():
                    return
                m = re.match(r"/api/v1/videos/(gen-\d+)(/content)?", self.path)
                if not m or m.group(1) not in fake.jobs:
                    return self._send(404, {"error": {"message": "not found"}})
                job = fake.jobs[m.group(1)]
                if m.group(2):
                    return self._send(200, fake._clip(job), "video/mp4")
                done = {"id": job["id"], "polling_url": job["polling_url"], "status": "completed",
                        "unsigned_urls": [f"{fake.base}/api/v1/videos/{job['id']}/content?index=0"],
                        "usage": {"cost": fake.costs["video"]}}
                self._send(200, done)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    # What the kit sees

    def opts(self) -> ClientOptions:
        return ClientOptions(api_key="test-key", base_url=self.base, poll_interval_s=0.001)

    def count(self, kind: str) -> int:
        return sum(1 for c in self.calls if c["kind"] == kind)

    def close(self) -> None:
        self.server.shutdown()
        self._tmp.cleanup()

    # Answers

    def _chat(self, h, body):
        system = body["messages"][0]["content"]
        user = body["messages"][-1]["content"]
        if self.chat:
            reply = self.chat(system, user)
        elif "music model" in system:
            reply = music_reply(user)
        else:
            reply = plan_reply(system)
        text = reply if isinstance(reply, str) else json.dumps(reply)
        h._send(200, {"choices": [{"message": {"content": text}}],
                      "usage": {"prompt_tokens": 400, "completion_tokens": 300, "cost": self.costs["chat"]}})

    def _music(self, h, body):
        bpm = self.music_bpm
        found = re.search(r"(\d{2,3})\s*BPM", body["messages"][-1]["content"])
        if found:
            bpm = float(found.group(1))
        audio = techno_wav(bpm)
        step = 3 * 4096  # whole base64 quanta per chunk, so each chunk is padded on its own
        lines = [b": OPENROUTER PROCESSING\n\n"]
        for i in range(0, len(audio), step):
            chunk = base64.b64encode(audio[i:i + step]).decode()
            lines.append(f"data: {json.dumps({'choices': [{'delta': {'audio': {'data': chunk}}}]})}\n\n".encode())
        lines.append(f"data: {json.dumps({'choices': [], 'usage': {'cost': self.costs['music']}})}\n\n".encode())
        lines.append(b"data: [DONE]\n\n")
        h._send(200, b"".join(lines), "text/event-stream")

    def _music_text_only(self, h):
        lines = [b": OPENROUTER PROCESSING\n\n",
                 f"data: {json.dumps({'choices': [{'delta': {'content': '<instrumental>'}}]})}\n\n".encode(),
                 f"data: {json.dumps({'choices': [], 'usage': {'cost': self.costs['music']}})}\n\n".encode(),
                 b"data: [DONE]\n\n"]
        h._send(200, b"".join(lines), "text/event-stream")

    def _image(self, h, body):
        prompt = json.dumps(body["messages"])
        seed = int(hashlib.sha256(prompt.encode()).hexdigest()[:6], 16)
        out = Path(self._tmp.name) / f"still-{seed}.png"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                        f"gradients=s=1280x720:c0=0x0b0420:c1=0xff2fa0:c2=0x2440ff:c3=0x12c6b0:nb_colors=4:seed={seed}",
                        "-frames:v", "1", str(out)], check=True)
        url = "data:image/png;base64," + base64.b64encode(out.read_bytes()).decode()
        h._send(200, {"choices": [{"message": {"content": "", "images": [{"image_url": {"url": url}}]}}],
                      "usage": {"cost": self.costs["image"]}})

    def _video(self, h, body):
        with self._lock:
            jid = f"gen-{len(self.jobs) + 1}"
            job = {"id": jid, "polling_url": f"/api/v1/videos/{jid}", "status": "pending",
                   "image": body["frame_images"][0]["image_url"]["url"], "prompt": body["prompt"],
                   "duration": body["duration"], "resolution": body["resolution"]}
            self.jobs[jid] = job
        h._send(200, {k: job[k] for k in ("id", "polling_url", "status")})

    def _clip(self, job: dict) -> bytes:
        with self._lock:
            if job["id"] in self._clips:
                return self._clips[job["id"]]
        tmp = Path(self._tmp.name)
        still = tmp / f"{job['id']}.img"
        still.write_bytes(base64.b64decode(job["image"].split(",", 1)[1]))
        out = tmp / f"{job['id']}.mp4"
        render.preview_clip(still, out, job["duration"], int(job["id"].split("-")[1]),
                            (832, 480) if job["resolution"] == "480p" else (1280, 720))
        data = out.read_bytes()
        with self._lock:
            self._clips[job["id"]] = data
        return data
