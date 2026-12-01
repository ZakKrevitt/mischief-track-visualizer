"""The client against a fake OpenRouter on localhost. Nothing is billed."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from track_visualizer.mischief import (
    ClientOptions, MischiefError, estimate_cost_usd, generate, map_with_concurrency, submit, validate_request,
)

PNG = b"\x89PNG\r\n\x1a\nfake"


class FakeOpenRouter:
    def __init__(self, statuses=("in_progress", "completed"), submit_status=200, flaky_polls=0, content=b"MP4DATA",
                 poll_status=503, content_status=200):
        self.calls: list[dict] = []
        self.content = content
        self.submits = 0
        self.statuses = list(statuses)
        self.poll_status = poll_status
        self.content_status = content_status
        self.submit_status = submit_status
        self.flaky = flaky_polls
        self.polls = 0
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

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.calls.append({"method": "POST", "path": self.path, "auth": self.headers.get("Authorization"), "body": body})
                if fake.submit_status != 200:
                    return self._send(fake.submit_status, {"error": {"message": "prompt is required"}})
                fake.submits += 1
                self._send(200, {"id": "gen-1", "polling_url": "/api/v1/videos/gen-1", "status": "pending"})

            def do_GET(self):
                fake.calls.append({"method": "GET", "path": self.path, "auth": self.headers.get("Authorization")})
                if "/content" in self.path:
                    if fake.content_status != 200:
                        return self._send(fake.content_status, {"error": {"message": "gone"}})
                    return self._send(200, fake.content, "video/mp4")
                if fake.flaky > 0:
                    fake.flaky -= 1
                    return self._send(fake.poll_status, {"error": {"message": "busy"}})
                status = fake.statuses[min(fake.polls, len(fake.statuses) - 1)]
                fake.polls += 1
                job = {"id": "gen-1", "polling_url": "/api/v1/videos/gen-1", "status": status}
                if status == "completed":
                    job.update(unsigned_urls=[f"{fake.base}/api/v1/videos/gen-1/content?index=0"], usage={"cost": 0.015})
                if status == "failed":
                    job["error"] = "provider error"
                self._send(200, job)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def opts(self):
        return ClientOptions(api_key="test-key", base_url=self.base, poll_interval_s=0.001)


@pytest.fixture
def fake():
    servers = []

    def make(**kw):
        f = FakeOpenRouter(**kw)
        servers.append(f)
        return f

    yield make
    for f in servers:
        f.server.shutdown()


def test_generate_submits_polls_downloads_and_reports_cost(fake):
    f = fake()
    result = generate(PNG, "fast push in", 3, "480p", opts=f.opts())
    assert result.video == b"MP4DATA"
    assert result.cost_usd == 0.015
    assert result.estimated_cost_usd == 0.015
    body = f.calls[0]["body"]
    assert body["model"] == "tbc/mischief-1"
    assert body["aspect_ratio"] == "16:9"
    assert body["prompt"] == "fast push in"
    assert body["frame_images"][0]["frame_type"] == "first_frame"
    assert body["frame_images"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "seed" not in body
    assert all(c["auth"] == "Bearer test-key" for c in f.calls)


def test_failed_job_raises_with_job(fake):
    f = fake(statuses=("failed",))
    with pytest.raises(MischiefError) as err:
        generate(PNG, "push in", opts=f.opts())
    assert err.value.job["status"] == "failed"
    assert "provider error" in str(err.value)


def test_submit_is_never_retried(fake):
    f = fake(submit_status=500)
    with pytest.raises(MischiefError) as err:
        submit(PNG, "push in", opts=f.opts())
    assert err.value.status == 500
    assert len([c for c in f.calls if c["method"] == "POST"]) == 1


def test_polls_are_retried_on_503(fake, monkeypatch):
    monkeypatch.setattr("track_visualizer.mischief.time.sleep", lambda s: None)
    f = fake(flaky_polls=2)
    assert generate(PNG, "push in", opts=f.opts()).video == b"MP4DATA"


def test_key_is_not_sent_to_other_hosts(fake):
    f = fake()
    other = fake()  # a different origin plays the third-party download host
    opts = f.opts()
    from track_visualizer.mischief import download
    download({"id": "gen-1", "unsigned_urls": [f"{other.base}/api/v1/videos/gen-1/content"]}, opts)
    assert other.calls[0]["auth"] is None


def test_bytes_are_labelled_by_their_real_type():
    from track_visualizer.mischief import to_image_url
    assert to_image_url(b"\xff\xd8\xff\xe0jpeg").startswith("data:image/jpeg;base64,")
    assert to_image_url(b"\x89PNG\r\n\x1a\nrest").startswith("data:image/png;base64,")
    assert to_image_url(b"RIFF\x00\x00\x00\x00WEBPVP8 ").startswith("data:image/webp;base64,")


def test_expired_job_is_not_downloaded(fake):
    from track_visualizer.mischief import download
    f = fake()
    with pytest.raises(MischiefError) as err:
        download({"id": "gen-1", "expires_at": 1_000_000}, f.opts())
    assert err.value.status == 410
    assert not [c for c in f.calls if "/content" in c["path"]]


def test_validation_fails_locally():
    with pytest.raises(MischiefError, match="prompt"):
        validate_request(PNG, "")
    with pytest.raises(MischiefError, match="duration"):
        validate_request(PNG, "x", duration=4)
    with pytest.raises(MischiefError, match="resolution"):
        validate_request(PNG, "x", resolution="1080p")
    with pytest.raises(MischiefError, match="start image"):
        validate_request(b"", "x")


def test_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(MischiefError, match="OPENROUTER_API_KEY"):
        submit(PNG, "push in")


def test_prices():
    assert estimate_cost_usd(3, "480p") == 0.015
    assert estimate_cost_usd(5, "720p") == 0.05


def test_map_with_concurrency_keeps_order_and_errors():
    def fn(x):
        if x == 2:
            raise ValueError("boom")
        return x * 10

    out = map_with_concurrency([1, 2, 3], 3, fn)
    assert out[0] == 10 and out[2] == 30
    assert isinstance(out[1], ValueError)
