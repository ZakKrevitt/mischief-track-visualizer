"""mischief.py: a small, dependency-free client for tbc/mischief-1 on OpenRouter.

A Python port of src/mischief.ts in https://github.com/ZakKrevitt/mischief-template.
Copy this one file into any project. It needs Python 3.10+ and an
OPENROUTER_API_KEY in the environment. Standard library only.

The OpenRouter video API is asynchronous:
  1. submit()   POST /api/v1/videos               returns a job with a polling_url
  2. poll()     GET  <polling_url> until done     pending, in_progress, completed, failed, cancelled, expired
  3. download() GET  /api/v1/videos/{id}/content  returns the MP4 bytes

generate() does all three and reports cost and wall time.

Model limits (from GET /api/v1/videos/models and the template's probe, see AGENTS.md):
  image to video only, one first_frame image, a prompt is required, 16:9 only
  (portrait input is centre-cropped), 480p (832x480) or 720p (1280x720), 16 fps,
  3 or 5 seconds (3.06 s or 5.06 s of video), no audio, seed accepted but not deterministic.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, TypeVar

MISCHIEF_MODEL = "tbc/mischief-1"
OPENROUTER_BASE_URL = "https://openrouter.ai"

RESOLUTIONS = ("480p", "720p")
DURATIONS = (3, 5)
FRAME_SIZES = {"480p": (832, 480), "720p": (1280, 720)}
FPS = 16

# Price per output second in USD, from the model's pricing_skus.
PRICE_PER_SECOND_USD = {"480p": 0.005, "720p": 0.01}

TERMINAL = ("completed", "failed", "cancelled", "expired")
USER_AGENT = "mischief-beat-cutter"


class MischiefError(Exception):
    """An error from OpenRouter or from local validation, with the HTTP status and body kept."""

    def __init__(self, message: str, status: int | None = None, body: str | None = None, job: dict | None = None):
        super().__init__(message)
        self.status = status
        self.body = body
        self.job = job


@dataclass
class ClientOptions:
    api_key: str | None = None  # defaults to OPENROUTER_API_KEY
    base_url: str = OPENROUTER_BASE_URL
    poll_interval_s: float = 5.0
    timeout_s: float = 600.0  # give up waiting; the job keeps running at OpenRouter
    on_update: Callable[[dict], None] | None = None


@dataclass
class MischiefResult:
    job: dict
    video: bytes
    cost_usd: float | None  # reported by OpenRouter, None if not reported
    estimated_cost_usd: float  # from the price table
    wall_time_s: float
    request: dict = field(default_factory=dict)


def estimate_cost_usd(duration: int = 3, resolution: str = "480p") -> float:
    return _round(duration * PRICE_PER_SECOND_USD[resolution])


def validate_request(image: Any, prompt: str | None, duration: int | None = None, resolution: str | None = None) -> None:
    """Fails locally, before anything reaches the API."""
    if image is None or image == "" or image == b"":
        raise MischiefError("mischief needs a start image: it is image to video only.")
    if not prompt or not prompt.strip():
        raise MischiefError("mischief needs a motion prompt: describe the camera move and what moves.")
    if duration is not None and duration not in DURATIONS:
        raise MischiefError(f"duration must be one of {', '.join(map(str, DURATIONS))} seconds, got {duration}.")
    if resolution is not None and resolution not in RESOLUTIONS:
        raise MischiefError(f"resolution must be one of {', '.join(RESOLUTIONS)}, got {resolution}.")


def to_image_url(image: str | Path | bytes) -> str:
    """Turns a file path, URL or bytes into something the API accepts as an image_url."""
    if isinstance(image, bytes):
        return _data_url(image, sniff_mime(image))
    text = str(image)
    if text.startswith(("http://", "https://", "data:")):
        return text
    path = Path(text)
    return _data_url(path.read_bytes(), _mime_from_path(path))


DEFAULT_DURATION = 3
DEFAULT_RESOLUTION = "480p"


def submit(image: Any, prompt: str, duration: int = DEFAULT_DURATION, resolution: str = DEFAULT_RESOLUTION, seed: int | None = None,
           opts: ClientOptions | None = None) -> dict:
    """Step 1: submit a job. This starts a paid generation; it is never retried automatically."""
    opts = opts or ClientOptions()
    validate_request(image, prompt, duration, resolution)
    body = {
        "model": MISCHIEF_MODEL,
        "prompt": prompt,
        "duration": duration,
        "resolution": resolution,
        "aspect_ratio": "16:9",
        "frame_images": [
            {"type": "image_url", "image_url": {"url": to_image_url(image)}, "frame_type": "first_frame"}
        ],
    }
    if seed is not None:
        body["seed"] = seed
    return json.loads(_request(opts, "/api/v1/videos", method="POST", body=body))


def poll(job: dict, opts: ClientOptions | None = None) -> dict:
    """Step 2: poll until the job finishes. Raises on failed, cancelled, expired or timeout."""
    opts = opts or ClientOptions()
    deadline = time.monotonic() + opts.timeout_s
    current = job
    if opts.on_update:
        opts.on_update(current)
    while current.get("status") not in TERMINAL:
        if time.monotonic() > deadline:
            raise MischiefError(
                f"Timed out waiting for job {current.get('id')}. It may still finish; poll {current.get('polling_url')}.",
                job=current,
            )
        time.sleep(opts.poll_interval_s)
        url = current.get("polling_url") or f"/api/v1/videos/{current['id']}"
        current = _with_retry(lambda: json.loads(_request(opts, url)))
        if opts.on_update:
            opts.on_update(current)
    if current["status"] != "completed":
        raise MischiefError(f"Job {current.get('id')} {current['status']}: {current.get('error') or 'no reason given'}", job=current)
    return current


def download(job: dict, opts: ClientOptions | None = None) -> bytes:
    """Step 3: download the finished MP4. Links expire 24 h after the job finishes."""
    opts = opts or ClientOptions()
    expires = job.get("expires_at")
    if isinstance(expires, (int, float)) and expires < time.time():
        raise MischiefError(f"Job {job.get('id')} expired at {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime(expires))}. "
                            "Generating it again is a new paid run.", status=410, job=job)
    urls = job.get("unsigned_urls") or []
    url = urls[0] if urls else f"/api/v1/videos/{job['id']}/content?index=0"
    return _with_retry(lambda: _request(opts, url))


def generate(image: Any, prompt: str, duration: int = DEFAULT_DURATION, resolution: str = DEFAULT_RESOLUTION, seed: int | None = None,
             opts: ClientOptions | None = None) -> MischiefResult:
    """Submit, poll and download one clip, and report what it cost and how long it took."""
    opts = opts or ClientOptions()
    started = time.monotonic()
    job = submit(image, prompt, duration, resolution, seed, opts)
    done = poll(job, opts)
    video = download(done, opts)
    cost = (done.get("usage") or {}).get("cost")
    return MischiefResult(
        job=done,
        video=video,
        cost_usd=cost if isinstance(cost, (int, float)) else None,
        estimated_cost_usd=estimate_cost_usd(duration, resolution),
        wall_time_s=time.monotonic() - started,
        request={"prompt": prompt, "duration": duration, "resolution": resolution, "seed": seed},
    )


T = TypeVar("T")
R = TypeVar("R")


def map_with_concurrency(items: Iterable[T], limit: int, fn: Callable[[T], R]) -> list[R | BaseException]:
    """Runs fn over items with at most `limit` in flight. Results keep input order;
    a failed item returns its exception instead of stopping the others."""

    def safe(item: T) -> R | BaseException:
        try:
            return fn(item)
        except Exception as err:  # noqa: BLE001 - reported per item
            return err

    with ThreadPoolExecutor(max_workers=max(1, limit)) as pool:
        return list(pool.map(safe, list(items)))


# Internals


def _request(opts: ClientOptions, path_or_url: str, method: str = "GET", body: dict | None = None) -> bytes:
    api_key = opts.api_key or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise MischiefError("OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key.")
    url = urllib.parse.urljoin(opts.base_url, path_or_url)
    headers = {"User-Agent": USER_AGENT, "X-Title": USER_AGENT}
    # Only send the key to OpenRouter, never to a third-party download URL.
    if _origin(url) == _origin(opts.base_url):
        headers["Authorization"] = f"Bearer {api_key}"
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as res:
            return res.read()
    except urllib.error.HTTPError as err:
        text = err.read().decode(errors="replace")
        raise MischiefError(
            f"OpenRouter {err.code} on {method} {urllib.parse.urlparse(url).path}: {_error_message(text)}",
            status=err.code, body=text,
        ) from None


def _with_retry(fn: Callable[[], T], attempts: int = 4) -> T:
    """Retries reads (poll, download) on 429, 5xx and network errors. Never used for submit."""
    for i in range(1, attempts + 1):
        try:
            return fn()
        except MischiefError as err:
            if err.status is None or not (err.status == 429 or err.status >= 500) or i >= attempts:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if i >= attempts:
                raise
        time.sleep(min(8.0, 1.0 * 2 ** (i - 1)))
    raise AssertionError("unreachable")


def _origin(url: str) -> tuple[str, str]:
    parsed = urllib.parse.urlparse(url)
    return parsed.scheme, parsed.netloc


def _error_message(text: str) -> str:
    try:
        return json.loads(text)["error"]["message"]
    except Exception:  # noqa: BLE001
        return text[:500]


def _data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def sniff_mime(data: bytes) -> str:
    """Names an image type from its first bytes, as sniffMime in mischief.ts does."""
    if data[:2] == b"\xff\xd8":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise MischiefError("Unsupported image bytes: use JPEG, PNG or WebP.")


def _mime_from_path(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    if ext == ".webp":
        return "image/webp"
    raise MischiefError(f"Unsupported image type {ext or '(none)'}: use .jpg, .png or .webp.")


def _round(usd: float) -> float:
    return round(usd, 4)
