"""Make start images with an image model on OpenRouter, for when you have no photos.

mischief is image to video only, so a text-first project makes a still first.
The default model is the one the mischief kits' house style uses:
google/gemini-3-pro-image, 16:9, about $0.14 an image.

Optional style references (--refs) are sent after the prompt as extra images.
Keep third-party reference frames outside the repo; never commit them.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .mischief import OPENROUTER_BASE_URL, USER_AGENT, MischiefError, to_image_url
from .music import not_sent

IMAGE_MODEL = "google/gemini-3-pro-image"
IMAGE_PRICE_USD = 0.14  # estimate per image at 16:9; the real cost is read from usage.cost


@dataclass
class Still:
    image: bytes
    ext: str
    cost_usd: float | None
    wall_time_s: float


def generate_still(prompt: str, refs: list[Path] | None = None, model: str = IMAGE_MODEL,
                   api_key: str | None = None, base_url: str = OPENROUTER_BASE_URL) -> Still:
    key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise not_sent("OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key.")
    content: list[dict] = [{"type": "text", "text": prompt}]
    for ref in refs or []:
        content.append({"type": "image_url", "image_url": {"url": to_image_url(ref)}})
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "modalities": ["image", "text"],
        "image_config": {"aspect_ratio": "16:9"},
        "usage": {"include": True},
    }
    req = urllib.request.Request(
        urllib.parse.urljoin(base_url, "/api/v1/chat/completions"), data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                 "User-Agent": USER_AGENT, "X-Title": USER_AGENT},
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=300) as res:
            payload = json.loads(res.read())
    except urllib.error.HTTPError as err:
        raw = err.read().decode(errors="replace")
        raise MischiefError(f"OpenRouter {err.code} on image request: {raw[:500]}", status=err.code, body=raw) from None
    image, ext = first_image(payload)
    cost = (payload.get("usage") or {}).get("cost")
    return Still(image=image, ext=ext, cost_usd=float(cost) if isinstance(cost, (int, float)) else None,
                 wall_time_s=time.monotonic() - started)


def first_image(payload: dict) -> tuple[bytes, str]:
    """Pulls the first image out of a chat completion: choices[0].message.images[0].image_url.url."""
    if "error" in payload:
        raise MischiefError(f"Image generation failed: {payload['error'].get('message', payload['error'])}")
    for choice in payload.get("choices") or []:
        for img in (choice.get("message") or {}).get("images") or []:
            url = (img.get("image_url") or {}).get("url", "")
            if url.startswith("data:"):
                header, data = url.split(",", 1)
                ext = header.split("/")[1].split(";")[0].replace("jpeg", "jpg")
                return base64.b64decode(data), ext
    text = ((payload.get("choices") or [{}])[0].get("message") or {}).get("content")
    raise MischiefError(f"The image model returned no image. Text it sent: {str(text)[:300] or '(none)'}")


def read_scenes(path: Path) -> list[str]:
    """Scenes are paragraphs separated by blank lines; lines starting with # are comments."""
    blocks, current = [], []
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            continue
        if line.strip():
            current.append(line.strip())
        elif current:
            blocks.append(" ".join(current))
            current = []
    if current:
        blocks.append(" ".join(current))
    return blocks
