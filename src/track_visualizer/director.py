"""The chat model's two jobs: turn a description into a music prompt, and turn the track
into a visual plan (4 to 6 still prompts with motion prompts for each).

Both replies are JSON and are checked here before anything paid depends on them, so a
bad reply costs a fraction of a cent and never reaches the image or video models.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .beats import Analysis, Window
from .mischief import OPENROUTER_BASE_URL, USER_AGENT, MischiefError
from .music import not_sent

CHAT_MODEL = "google/gemini-3.5-flash-lite"
# Per token, from GET /api/v1/models on 2026-12-01. Used only when usage.cost is missing.
CHAT_PRICE = {"input": 0.30 / 1e6, "output": 2.50 / 1e6}
CHAT_ESTIMATE_USD = 0.003  # a generous guess for one director call

MIN_STILLS, MAX_STILLS = 4, 6
MAX_SCENE_CHARS = 600
MAX_MOTION_CHARS = 240


def chat_model() -> str:
    return os.environ.get("CHAT_MODEL") or CHAT_MODEL


@dataclass
class ChatReply:
    data: dict
    cost_usd: float | None
    estimated_cost_usd: float
    wall_time_s: float
    model: str


def chat_json(system: str, user: str, api_key: str | None = None, base_url: str = OPENROUTER_BASE_URL,
              model: str | None = None) -> ChatReply:
    """One chat call that must return a JSON object. Paid (a fraction of a cent); never retried."""
    key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise not_sent("OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key.")
    model = model or chat_model()
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "response_format": {"type": "json_object"},
        "usage": {"include": True},
    }
    req = urllib.request.Request(
        urllib.parse.urljoin(base_url, "/api/v1/chat/completions"), data=json.dumps(body).encode(), method="POST",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                 "User-Agent": USER_AGENT, "X-Title": USER_AGENT},
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=120) as res:
            payload = json.loads(res.read())
    except urllib.error.HTTPError as err:
        raw = err.read().decode(errors="replace")
        raise MischiefError(f"OpenRouter {err.code} on chat request: {raw[:500]}", status=err.code, body=raw) from None
    if "error" in payload:
        raise MischiefError(f"Chat request failed: {payload['error'].get('message', payload['error'])}")
    text = ((payload.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    usage = payload.get("usage") or {}
    cost = usage.get("cost")
    estimate = round(usage.get("prompt_tokens", 0) * CHAT_PRICE["input"] + usage.get("completion_tokens", 0) * CHAT_PRICE["output"], 6) \
        if usage.get("prompt_tokens") else CHAT_ESTIMATE_USD
    return ChatReply(data=parse_json_object(text), cost_usd=float(cost) if isinstance(cost, (int, float)) else None,
                     estimated_cost_usd=estimate, wall_time_s=time.monotonic() - started, model=model)


def parse_json_object(text: str) -> dict:
    """Reads the first JSON object in a reply, with or without a code fence around it."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise MischiefError(f"The chat model did not return JSON. It sent: {text[:200] or '(nothing)'}")
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError as err:
        raise MischiefError(f"The chat model returned broken JSON ({err}). It sent: {text[:200]}") from None
    if not isinstance(data, dict):
        raise MischiefError("The chat model returned JSON that is not an object.")
    return data


# Step 1: description to music prompt

MUSIC_SYSTEM = """You write prompts for a music model that makes a 30 second instrumental clip.
Write one prompt for the user's description. Rules:
- Name the tempo as a number of BPM between 90 and 160.
- Ask for a clear kick drum on every beat from the very first bar, and no long intro, so a beat tracker gets a clean grid.
- Name the genre, two or three instruments or sounds, and the mood. No vocals or lyrics.
- Do not name real artists, bands or songs.
- At most 80 words.
Reply with JSON only: {"prompt": "...", "bpm": <number>}"""


@dataclass
class MusicPlan:
    prompt: str
    bpm: float


def music_request(description: str) -> tuple[str, str]:
    return MUSIC_SYSTEM, f"Description: {description.strip()}"


def parse_music_plan(data: dict) -> MusicPlan:
    prompt = str(data.get("prompt") or "").strip()
    if not prompt:
        raise MischiefError("The chat model returned no music prompt.")
    if len(prompt) > 1200:
        raise MischiefError(f"The music prompt is {len(prompt)} characters; expected a short paragraph.")
    try:
        bpm = float(data.get("bpm"))
    except (TypeError, ValueError):
        found = re.search(r"(\d{2,3})\s*BPM", prompt, re.I)
        bpm = float(found.group(1)) if found else 0.0
    if not 60 <= bpm <= 200:
        raise MischiefError(f"The music plan has no usable tempo (got {data.get('bpm')!r}).")
    return MusicPlan(prompt=prompt, bpm=bpm)


# Step 3: track to visual plan


@dataclass
class TrackFeatures:
    bpm: float
    seconds: float  # length of the window that will be cut
    brightness: str  # dark, warm or bright, from the spectral centroid
    arc: list[str]  # loudness of each quarter of the window: quiet, building, loud

    def describe(self) -> str:
        return (f"{self.bpm:.0f} BPM, {self.seconds:.0f} s cut, {self.brightness} sound, "
                f"energy by quarter: {', '.join(self.arc)}")


def track_features(path: Path, a: Analysis, window: Window) -> TrackFeatures:
    import librosa  # imported here so the rest of the kit loads fast

    y, sr = librosa.load(str(path), sr=22050, mono=True, offset=window.start, duration=window.length)
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))) if len(y) else 0.0
    return TrackFeatures(bpm=a.bpm, seconds=window.length, brightness=brightness_word(centroid),
                         arc=energy_arc(window.strength))


def brightness_word(centroid_hz: float) -> str:
    if centroid_hz < 1500:
        return "dark"
    if centroid_hz < 3000:
        return "warm"
    return "bright"


def energy_arc(strength: list[float], parts: int = 4) -> list[str]:
    if not strength:
        return ["loud"] * parts
    chunks = [c for c in np.array_split(np.asarray(strength, dtype=float), parts) if len(c)]
    means = [float(c.mean()) for c in chunks]
    lo, hi = min(means), max(means)
    words = []
    for m in means:
        level = 1.0 if hi - lo < 0.05 else (m - lo) / (hi - lo)
        words.append("loud" if level > 0.66 else "building" if level > 0.33 else "quiet")
    return words


PLAN_SYSTEM = """You plan the visuals for a short music video. A still image is made from each of your scenes, then each still is animated into several 3 second clips, and the clips are cut on the beat.
Write exactly {count} scenes for the track and description below. Rules:
- Each scene is one bold subject that can move: a figure, creature, machine or object, with a simple background. Describe what is in the frame, not the style.
- The scenes follow the track's energy: calmer subjects for the quiet parts, the biggest image for the loudest part.
- No text, letters, numbers, logos or signs in any scene. No real people, celebrities, brands or named artworks.
- For each scene write 3 motion prompts for a video model that animates the still: name the camera move and what moves, under 25 words each, all different.
{style_rule}
Reply with JSON only: {{"title": "...", {style_key}"scenes": [{{"scene": "...", "motions": ["...", "...", "..."]}}]}}"""


@dataclass
class Scene:
    scene: str
    motions: list[str]


@dataclass
class VisualPlan:
    title: str
    style: str  # the shared style text, with a {scene} slot
    scenes: list[Scene] = field(default_factory=list)

    def still_prompts(self) -> list[str]:
        return [self.style.replace("{scene}", s.scene) for s in self.scenes]

    def to_json(self) -> dict:
        return {"title": self.title, "style": self.style,
                "scenes": [{"scene": s.scene, "motions": s.motions} for s in self.scenes]}

    @staticmethod
    def from_json(data: dict) -> "VisualPlan":
        return VisualPlan(title=data["title"], style=data["style"],
                          scenes=[Scene(s["scene"], list(s["motions"])) for s in data["scenes"]])


def plan_request(features: TrackFeatures, description: str | None, count: int, style: str | None) -> tuple[str, str]:
    """style None means the model writes the shared style line too."""
    if not MIN_STILLS <= count <= MAX_STILLS:
        raise MischiefError(f"--stills must be {MIN_STILLS} to {MAX_STILLS}, got {count}.")
    if style is None:
        style_rule = ("- Also write one shared style line (medium, line, palette, texture) that every still uses, "
                      "under 60 words, without naming any artist.")
        style_key = '"style": "...", '
    else:
        style_rule = f"- Every still is drawn in this fixed style, so match your subjects to it: {style_text(style)}"
        style_key = ""
    system = PLAN_SYSTEM.format(count=count, style_rule=style_rule, style_key=style_key)
    user = f"Track: {features.describe()}.\nDescription: {(description or 'none given, go by the track').strip()}"
    return system, user


def parse_visual_plan(data: dict, count: int, style: str | None, fallback_motions: list[str]) -> VisualPlan:
    """Keeps the first `count` usable scenes. Fewer than 4 usable scenes is an error, so no
    still is paid for on a broken plan. Missing or bad motions fall back to fallback_motions."""
    raw = data.get("scenes")
    if not isinstance(raw, list):
        raise MischiefError("The visual plan has no scenes list.")
    scenes: list[Scene] = []
    seen: set[str] = set()
    for item in raw:
        if isinstance(item, str):
            item = {"scene": item}
        if not isinstance(item, dict):
            continue
        scene = " ".join(str(item.get("scene") or "").split())
        if not scene or len(scene) > MAX_SCENE_CHARS or scene.lower() in seen:
            continue
        seen.add(scene.lower())
        motions = [" ".join(str(m).split()) for m in item.get("motions") or [] if isinstance(m, str)]
        motions = list(dict.fromkeys(m for m in motions if m and len(m) <= MAX_MOTION_CHARS))[:4]
        offset = len(scenes)
        scenes.append(Scene(scene, motions or [fallback_motions[(offset + k) % len(fallback_motions)] for k in range(3)]))
        if len(scenes) == count:
            break
    if len(scenes) < MIN_STILLS:
        raise MischiefError(f"The visual plan has {len(scenes)} usable scenes; it needs at least {MIN_STILLS}. "
                            "Run again for a new plan (about a third of a cent).")
    if style is None:
        written = " ".join(str(data.get("style") or "").split())
        if not written:
            raise MischiefError("The visual plan has no style line.")
        style = written
    title = " ".join(str(data.get("title") or "Untitled").split())[:80]
    return VisualPlan(title=title, style=style_template(style), scenes=scenes)


def style_text(style: str) -> str:
    """The style without its {scene} slot or comment lines, for telling the chat model."""
    lines = [ln for ln in style.splitlines() if not ln.startswith("#")]
    return " ".join(" ".join(lines).replace("{scene}", "").split())


def style_template(style: str) -> str:
    """A style with a {scene} slot. A plain style line gets the scene put in front of it."""
    lines = "\n".join(ln for ln in style.splitlines() if not ln.startswith("#")).strip()
    if "{scene}" in lines:
        return lines
    return "{scene}\n\n" + lines + "\nA 16:9 frame with the subject in the middle third. No text, letters or logos."
