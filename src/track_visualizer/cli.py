"""visualizer: a description or a track in, a 16:9 music video cut on the beat out.

  visualizer make "late night drive through a neon city" --dry-run   free: the steps and what they would cost
  visualizer make "late night drive through a neon city" --until plan  about $0.05: the track and the still prompts
  visualizer make "late night drive through a neon city"              about $1.10: the whole video
  visualizer make --track my-song.mp3                                  your own track, no music step
  visualizer make "anything" --mock                                    free: the whole pipeline on a fake OpenRouter
  visualizer analyze my-song.mp3                                       free: BPM and the window it would cut

Every paid output is cached under projects/<name>/ by a hash of its inputs, so running the
same command again pays only for what is missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from . import beats as beatlib
from . import director, render
from .clips import Bill, append_log, make_clip
from .guard import BatchGuard, should_stop_batch
from .mischief import (FRAME_SIZES, OPENROUTER_BASE_URL, ClientOptions, MischiefError, estimate_cost_usd,
                       map_with_concurrency)
from .music import MUSIC_PRICE_USD, NoAudioError, PcmLengthError, generate_track
from .plan import ClipJob, file_digest, plan_cut
from .stills import IMAGE_MODEL, IMAGE_PRICE_USD, generate_still

AUDIO_TYPES = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"}
STEPS = ("track", "plan", "stills", "clips", "cut")
DEMO_DESCRIPTION = "a glowing figure rising through a neon starfield to a driving synthwave beat"


@dataclass
class Api:
    """Where paid calls go. The real one is openrouter.ai with the key from .env."""
    api_key: str | None
    base_url: str
    opts: ClientOptions
    mock: bool = False
    close: object = None


def connect(args) -> Api:
    if args.mock:
        from .fake import NO_COSTS, FakeOpenRouter
        fake = FakeOpenRouter(costs=NO_COSTS)
        return Api(api_key="mock", base_url=fake.base, opts=fake.opts(), mock=True, close=fake.close)
    return Api(api_key=None, base_url=OPENROUTER_BASE_URL, opts=ClientOptions())


def main(argv: list[str] | None = None) -> int:
    load_dotenv(Path(".env"))
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (MischiefError, RuntimeError, ValueError, OSError) as err:  # OSError covers URLError
        print(f"error: {err}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Everything finished so far is kept and is not paid for again.", file=sys.stderr)
        return 130


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="visualizer", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)

    m = sub.add_parser("make", help="make a music video from a description or a track")
    m.add_argument("description", nargs="?", default=None, help="what the track and the video should feel like")
    m.add_argument("--track", type=Path, default=None, help="your own track (skips the music step)")
    m.add_argument("--music-prompt", default=None, help="your own Lyria prompt (skips the chat step for music)")
    m.add_argument("--name", default=None, help="project folder name (default: from the description or track)")
    m.add_argument("--projects", type=Path, default=None, help="where project folders go (default: projects/)")
    m.add_argument("--stills", type=int, default=5, help=f"{director.MIN_STILLS} to {director.MAX_STILLS} stills (default 5)")
    m.add_argument("--clips", type=int, default=20, help="mischief clips to make (default 20)")
    m.add_argument("--duration", type=int, choices=(3, 5), default=3)
    m.add_argument("--resolution", choices=("480p", "720p"), default="480p")
    m.add_argument("--length", type=float, default=30.0, help="target length of the video in seconds")
    m.add_argument("--start", type=float, default=None, help="where in the track to start (default: loudest stretch)")
    m.add_argument("--bpm", type=float, default=None, help="tempo hint if detection locks to half or double")
    m.add_argument("--cut-every", type=int, default=2, help="beats per cut (default 2)")
    m.add_argument("--steady", action="store_true", help="no faster cuts on the loudest bars")
    m.add_argument("--style", default=None, help='a style line for every still, or "auto" to let the chat model write one')
    m.add_argument("--until", choices=STEPS, default="cut", help="stop after this step (default: the whole video)")
    m.add_argument("--dry-run", action="store_true", help="print the steps and the cost, make nothing")
    m.add_argument("--mock", action="store_true", help="free: a fake OpenRouter on this machine, nothing is sent")
    m.set_defaults(func=cmd_make)

    t = sub.add_parser("test-run", help="the smallest paid run: a track, one still, one clip, an 8 s cut (about $0.20)")
    t.add_argument("description", nargs="?", default=DEMO_DESCRIPTION)
    t.add_argument("--mock", action="store_true", help="free: a fake OpenRouter on this machine")
    t.set_defaults(func=cmd_test_run)

    a = sub.add_parser("analyze", help="find the BPM, beats and the window to cut (free)")
    a.add_argument("track", type=Path)
    a.add_argument("--length", type=float, default=30.0)
    a.add_argument("--start", type=float, default=None)
    a.add_argument("--bpm", type=float, default=None)
    a.set_defaults(func=cmd_analyze)
    return p


def cmd_analyze(args) -> int:
    a = beatlib.analyze(str(args.track), args.bpm)
    w = beatlib.choose_window(a, args.length, args.start)
    print(f"{args.track}: {a.duration:.1f} s, {a.bpm:.1f} BPM, {len(a.beats)} beats")
    print(f"cut window: {w.start:.2f} s to {w.end:.2f} s ({w.length:.2f} s, {len(w.beats)} beats)")
    return 0


def cmd_test_run(args) -> int:
    """A real run cut down to one still and one clip, with the results copied into media/."""
    make = build_parser().parse_args(["make", args.description, "--name", "test-run", "--clips", "1", "--length", "8"]
                                     + (["--mock"] if args.mock else []))
    make.only_stills = 1
    code = cmd_make(make)
    if code == 0 and not args.mock:
        project = Path("projects/test-run")
        media = Path("media")
        media.mkdir(exist_ok=True)
        for src, name in [(project / "cut.mp4", "test-run.mp4"), (project / "cut.gif", "test-run.gif"),
                          (next((project / "stills").glob("*.jpg")), "test-run-still.jpg"),
                          (next((project / "clips").glob("*.mp4")), "test-run-clip.mp4")]:
            shutil.copyfile(src, media / name)
        track = next(p for p in sorted(project.glob("track-*")) if p.suffix in AUDIO_TYPES)
        shutil.copyfile(track, media / f"test-run-track{track.suffix}")
        print(f"copied the cut, GIF, still, clip and track into {media}/")
    return code


def cmd_make(args) -> int:
    if not args.description and not args.track:
        raise ValueError('Give a description ("late night drive through a neon city") or --track <file>.')
    if args.track and not args.track.is_file():
        raise FileNotFoundError(f"No track at {args.track}.")
    if not director.MIN_STILLS <= args.stills <= director.MAX_STILLS:
        raise ValueError(f"--stills must be {director.MIN_STILLS} to {director.MAX_STILLS}.")
    if args.clips < 1:
        raise ValueError("--clips must be 1 or more.")
    render.require_ffmpeg()
    root = args.projects or Path("projects-mock" if args.mock else "projects")
    project = root / (args.name or slugify(args.description or args.track.stem))
    project.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        return dry_run(args, project)
    api = connect(args)
    run = Run(args, project, api)
    try:
        return run.make()
    finally:
        run.report()
        if api.close:
            api.close()


class Run:
    def __init__(self, args, project: Path, api: Api):
        self.args, self.project, self.api = args, project, api
        self.bill = Bill()
        self.started = time.monotonic()
        self.log = project / "runs.jsonl"
        self.done = ""

    # The steps

    def make(self) -> int:
        print(f"project: {self.project}" + (" (mock: nothing is sent to OpenRouter)" if self.api.mock else ""))
        track = self.track()
        a = beatlib.analyze(str(track), self.args.bpm)  # free; a track with no beat fails here
        window = beatlib.choose_window(a, self.args.length, self.args.start)
        print(f"track: {track.name}, {a.bpm:.1f} BPM, cutting {window.start:.2f} s to {window.end:.2f} s ({window.length:.1f} s)")
        if self.args.until == "track":
            return self.stop("track")
        plan = self.plan(track, a, window)
        if self.args.until == "plan":
            return self.stop("plan")
        stills = self.stills(plan)
        if self.args.until == "stills":
            return self.stop("stills")
        made = self.clips(plan, stills)
        if self.args.until == "clips":
            return self.stop("clips")
        self.cut(a, window, track, made)
        return 0

    def track(self) -> Path:
        if self.args.track:
            return self.args.track
        if self.args.music_prompt:
            prompt = self.args.music_prompt.strip()
        else:
            prompt = self.music_plan().prompt
        stem = self.project / f"track-{digest('lyria', 'clip', prompt)[:12]}"
        found = next((p for p in sorted(self.project.glob(stem.name + ".*")) if p.suffix in AUDIO_TYPES), None)
        if found:
            print(f"track: cached {found.name}")
            return found
        raw = stem.with_suffix(".pcm")
        if raw.exists():
            raise MischiefError(f"{raw} holds paid audio that failed its length check. Convert it to {stem}.wav "
                                "with the right sample rate (see the earlier message), then run again.")
        print(f"making the track with Lyria 3 (about ${MUSIC_PRICE_USD['clip']:.2f})...")
        try:
            t = generate_track(prompt, "clip", api_key=self.api.api_key, base_url=self.api.base_url)
        except PcmLengthError as err:
            raw.write_bytes(err.data)
            self.failed("track", MUSIC_PRICE_USD["clip"], err, possibly_billed=True, file=raw.name)
            raise MischiefError(f"{err} The paid audio is kept as {raw}.") from None
        except NoAudioError as err:
            # Not retried: the call may have been billed. Running the command again is the retry,
            # and it pays for nothing else twice.
            self.failed("track", MUSIC_PRICE_USD["clip"], err, possibly_billed=True, cost_usd=err.cost_usd,
                        text=err.text[:200], stream_shapes=err.shapes[:12])
            raise MischiefError(f"{err} It may have been billed (about ${MUSIC_PRICE_USD['clip']:.2f}, see "
                                f"{self.log}). Run the same command again to ask once more.") from None
        except Exception as err:
            self.failed("track", MUSIC_PRICE_USD["clip"], err)
            raise
        out = stem.with_suffix(f".{t.ext}")
        out.write_bytes(t.audio)
        self.charge("track", t.cost_usd, t.estimated_cost_usd, t.wall_time_s, model=t.model, file=out.name)
        return out

    def music_plan(self) -> director.MusicPlan:
        system, user = director.music_request(self.args.description)
        key = digest(director.chat_model(), system, user)
        cache = self.project / "music-plan.json"
        if cache.exists():
            saved = json.loads(cache.read_text())
            if saved.get("key") == key:
                return director.MusicPlan(saved["prompt"], saved["bpm"])
        reply = self.chat("music prompt", system, user)
        music = director.parse_music_plan(reply.data)
        write_json(cache, {"key": key, "description": self.args.description, "model": reply.model,
                           "prompt": music.prompt, "bpm": music.bpm})
        print(f"music prompt: {music.prompt}")
        return music

    def plan(self, track: Path, a, window) -> director.VisualPlan:
        features = director.track_features(track, a, window)
        style = None if (self.args.style or "").lower() == "auto" else (self.args.style or read_style())
        system, user = director.plan_request(features, self.args.description, self.args.stills, style)
        cache = self.project / f"plan-{digest(director.chat_model(), system, user)[:12]}.json"
        if cache.exists():
            plan = director.VisualPlan.from_json(json.loads(cache.read_text()))
            print(f"plan: cached {cache.name}, \"{plan.title}\"")
        else:
            print(f"planning stills for: {features.describe()}")
            reply = self.chat("visual plan", system, user)
            plan = director.parse_visual_plan(reply.data, self.args.stills, style, read_motions())
            write_json(cache, {**plan.to_json(), "features": features.describe(), "model": reply.model})
            print(f"plan: \"{plan.title}\", {len(plan.scenes)} stills")
        for i, (scene, prompt) in enumerate(zip(plan.scenes, plan.still_prompts()), 1):
            print(f"  still {i}: {scene.scene}")
            for m in scene.motions:
                print(f"    motion: {m}")
        return plan

    def stills(self, plan: director.VisualPlan) -> list[Path | None]:
        """One still per scene, named by a hash of model and full prompt. A failed still is
        reported and skipped; the clips use the stills that worked."""
        folder = self.project / "stills"
        folder.mkdir(exist_ok=True)
        model = IMAGE_MODEL
        stop = threading.Event()

        def make(item: tuple[int, str]) -> Path:
            i, prompt = item
            key = digest(model, prompt)[:16]
            out = folder / f"{key}.jpg"
            if out.exists():
                return out
            raw = next(folder.glob(f".{key}.*"), None)  # paid for, but the crop failed last time
            if raw:
                render.prepare_still(raw, out)
                raw.unlink()
                return out
            if stop.is_set():
                raise MischiefError("skipped: an earlier request was refused (see above)")
            try:
                s = generate_still(prompt, None, model, api_key=self.api.api_key, base_url=self.api.base_url)
            except Exception as err:
                if should_stop_batch(err):
                    stop.set()
                self.failed(f"still {i}", IMAGE_PRICE_USD, err, model=model, file=out.name)
                raise
            raw = folder / f".{key}.{s.ext}"
            raw.write_bytes(s.image)
            self.charge(f"still {i}", s.cost_usd, IMAGE_PRICE_USD, s.wall_time_s, model=model, file=out.name)
            render.prepare_still(raw, out)  # 1280x720, the shape mischief wants
            raw.unlink()
            return out

        prompts = plan.still_prompts()[: getattr(self.args, "only_stills", None) or None]
        results = map_with_concurrency(list(enumerate(prompts, 1)), 3, make)
        stills: list[Path | None] = []
        for i, r in enumerate(results, 1):
            if isinstance(r, Path):
                stills.append(r)
            else:
                print(f"  still {i} failed: {r}", file=sys.stderr)
                stills.append(None)
        if not any(stills):
            raise RuntimeError("No stills were made, so there is nothing to animate.")
        return stills + [None] * (len(plan.scenes) - len(stills))

    def clips(self, plan: director.VisualPlan, stills: list[Path | None]) -> list[tuple[ClipJob, Path]]:
        folder = self.project / "clips"
        folder.mkdir(exist_ok=True)
        jobs = plan_jobs(plan, stills, self.args.clips, self.args.duration, self.args.resolution)
        blocked = [j for j in jobs if (folder / f"{j.key}.unknown").exists()]
        for j in blocked:
            print(f"  skipped {j.key}: an earlier submit may have gone through. Check openrouter.ai/activity, "
                  f"then delete {folder / (j.key + '.unknown')} to try it again.", file=sys.stderr)
        jobs = [j for j in jobs if j not in blocked]
        todo = [j for j in jobs if not (folder / f"{j.key}.mp4").exists()]
        fresh = [j for j in todo if not (folder / f"{j.key}.job.json").exists()]
        print(f"clips: {len(jobs)} planned, {len(jobs) - len(todo)} already made, {len(todo)} to make, "
              f"estimated ${sum(j.estimated_cost_usd for j in fresh):.3f}")
        guard = BatchGuard()
        counter = [len(jobs) - len(todo)]

        def make(job: ClipJob) -> Path:
            out = folder / f"{job.key}.mp4"
            if out.exists():
                return out
            if guard.stopped:
                raise MischiefError("skipped: the batch was stopped (see above)")
            try:
                make_clip(job, job.photo, out, self.bill, self.log, self.api.opts)
            except Exception as err:
                if getattr(err, "sent", True) is not False:
                    append_log(self.log, {"kind": "clip", "status": "failed", "key": job.key, "prompt": job.prompt,
                                          "possibly_billed": clip_possibly_billed(err),
                                          "estimated_cost_usd": job.estimated_cost_usd, "error": str(err)[:300]})
                if guard.failed(err):
                    print(f"  stopping the batch after: {err}", file=sys.stderr)
                raise
            guard.succeeded()
            counter[0] += 1
            print(f"  [{counter[0]}/{len(jobs)}] {job.prompt[:70]}")
            return out

        results = map_with_concurrency(jobs, 3, make)
        made = [(j, r) for j, r in zip(jobs, results) if isinstance(r, Path)]
        failed = [(j, r) for j, r in zip(jobs, results) if not isinstance(r, Path)]
        for j, err in failed:
            print(f"  failed: {j.prompt[:50]}: {err}", file=sys.stderr)
        if not made:
            raise RuntimeError("No clips were made, so there is nothing to cut.")
        if failed:
            print(f"{len(failed)} clips failed (not retried); cutting with the {len(made)} that worked. "
                  "Run the same command again to make the rest.")
        return made

    def cut(self, a, window, track: Path, made: list[tuple[ClipJob, Path]]) -> None:
        paths = [p for _, p in made]
        size = FRAME_SIZES[self.args.resolution]
        clip_seconds = render.probe_duration(paths[0])
        segments = plan_cut(window, [j.photo for j, _ in made], clip_seconds, self.args.cut_every, not self.args.steady)
        video = render.render_cut(segments, paths, window, track, self.project / "cut.mp4", size)
        gif = render.make_gif(video, self.project / "cut.gif", seconds=min(8.0, window.length))
        write_json(self.project / "cut.json", {
            "track": track.name, "bpm": a.bpm, "window": [round(window.start, 3), round(window.end, 3)],
            "segments": [{"start": round(s.start, 3), "end": round(s.end, 3), "still": made[s.clip][0].photo.name,
                          "prompt": made[s.clip][0].prompt, "clip": paths[s.clip].name, "offset": s.offset}
                         for s in segments]})
        used = len({s.clip for s in segments})
        self.done = f"done: {video} ({window.length:.1f} s, {len(segments)} cuts from {used} clips at {a.bpm:.1f} BPM), {gif}"

    # Bookkeeping

    def chat(self, what: str, system: str, user: str) -> director.ChatReply:
        try:
            reply = director.chat_json(system, user, api_key=self.api.api_key, base_url=self.api.base_url)
        except Exception as err:
            self.failed(what, director.CHAT_ESTIMATE_USD, err, model=director.chat_model())
            raise
        self.charge(what, reply.cost_usd, reply.estimated_cost_usd, reply.wall_time_s, model=reply.model)
        return reply

    def charge(self, what: str, cost: float | None, estimate: float, wall_s: float, **log) -> None:
        self.bill.add(estimate if cost is None else cost, estimated=cost is None)
        shown = f"${cost:.4f}" if cost is not None else f"${estimate:.4f} (estimated: no cost reported)"
        print(f"  {what}: {shown}, {wall_s:.0f} s")
        append_log(self.log, {"kind": what.split()[0], "cost_usd": cost, "estimated_cost_usd": estimate,
                              "wall_time_s": round(wall_s, 1), **log})

    def failed(self, what: str, estimate: float, err: BaseException, possibly_billed: bool | None = None,
               cost_usd: float | None = None, **log) -> None:
        """Every paid call that failed still gets a log line, and goes on the bill when it may have been
        charged: a clear 4xx rejection is free; a 5xx, a dropped connection or a reply without the
        thing asked for may not be. An error raised before anything was sent (no key, empty prompt)
        cost nothing and gets no line."""
        if getattr(err, "sent", True) is False:
            return
        if possibly_billed is None:
            status = getattr(err, "status", None)
            possibly_billed = not (status is not None and 400 <= status < 500)
        if possibly_billed:
            self.bill.add(estimate if cost_usd is None else cost_usd, estimated=cost_usd is None)
        append_log(self.log, {"kind": what.split()[0], "status": "failed", "possibly_billed": possibly_billed,
                              "cost_usd": cost_usd, "estimated_cost_usd": estimate, "error": str(err)[:300], **log})

    def stop(self, step: str) -> int:
        self.done = f"stopped after the {step} step (--until {step}). Run without --until to carry on; nothing is paid twice."
        return 0

    def report(self) -> None:
        if self.done:
            print(self.done)
        spent = "$0 (mock: nothing was sent to OpenRouter)" if self.api.mock else self.bill.describe()
        print(f"bill: {spent} this run, wall time {time.monotonic() - self.started:.0f} s. "
              f"Every paid call is logged in {self.log}.")


def clip_possibly_billed(err: BaseException) -> bool:
    """Free only when the submit was clearly refused or the job ended failed, cancelled or expired."""
    if getattr(err, "sent", True) is False:
        return False
    if getattr(err, "phase", None) == "submit":
        return bool(getattr(err, "may_be_billed", False))
    job = getattr(err, "job", None)
    if isinstance(job, dict) and job.get("status") in ("failed", "cancelled", "expired"):
        return False
    return not str(err).startswith("skipped:")


def plan_jobs(plan: director.VisualPlan, stills: list[Path | None], count: int, duration: int,
              resolution: str) -> list[ClipJob]:
    """Spreads count clips across the stills that exist, walking each still's own motions."""
    pairs = [(s, scene) for s, scene in zip(stills, plan.scenes) if s is not None]
    if not pairs:
        raise ValueError("No stills to animate.")
    jobs: list[ClipJob] = []
    seen: dict[tuple[str, str], int] = {}
    for i in range(count):
        still, scene = pairs[i % len(pairs)]
        motion = scene.motions[(i // len(pairs)) % len(scene.motions)]
        d = file_digest(still)
        take = seen.get((d, motion), 0)
        seen[(d, motion)] = take + 1
        jobs.append(ClipJob(still, motion, duration, resolution, take))
    return jobs


def dry_run(args, project: Path) -> int:
    """Free: what each step would do and cost, from what is already cached."""
    lines: list[tuple[str, float]] = []
    track_ready = bool(args.track) or any(p.suffix in AUDIO_TYPES for p in project.glob("track-*"))
    if not track_ready:
        if not args.music_prompt and not (project / "music-plan.json").exists():
            lines.append(("chat: music prompt", director.CHAT_ESTIMATE_USD))
        lines.append(("Lyria 3: one 30 s track", MUSIC_PRICE_USD["clip"]))
    plans = sorted(project.glob("plan-*.json"))
    if not plans:
        lines.append(("chat: visual plan", director.CHAT_ESTIMATE_USD))
    stills_dir = project / "stills"
    have = len(list(stills_dir.glob("*.jpg"))) if stills_dir.is_dir() else 0
    if have < args.stills:
        lines.append((f"{args.stills - have} stills with {IMAGE_MODEL}", (args.stills - have) * IMAGE_PRICE_USD))
    clip_dir = project / "clips"
    made = len(list(clip_dir.glob("*.mp4"))) if clip_dir.is_dir() else 0
    if made < args.clips:
        n = args.clips - made
        lines.append((f"{n} mischief clips, {args.duration} s at {args.resolution}",
                      n * estimate_cost_usd(args.duration, args.resolution)))
    print(f"project: {project} (dry run: nothing is made or sent)")
    for what, usd in lines:
        print(f"  {what}: about ${usd:.3f}")
    if plans:
        plan = director.VisualPlan.from_json(json.loads(plans[-1].read_text()))
        print(f"cached plan \"{plan.title}\":")
        for prompt in plan.still_prompts():
            print(f"  --- still ---\n  {prompt}")
    print(f"estimated total: ${sum(u for _, u in lines):.3f}. Cached steps are free; the run prints the real cost of each call.")
    return 0


# Helpers


def digest(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode())
        h.update(b"\x00")
    return h.hexdigest()


def slugify(text: str) -> str:
    words = re.sub(r"[^a-z0-9]+", " ", text.lower()).split()[:6]
    return "-".join(words) or "untitled"


def write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def read_style(path: Path = Path("prompts/style.txt")) -> str:
    if not path.exists():
        path = Path(__file__).resolve().parents[2] / "prompts" / "style.txt"
    return path.read_text()


def read_motions(path: Path = Path("prompts/motions.txt")) -> list[str]:
    if not path.exists():
        path = Path(__file__).resolve().parents[2] / "prompts" / "motions.txt"
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]


def load_dotenv(path: Path) -> None:
    """Reads KEY=value lines from .env into the environment, without overriding real env vars."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)


if __name__ == "__main__":
    sys.exit(main())
