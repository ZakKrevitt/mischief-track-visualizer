"""`visualizer make` end to end against a fake OpenRouter on localhost. Nothing is billed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import needs_ffmpeg, techno
from track_visualizer import cli, render
from track_visualizer.fake import FakeOpenRouter

DESC = "a neon cosmic ascent over a synth night drive"


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """Swaps the real OpenRouter for a fake with real-looking costs. Returns a factory."""
    monkeypatch.chdir(tmp_path)
    made: list[FakeOpenRouter] = []

    def make(**kw) -> FakeOpenRouter:
        f = FakeOpenRouter(**kw)
        made.append(f)
        monkeypatch.setattr(cli, "connect", lambda args: cli.Api(api_key="test-key", base_url=f.base, opts=f.opts()))
        return f

    yield make
    for f in made:
        f.close()


def run(*extra: str) -> int:
    return cli.main(["make", DESC, "--name", "demo", "--stills", "4", "--clips", "6", "--length", "8", *extra])


def project() -> Path:
    return Path("projects/demo")


def paid(f: FakeOpenRouter) -> dict[str, int]:
    return {k: f.count(k) for k in ("chat", "music", "image", "video")}


@needs_ffmpeg
def test_description_to_video_pays_each_step_once(fake, capsys):
    f = fake()
    assert run() == 0
    assert paid(f) == {"chat": 2, "music": 1, "image": 4, "video": 6}
    out = capsys.readouterr().out
    # 2 chats at $0.0004, $0.04 track, 4 stills at $0.138, 6 clips at $0.015
    assert "bill: $0.683 this run" in out
    assert "still 1: $0.1380" in out
    assert "clip " in out and "$0.015," in out

    video = project() / "cut.mp4"
    plan = json.loads((project() / "cut.json").read_text())
    length = plan["window"][1] - plan["window"][0]
    assert render.count_frames(video) == round(length * 30)  # every cut on the 30 fps grid: no drift
    assert {s["still"] for s in plan["segments"]} == {p.name for p in (project() / "stills").glob("*.jpg")}

    log = [json.loads(line) for line in (project() / "runs.jsonl").read_text().splitlines()]
    assert sorted({e["kind"] for e in log}) == ["clip", "music", "still", "track", "visual"]
    assert all("wall_time_s" in e for e in log)

    # The chat model is asked for JSON, the music model gets the director's prompt, and the
    # clips use the plan's own motion prompts on the stills.
    chats = [c["body"] for c in f.calls if c["kind"] == "chat"]
    assert all(c["response_format"] == {"type": "json_object"} for c in chats)
    music = next(c["body"] for c in f.calls if c["kind"] == "music")
    assert "124 BPM" in music["messages"][0]["content"] and music["stream"] is True
    images = [c["body"] for c in f.calls if c["kind"] == "image"]
    assert all("neon magenta" in b["messages"][0]["content"][0]["text"] for b in images)
    assert all(b["image_config"] == {"aspect_ratio": "16:9"} for b in images)
    videos = [c["body"] for c in f.calls if c["kind"] == "video"]
    assert all(v["duration"] == 3 and v["resolution"] == "480p" for v in videos)
    assert {v["prompt"] for v in videos} >= {"Slow push in while the subject glows, take 0", "Stars streak past as the camera rises"}

    # Same command again: everything is cached, nothing is sent.
    assert run() == 0
    assert paid(f) == {"chat": 2, "music": 1, "image": 4, "video": 6}
    assert "bill: $0.000 this run" in capsys.readouterr().out


@needs_ffmpeg
def test_more_clips_pays_only_for_the_new_ones(fake):
    f = fake()
    assert run() == 0
    assert run("--clips", "9") == 0
    assert paid(f) == {"chat": 2, "music": 1, "image": 4, "video": 9}


@needs_ffmpeg
def test_own_track_skips_the_music_steps(fake, tmp_path):
    f = fake()
    track = techno(tmp_path / "mine.wav", bpm=132.0, seconds=20.0)
    assert cli.main(["make", "--track", str(track), "--stills", "4", "--clips", "4", "--length", "8"]) == 0
    assert paid(f) == {"chat": 1, "music": 0, "image": 4, "video": 4}
    assert (Path("projects/mine") / "cut.mp4").exists()
    plan_user = next(c["body"] for c in f.calls if c["kind"] == "chat")["messages"][1]["content"]
    assert "132 BPM" in plan_user and "none given" in plan_user


@needs_ffmpeg
def test_until_plan_stops_before_any_still(fake, capsys):
    f = fake()
    assert run("--until", "plan") == 0
    assert paid(f) == {"chat": 2, "music": 1, "image": 0, "video": 0}
    out = capsys.readouterr().out
    assert "still 4: a winged figure" in out and "stopped after the plan step" in out


@needs_ffmpeg
def test_dry_run_sends_nothing(fake, capsys):
    f = fake()
    assert run("--dry-run") == 0
    assert f.calls == []
    out = capsys.readouterr().out
    # chat + track + chat + 4 stills + 6 clips
    assert "estimated total: $0.696" in out


@needs_ffmpeg
def test_a_bad_plan_is_never_drawn(fake, capsys):
    f = fake(chat=lambda system, user: ({"prompt": "120 BPM house, kick from bar one", "bpm": 120}
                                        if "music model" in system else {"title": "x", "scenes": ["only one scene"]}))
    assert run() == 1
    assert paid(f) == {"chat": 2, "music": 1, "image": 0, "video": 0}
    out = capsys.readouterr()
    assert "1 usable scenes" in out.err
    assert "bill: $0.041" in out.out  # the two chats and the track were paid and are shown


@needs_ffmpeg
def test_no_credits_stops_the_stills(fake, capsys):
    f = fake(fail={"image": [402, 402, 402, 402]})
    assert run() == 1
    assert f.count("video") == 0
    assert f.count("image") <= 4
    assert "No stills were made" in capsys.readouterr().err


@needs_ffmpeg
def test_server_errors_stop_the_clip_batch_and_block_resubmits(fake, capsys):
    f = fake(fail={"video": [503] * 6})
    assert run() == 1
    # Three in flight: the guard stops after 3 failures in a row, so at most a few more were already running.
    assert 3 <= f.count("video") < 6
    unknown = list((project() / "clips").glob("*.unknown"))
    assert len(unknown) == f.count("video")
    err = capsys.readouterr()
    assert "stopping the batch" in err.err
    assert "some lines estimated" in err.out  # may-be-billed submits are counted on the bill

    # Next run, with OpenRouter healthy again: the blocked clips are skipped, not resubmitted.
    f.fail["video"] = []
    before = f.count("video")
    assert run() == 0
    assert f.count("video") == before + (6 - len(unknown))
    assert "skipped" in capsys.readouterr().err


@needs_ffmpeg
def test_a_bad_key_stops_the_clips_at_once(fake):
    f = fake(fail={"video": [401] * 6})
    assert run() == 1
    assert f.count("video") <= 3  # the ones already in flight; none after the stop
    assert not list((project() / "clips").glob("*.unknown"))  # a 401 is a clear, free rejection


@needs_ffmpeg
def test_mock_runs_without_a_key(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert cli.main(["make", DESC, "--mock", "--stills", "4", "--clips", "4", "--length", "8"]) == 0
    assert list(Path("projects-mock").glob("*/cut.mp4"))
    assert "$0 (mock" in capsys.readouterr().out


def test_needs_a_description_or_a_track(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["make"]) == 1
    assert "description" in capsys.readouterr().err


@needs_ffmpeg
def test_test_run_makes_one_still_and_one_clip(fake, capsys):
    f = fake()
    assert cli.main(["test-run"]) == 0
    assert paid(f) == {"chat": 2, "music": 1, "image": 1, "video": 1}
    assert "bill: $0.194 this run" in capsys.readouterr().out
    for name in ("test-run.mp4", "test-run.gif", "test-run-still.jpg", "test-run-clip.mp4", "test-run-track.wav"):
        assert (Path("media") / name).exists(), name


@needs_ffmpeg
def test_text_only_music_reply_is_logged_billed_and_not_retried(fake, capsys):
    f = fake(fail={"music": ["no-audio"]})
    assert run() == 1
    assert f.count("music") == 1  # never retried automatically
    assert f.count("image") == 0 and f.count("video") == 0
    out = capsys.readouterr()
    assert "only the text '<instrumental>'" in out.err and "Run the same command again" in out.err
    assert "bill: $0.040 this run" in out.out  # the chat ($0.0004) and the reported $0.04
    log = [json.loads(line) for line in (project() / "runs.jsonl").read_text().splitlines()]
    failed = [e for e in log if e.get("status") == "failed"]
    assert len(failed) == 1 and failed[0]["kind"] == "track" and failed[0]["possibly_billed"] is True
    assert failed[0]["cost_usd"] == 0.04 and failed[0]["text"] == "<instrumental>"
    assert failed[0]["stream_shapes"]

    # Running again asks once more, reuses the music prompt, and carries on.
    assert run() == 0
    assert paid(f) == {"chat": 2, "music": 2, "image": 4, "video": 6}


@needs_ffmpeg
def test_every_failed_paid_call_gets_a_log_line(fake):
    f = fake(fail={"image": [500], "video": [503]})
    run()
    log = [json.loads(line) for line in (project() / "runs.jsonl").read_text().splitlines()]
    failed = [e for e in log if e.get("status") == "failed"]
    kinds = sorted(e["kind"] for e in failed)
    assert kinds == ["clip", "still"]
    assert all(e["possibly_billed"] is True for e in failed)
    assert f.count("image") == 4  # the failed still is not retried; the other 3 are made


@needs_ffmpeg
def test_a_refused_call_is_logged_as_not_billed(fake, capsys):
    fake(fail={"chat": [401]})
    assert run() == 1
    log = [json.loads(line) for line in (project() / "runs.jsonl").read_text().splitlines()]
    assert log == [log[0]] and log[0]["possibly_billed"] is False and log[0]["kind"] == "music"
    assert "bill: $0.000" in capsys.readouterr().out


def test_stream_parser_reads_audio_in_content_parts():
    import base64
    from track_visualizer.music import parse_stream
    data = base64.b64encode(b"ID3audio").decode()
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': [{'type': 'text', 'text': '<instrumental>'}, {'type': 'output_audio', 'output_audio': {'data': data}}]}}]})}\n".encode(), b"data: [DONE]\n"]
    chunks, text, _ = parse_stream(lines)
    assert chunks == [data] and text == "<instrumental>"


def test_no_key_is_not_logged_or_billed_as_a_paid_call(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert cli.main(["make", DESC, "--name", "demo", "--stills", "4", "--clips", "4", "--length", "8"]) == 1
    out = capsys.readouterr()
    assert "OPENROUTER_API_KEY is not set" in out.err
    assert not (project() / "runs.jsonl").exists()  # nothing was sent, so nothing was paid or logged
    assert "estimated" not in out.out


def test_a_clip_with_no_key_is_not_blocked_as_possibly_billed(tmp_path, monkeypatch):
    from track_visualizer.clips import Bill, make_clip
    from track_visualizer.mischief import ClientOptions, MischiefError
    from track_visualizer.plan import ClipJob
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    still = tmp_path / "s.jpg"
    still.write_bytes(b"\xff\xd8\xff\xe0 not really a jpeg")
    out = tmp_path / "clip.mp4"
    bill = Bill()
    with pytest.raises(MischiefError, match="OPENROUTER_API_KEY") as err:
        make_clip(ClipJob(still, "push in", 3, "480p", 0), still, out, bill, tmp_path / "runs.jsonl", ClientOptions())
    assert getattr(err.value, "sent", True) is False
    assert not out.with_suffix(".unknown").exists() and bill.total_usd == 0


@needs_ffmpeg
def test_a_job_saved_before_a_crash_is_resumed_not_resubmitted(fake, monkeypatch):
    from track_visualizer import clips
    f = fake()
    real_poll = clips.poll
    dropped = []

    def drop_first(job, opts):
        if not dropped:
            dropped.append(job["id"])
            raise ConnectionError("connection dropped after submit")
        return real_poll(job, opts)

    monkeypatch.setattr(clips, "poll", drop_first)
    assert run() == 0  # the other 5 clips are cut; the dropped one is left for the next run
    assert f.count("video") == 6 and len(list((project() / "clips").glob("*.job.json"))) == 1
    assert run() == 0  # the saved job is polled and downloaded, not submitted again
    assert f.count("video") == 6
    assert not list((project() / "clips").glob("*.job.json"))


@needs_ffmpeg
def test_a_brief_404_on_download_keeps_the_job_and_never_resubmits(fake, monkeypatch):
    from track_visualizer import clips
    from track_visualizer.mischief import MischiefError
    f = fake()
    real_download = clips.download
    failed = []

    def fail_first(job, opts):
        if not failed:
            failed.append(job["id"])
            raise MischiefError("OpenRouter 404 on GET /content: not found", status=404, job=job)
        return real_download(job, opts)

    monkeypatch.setattr(clips, "download", fail_first)
    run()
    assert f.count("video") == 6 and len(list((project() / "clips").glob("*.job.json"))) == 1  # still resumable
    assert run() == 0  # the same job is downloaded, not paid for again
    assert f.count("video") == 6
    assert not list((project() / "clips").glob("*.job.json"))


def test_unsent_clip_error_is_not_a_possible_charge():
    from track_visualizer.music import not_sent
    assert cli.clip_possibly_billed(not_sent("no key")) is False


@needs_ffmpeg
def test_cached_stills_then_missing_key_do_not_log_unsent_clips(fake, monkeypatch):
    from track_visualizer.mischief import ClientOptions
    f = fake()
    assert run("--until", "stills") == 0
    log = project() / "runs.jsonl"
    before = log.read_text()
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(cli, "connect", lambda args: cli.Api(api_key="", base_url=f.base, opts=ClientOptions()))
    assert run() == 1
    assert log.read_text() == before
    assert f.count("video") == 0
