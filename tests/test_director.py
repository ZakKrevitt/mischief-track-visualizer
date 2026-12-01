"""The batch guard and the chat model's replies, offline."""

from __future__ import annotations

import pytest

from track_visualizer.director import (
    MIN_STILLS, TrackFeatures, energy_arc, parse_json_object, parse_music_plan, parse_visual_plan, plan_request,
    style_template,
)
from track_visualizer.guard import BatchGuard
from track_visualizer.mischief import MischiefError

MOTIONS = ["fallback push in", "fallback orbit", "fallback tilt", "fallback zoom"]
FEATURES = TrackFeatures(bpm=128, seconds=29.9, brightness="bright", arc=["quiet", "building", "loud", "loud"])


def submit_error(status=None, billed=False):
    e = MischiefError("submit failed", status=status)
    e.phase, e.may_be_billed = "submit", billed
    return e


# The guard, ported from createBatchGuard


def test_guard_stops_on_key_and_credit_errors():
    for status in (401, 402, 403):
        assert BatchGuard().failed(MischiefError("no", status=status))
    assert BatchGuard().failed(MischiefError("OPENROUTER_API_KEY is not set."))


def test_guard_stops_after_three_server_errors_in_a_row():
    g = BatchGuard()
    assert not g.failed(submit_error(503, billed=True))
    assert not g.failed(submit_error(None, billed=True))  # network error
    assert g.failed(submit_error(429))
    assert g.stopped


def test_a_success_breaks_the_run_but_the_total_still_counts():
    g = BatchGuard()
    for _ in range(4):
        assert not g.failed(submit_error(502, billed=True))
        g.succeeded()
    assert g.failed(submit_error(502, billed=True))  # the fifth possibly billed submit


def test_free_rejections_and_job_failures_do_not_stop_the_batch():
    g = BatchGuard()
    for _ in range(10):
        assert not g.failed(submit_error(400))
        assert not g.failed(MischiefError("job failed: provider error"))


def test_guard_limits_must_be_whole_numbers():
    with pytest.raises(MischiefError):
        BatchGuard(server_errors_in_row=0)


# The music prompt


def test_music_plan_reads_prompt_and_bpm():
    m = parse_music_plan({"prompt": "Driving techno at 132 BPM, kick from the first bar.", "bpm": 132})
    assert m.bpm == 132 and "kick" in m.prompt


def test_music_plan_falls_back_to_the_bpm_in_the_prompt():
    assert parse_music_plan({"prompt": "Lo-fi house, 118 BPM, kick on every beat."}).bpm == 118


def test_music_plan_without_prompt_or_tempo_fails():
    with pytest.raises(MischiefError, match="no music prompt"):
        parse_music_plan({"bpm": 120})
    with pytest.raises(MischiefError, match="tempo"):
        parse_music_plan({"prompt": "something slow"})


# The visual plan


def scene(text, motions=("push in", "orbit", "tilt")):
    return {"scene": text, "motions": list(motions)}


def test_plan_keeps_the_asked_count_and_drops_duplicates_and_blanks():
    data = {"title": "T", "scenes": [scene("a comet"), scene("A comet"), scene(""), scene("a moth"), scene("a robot"),
                                     scene("a whale"), scene("an eye"), scene("a tower")]}
    plan = parse_visual_plan(data, 5, "Neon poster. {scene}", MOTIONS)
    assert [s.scene for s in plan.scenes] == ["a comet", "a moth", "a robot", "a whale", "an eye"]
    assert plan.still_prompts()[0] == "Neon poster. a comet"


def test_plan_with_too_few_scenes_fails_before_any_still():
    with pytest.raises(MischiefError, match=f"at least {MIN_STILLS}"):
        parse_visual_plan({"scenes": [scene("a"), scene("b"), scene("c")]}, 5, "{scene}", MOTIONS)


def test_missing_or_overlong_motions_fall_back():
    data = {"scenes": [{"scene": "a"}, scene("b", ["x" * 500]), scene("c", [3, "glide left"]), scene("d")]}
    plan = parse_visual_plan(data, 4, "{scene}", MOTIONS)
    assert plan.scenes[0].motions == MOTIONS[:3]
    assert plan.scenes[1].motions == MOTIONS[1:4]
    assert plan.scenes[2].motions == ["glide left"]


def test_auto_style_comes_from_the_model_and_gets_a_scene_slot():
    data = {"title": "T", "style": "Flat neon poster, halftone grain.", "scenes": [scene(x) for x in "abcd"]}
    plan = parse_visual_plan(data, 4, None, MOTIONS)
    assert plan.still_prompts()[1].startswith("b\n\nFlat neon poster, halftone grain.")
    assert "No text" in plan.style
    with pytest.raises(MischiefError, match="no style line"):
        parse_visual_plan({"scenes": [scene(x) for x in "abcd"]}, 4, None, MOTIONS)


def test_plan_request_names_count_track_and_style():
    system, user = plan_request(FEATURES, "a night drive", 5, "# comment\nNeon poster. Scene: {scene}")
    assert "exactly 5 scenes" in system and "Neon poster. Scene:" in system and "{scene}" not in system
    assert "128 BPM" in user and "quiet, building, loud, loud" in user and "a night drive" in user
    system, _ = plan_request(FEATURES, None, 4, None)
    assert "shared style line" in system
    with pytest.raises(MischiefError):
        plan_request(FEATURES, None, 7, None)


def test_json_is_read_from_fenced_or_chatty_replies():
    assert parse_json_object('Sure!\n```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('Here: {"a": {"b": 2}} done') == {"a": {"b": 2}}
    with pytest.raises(MischiefError, match="did not return JSON"):
        parse_json_object("no json here")


def test_energy_arc_and_style_template():
    assert energy_arc([0.1] * 8 + [0.5] * 8 + [0.9] * 16) == ["quiet", "building", "loud", "loud"]
    assert energy_arc([0.5] * 16) == ["loud"] * 4
    assert style_template("A {scene} B") == "A {scene} B"
