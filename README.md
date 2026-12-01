# mischief-track-visualizer

Describe a track, or bring your own, and get a 16:9 music video cut on the beat. A chat model writes the music prompt, Lyria 3 makes a 30 second track, the chat model listens to what came back (tempo, brightness, where it gets loud) and plans 4 to 6 stills, an image model draws them, [tbc/mischief-1](https://openrouter.ai/tbc/mischief-1) animates them into short clips, and ffmpeg cuts every clip on the kick. All on one OpenRouter key.

![The test-run cut: one still, one mischief clip, cut on the beat of a Lyria track](media/test-run.gif)

The GIF has no sound: watch [media/test-run.mp4](media/test-run.mp4). It is `visualizer test-run`, the smallest paid run: one still and one clip, so the clip repeats. A full run uses 5 stills and 20 clips.

A 30 second video from 5 stills and 20 clips costs about $1.04. You can run the whole pipeline for free first with `--mock`.

It is built on [mischief-beat-cutter](https://github.com/ZakKrevitt/mischief-beat-cutter), which takes a track and your own photos. Use that one when you already have the pictures; use this one when you want the pictures planned from the music.

## Copy for AI

```text
Build a track visualizer in this project on OpenRouter: the user brings a track or describes
one, and gets a 16:9 video whose clips cut on the beat.
Use https://github.com/ZakKrevitt/mischief-track-visualizer as the reference implementation,
especially src/track_visualizer/mischief.py (copy it in as-is), guard.py, director.py,
clips.py, beats.py, render.py and AGENTS.md (the API facts and limits).
Steps:
1. Track: the user uploads one, or a chat model turns their description into a music prompt
   (name the tempo and ask for the kick from the first bar, so the beat grid is clean) and
   google/lyria-3-clip-preview makes a 30 s clip ($0.04). Lyria streams base64 audio in
   choices[0].delta.audio.data: decode each chunk on its own, join the bytes, and name the
   container from its magic bytes (it returned MP3 when asked for pcm16).
2. Beats: detect beats with librosa, tracking onsets below 250 Hz so the kick sets the grid,
   and pick the loudest window of whole bars. A track with no beat fails here, for free.
3. Visuals: a chat model reads the track (BPM, brightness, energy by quarter) and the
   description, and writes 4 to 6 scenes, each with 3 motion prompts, as JSON. Check the
   JSON before paying for anything that depends on it. Put each scene into one shared style
   line and make the stills with google/gemini-3-pro-image through /api/v1/chat/completions
   (modalities ["image","text"], image_config {"aspect_ratio":"16:9"}, about $0.14 each).
4. Clips: spread N clips across the stills, walking each still's own motion prompts,
   3 s at 480p with tbc/mischief-1 ($0.015 each).
5. Cut: ffmpeg cuts on beats, rounding each cut to the 30 fps output grid and trimming each
   segment to an exact frame count so the edit never drifts, then muxes the track.
mischief limits: image to video only, every clip needs a start image AND a prompt.
16:9 only (other shapes are center-cropped), 3 or 5 s, 480p (832x480) or 720p (1280x720),
16 fps, no audio, no last_frame, seed not repeatable. The async video API: POST
/api/v1/videos, poll the returned polling_url until status is completed, then download
/api/v1/videos/{id}/content?index=0 within 24 hours.
Before writing code, check the current model ids, parameters and prices; do not trust ids
from memory (GET /api/v1/models, GET /api/v1/videos/models).
Read the key from OPENROUTER_API_KEY in .env and never hardcode it. Run at most 3 video jobs
at once, and stop a batch on 401, 402 or 403, after 3 submit failures in a row from 5xx,
network errors or 429, or after 5 submit failures that may have been billed. Save each job
id as soon as it is submitted, and cache every paid output by a hash of its inputs so a
rerun never pays twice. Show the cost and wall time of every call and the total. Never retry
a paid request automatically.
```

## Quickstart

You need Python 3.10 or newer and ffmpeg (`brew install ffmpeg` or `apt install ffmpeg`).

```bash
git clone https://github.com/ZakKrevitt/mischief-track-visualizer && cd mischief-track-visualizer
python -m venv .venv && source .venv/bin/activate
pip install -e .
git config core.hooksPath .githooks   # turns on the pre-push key check
cp .env.example .env                  # then paste your key from openrouter.ai/settings/keys
```

Then:

```bash
visualizer make "late night drive through a neon city" --mock         # free: every step on a fake OpenRouter
visualizer make "late night drive through a neon city" --dry-run      # free: each paid step and its cost
visualizer make "late night drive through a neon city" --until plan   # about $0.05: the track and the still prompts
visualizer make "late night drive through a neon city"                # about $1.04: the whole video
```

The video lands in `projects/late-night-drive-through-a-neon/cut.mp4`, with `cut.gif` (the first 8 s) and `cut.json` (which still, prompt and clip is in every segment). Stopping after the plan is the cheap way to read every still prompt and motion prompt before paying for pictures. The same command carries on from there.

Bring your own track (it must be yours or licensed):

```bash
visualizer make --track my-song.mp3 "deep sea creatures, slow and glowing"
visualizer analyze my-song.mp3                                         # free: BPM and the window it would cut
```

## What it does

1. **Track.** A chat model turns your description into a music prompt that names the tempo and asks for a kick on every beat from the first bar, so the beat tracker gets a clean grid. Lyria 3 makes a 30 s clip. Skip both with `--track`, or skip the chat with `--music-prompt "..."`.
2. **Beats** (free). librosa tracks onsets below 250 Hz, so the kick sets the grid, and the loudest stretch of whole bars that fits `--length` becomes the cut. A track with no beat fails here, before anything else is spent.
3. **Plan.** The chat model gets the track's BPM, whether it sounds dark, warm or bright, and its energy by quarter, plus your description. It writes `--stills` scenes (4 to 6, default 5), each with 3 motion prompts. The reply is checked before any picture is paid for: fewer than 4 usable scenes stops the run.
4. **Stills.** Every scene goes into one shared style, from `prompts/style.txt` (a neon cosmic gig poster). `--style "..."` pins another style; `--style auto` lets the chat model write one to match the track.
5. **Clips.** `--clips` (default 20) clips of 3 s at 480p, spread across the stills, each still walking through its own motions, three at a time.
6. **Cut.** A cut every 2 beats, and every beat on the loudest bars (`--steady` turns that off). Each cut time is rounded to the 30 fps output grid and each segment trimmed to an exact frame count, so the picture stays on the beat to the end.

Options worth knowing:

```bash
visualizer make "..." --length 20 --start 4        # a 20 s cut starting near 0:04
visualizer make "..." --stills 6 --clips 30        # more variety
visualizer make "..." --duration 5 --resolution 720p
visualizer make "..." --bpm 140                    # tempo hint if detection locks to half or double
```

## Paying once

Every paid output is saved under `projects/<name>/`, named by a hash of what made it, so running the same command again pays only for what is missing. Asking for more clips pays for the new ones only. A clip's job id is saved the moment it is submitted, so an interrupted run picks the job up instead of paying again. If a submit fails without a clear answer, such as a timeout, the clip is counted as paid and is not submitted again until you check your [OpenRouter activity](https://openrouter.ai/activity) and delete its `.unknown` file in `clips/`.

A batch of clips stops on a bad key or no credits, after 3 server errors in a row, or after 5 submits that may have been charged. Every call prints its cost and wall time, the run prints the total, and every paid call is logged to `projects/<name>/runs.jsonl`.

## What it costs

| Step | Model | Cost |
| --- | --- | --- |
| Music prompt and visual plan | google/gemini-3.5-flash-lite | well under a cent each |
| A 30 s track | google/lyria-3-clip-preview | $0.04 |
| One still | google/gemini-3-pro-image | about $0.14 |
| One clip, 3 s at 480p | tbc/mischief-1 | $0.015 |
| A 30 s video: track, 5 stills, 20 clips | | about $1.04 |

Prices from OpenRouter on 2026-12-01. The stills are most of the bill; `--stills 4` is the cheapest look.

## When not to use it

mischief makes fast, cheap drafts: 3 or 5 seconds, 16:9, up to 720p, no audio. That suits a cut made of many short shots. It does not do portrait output (crop the finished cut instead), lip sync, or long continuous shots. Generated music may come with its own terms of use: check them before you publish.

## Layout

```text
src/track_visualizer/mischief.py   the mischief client, copied as-is from mischief-beat-cutter
src/track_visualizer/director.py   the chat model: music prompt, track features, visual plan, all checked
src/track_visualizer/guard.py      when to stop a batch of paid submits
src/track_visualizer/clips.py      makes one clip without ever paying twice, and the bill
src/track_visualizer/beats.py      beat tracking and the cut window (from beat-cutter)
src/track_visualizer/plan.py       which clip goes on which beat (from beat-cutter)
src/track_visualizer/render.py     ffmpeg: stills, the cut, the GIF (from beat-cutter)
src/track_visualizer/music.py      Lyria 3 (from beat-cutter)
src/track_visualizer/stills.py     the image model (from beat-cutter)
src/track_visualizer/fake.py       a fake OpenRouter for --mock and the tests
src/track_visualizer/cli.py        the visualizer command
prompts/                           the shared still style and fallback motions
tests/                             offline tests
AGENTS.md                          API facts and rules for coding agents
PROMPT.md                          the Copy for AI prompt
```

## Keys

The key lives only in `.env`, which git ignores. With `git config core.hooksPath .githooks`, a pre-push hook refuses to push anything that looks like a key, in the files or in history. Run it by hand with `bash scripts/check-keys.sh`.

## Tests

```bash
pip install -e '.[dev]' && pytest
```

The tests run offline and cost nothing. They run every step against a fake OpenRouter on localhost (chat, a Lyria-shaped stream, images and the async video API), check that a rerun sends nothing, that bad plans are never drawn, that a 402 stops the stills, that server errors stop the clip batch and block resubmits, and that the cut is frame-exact.

## License

MIT
