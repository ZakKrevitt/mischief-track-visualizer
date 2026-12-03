# AGENTS.md

Notes for coding agents working in this repo or copying parts of it into another project.

## What this repo is

A command-line tool: a description or a track in, a 16:9 music video cut on the beat out. It is one of the mischief starter kits, written in Python because librosa does the beat tracking. It grew out of [mischief-beat-cutter](https://github.com/ZakKrevitt/mischief-beat-cutter), which needs your own photos; this one plans and draws the pictures from the music.

- `src/track_visualizer/mischief.py` is beat-cutter's port of the template's `src/mischief.ts`, copied byte for byte (its `USER_AGENT` still says `mischief-beat-cutter`). Change it in the template first, then port it.
- `beats.py`, `plan.py`, `render.py` and `stills.py` are beat-cutter's, unchanged. `music.py` is beat-cutter's plus `NoAudioError` and audio read from content parts (see below). Fixes to them belong in beat-cutter too.
- New here: `director.py` (the chat model's jobs and their checks), `guard.py` (the batch guard), `clips.py` (beat-cutter's clip maker, now marking submit failures for the guard), `fake.py` and `cli.py`.

## The models

Checked against the OpenRouter models API on 2026-12-01. Check again before relying on them: `GET /api/v1/models`, `GET /api/v1/videos/models`.

| Use | Model | Endpoint | Price | Status |
| --- | --- | --- | --- | --- |
| Clips | `tbc/mischief-1` | `POST /api/v1/videos`, async | 0.5 cents per second at 480p, 1 cent at 720p | Tested (beat-cutter: 40 of 40 clips, $0.015 each) |
| Music | `google/lyria-3-clip-preview` | `/api/v1/chat/completions`, `stream: true`, `modalities: ["text","audio"]`; the CLI omits `audio.format` | $0.04 per 30 s clip (the models list says 0; the price is in the description) | Tested in beat-cutter: returned MP3 (including a probe that requested pcm16), `usage.cost` $0.04 in the stream |
| Stills | `google/gemini-3-pro-image` | `/api/v1/chat/completions`, `modalities: ["image","text"]`, `image_config.aspect_ratio: "16:9"` | about $0.14 | Tested 2026-12-01 in the other kits ($0.138) |
| Director | `google/gemini-3.5-flash-lite` | `/api/v1/chat/completions`, `response_format: {"type":"json_object"}` | $0.30 per million input tokens, $2.50 per million output | Untested with a key in this kit |

Override the director with `CHAT_MODEL` in `.env`.

## How a run works

1. **Music prompt** (`director.music_request`, `parse_music_plan`): JSON `{prompt, bpm}`. The prompt must name a tempo and a kick from the first bar. Cached in `music-plan.json` by a hash of model, system prompt and description.
2. **Track** (`music.generate_track`): saved as `track-<hash of prompt>.<ext>`. Headerless PCM is wrapped as 48 kHz stereo WAV and its length checked; a failed check keeps the paid bytes as `.pcm` and refuses to pay again until they are converted.
3. **Beats** (`beats.analyze`, `choose_window`): free, and first, so a track with no beat stops before any picture is paid for.
4. **Plan** (`director.track_features`, `plan_request`, `parse_visual_plan`): the chat model gets BPM, a brightness word from the spectral centroid (dark under 1.5 kHz, warm under 3 kHz, bright above) and loudness by quarter of the window. It returns `{title, scenes: [{scene, motions}]}` (plus `style` with `--style auto`). The parser keeps the first N usable scenes, drops blank, duplicate and overlong ones, fills missing motions from `prompts/motions.txt`, and fails below 4 scenes. Cached as `plan-<hash>.json`, keyed by model, both prompts and the features, so a different track or description gets a new plan.
5. **Stills**: `style.replace("{scene}", scene)`, named by a hash of model and full prompt, 3 at a time. The raw image is saved before the crop to 1280x720, so a failed crop is finished on the next run without paying again. A 401, 402 or 403 stops the rest.
6. **Clips** (`cli.plan_jobs`, `clips.make_clip`): clip i uses still `i % n` and that still's motion `(i // n) % len(motions)`. Keys are beat-cutter's (hash of still bytes, prompt, duration, resolution, take).
7. **Cut** (`plan.plan_cut`, `render.render_cut`): beat-cutter's frame-exact cut, unchanged.

## Rules for code here

- Every POST is a paid call. Never retry one automatically. Polls and downloads are retried on 429, 5xx and network errors only.
- Check every chat reply before anything paid depends on it.
- Save a clip's job to `<key>.job.json` the moment the submit returns. A submit that fails with a 5xx or network error may have started a paid job: it goes on the bill as an estimate, and `<key>.unknown` blocks that clip until the user deletes the file. A 4xx at submit is free.
- At most 3 clips in flight. Stop the batch when `BatchGuard.failed(err)` says so: 401, 402 or 403 (or no key); 3 submit failures in a row from 5xx, network or 429; or 5 possibly billed submit failures in the batch.
- Print the cost and wall time of every call and the run's total; mark estimates. Log every paid call to `projects/<name>/runs.jsonl`, failed ones too, with `status: "failed"` and `possibly_billed` (false only for a clear 4xx refusal or a job that ended failed, cancelled or expired). An error raised before anything is sent (no key, empty prompt) is marked with `music.not_sent` and gets no line and no bill entry. A clip checks for the key itself, because `submit()` would otherwise fail without a status and the clip would be blocked as possibly billed.
- The key comes from `OPENROUTER_API_KEY` in `.env`. The clients only send it to openrouter.ai.
- Scenes must not ask for text, real people, brands or named artworks; the style line must not name an artist.

## mischief limits that shape this kit

- Image to video only, and every clip needs a prompt: that is why the stills exist.
- 16:9 only; other shapes are centre-cropped. 3 or 5 s, 16 fps, no audio, no `last_frame`, seed not repeatable.
- Download links expire 24 hours after a job finishes. Only a 410 (or a passed `expires_at`, which `download()` reports as 410) drops a finished clip's job file; a 404 alone can be brief, so it keeps the file and the next run downloads the same job.

## Extending

- Another look: edit `prompts/style.txt` (keep the `{scene}` slot), or pass `--style`.
- Different pacing: `cut_lengths` in `plan.py` sees only beat times and loudness.
- Richer listening: `track_features` is the only place the chat model learns about the audio. Add a feature there and mention it in `TrackFeatures.describe`; it changes the plan cache key, as it should.
- Final takes of the best shots: Seedance on OpenRouter (`bytedance/seedance-2.0`) takes the same start frame and prompt, 4 to 15 s, about $0.76 for 5 s at 720p.
- Tests stay offline: `fake.py` answers chat, Lyria, image and video calls with real files, and accepts injected failures per kind.

## What broke or surprised

- The plan cache key has to include the track's features, not only the description: the same description over a new track should get new pictures.
- First paid attempt (2026-12-01): Lyria 3 answered the director's music prompt with only the text `<instrumental>` and no audio (in beat-cutter it had sent that text with the audio). The kit raised the error but logged nothing, though the call was probably billed. Now `NoAudioError` carries the reported cost, the text and the shape of each stream event (keys only), all of it goes into `runs.jsonl`, and the run stops with "run the same command again". It is deliberately not retried automatically: the call may have been billed, and rerunning the command is the retry (it pays for nothing else twice). The parser also reads audio from `content` parts now, in case the audio moved there.
