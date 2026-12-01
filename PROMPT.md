# Copy for AI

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
