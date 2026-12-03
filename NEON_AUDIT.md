# Neon audit fixes, 2 December 2026

These fixes preserve the committed demo media and existing saved outputs. No paid provider calls were made during verification.

| Finding | Frequency (1–10) | Impact (1–10) | Score | Finding addressed |
| --- | --- | --- | --- | --- |
| 98 | 7 | 3 | 21 | Individual mischief clip calls never print their cost or wall time. |
| 99 | 4 | 4 | 16 | A pre-send clip error (not_sent, e.g. missing OPENROUTER_API_KEY) is logged to runs.jsonl as failed and possibly_billed. |
| 100 | 3 | 3 | 9 | AGENTS.md documents Lyria requests as sending audio: {"format":"pcm16"}, but the shipped code omits it. |

Verification: 64 Python tests passed. Tests use local fixtures or mocked provider responses. Existing demo artifacts are unchanged.
