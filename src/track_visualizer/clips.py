"""Makes mischief clips without ever paying twice, and keeps the bill.

make_clip is beat-cutter's clip maker (src/beat_cutter/cli.py), with one change: a failed
submit is marked with `phase = "submit"` and `may_be_billed`, so the batch guard can count it.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from .mischief import ClientOptions, MischiefError, download, poll, submit
from .music import not_sent
from .plan import ClipJob


class Bill:
    """What this run cost, added up across threads. Reported cost when known, the price table otherwise."""

    def __init__(self) -> None:
        self._total = 0.0
        self.estimated = False  # True once any line had no reported cost
        self._lock = threading.Lock()

    def add(self, usd: float, estimated: bool = False) -> None:
        with self._lock:
            self._total = round(self._total + usd, 4)
            self.estimated = self.estimated or estimated

    @property
    def total_usd(self) -> float:
        return self._total

    def describe(self) -> str:
        return f"${self._total:.3f}" + (" (some lines estimated: check openrouter.ai/activity)" if self.estimated else "")


def append_log(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **entry}
    with path.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def make_clip(job: ClipJob, still: Path, out: Path, bill: Bill, log: Path, opts: ClientOptions) -> None:
    """Makes one mischief clip. The job is saved as soon as the submit returns, so an
    interrupted run resumes polling on the next start instead of paying again."""
    pending = out.with_suffix(".job.json")
    if not (opts.api_key or os.environ.get("OPENROUTER_API_KEY")):
        # Checked here, not left to submit(): without it the clip would be marked as possibly billed and blocked.
        raise not_sent("OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key.")
    started = time.monotonic()
    if pending.exists():
        job_obj = json.loads(pending.read_text())  # paid for in an earlier run: not added to this run's bill
        resumed = True
    else:
        resumed = False
        try:
            job_obj = submit(still, job.prompt, job.duration, job.resolution, opts=opts)
        except MischiefError as err:
            if err.status is not None and 400 <= err.status < 500:
                err.phase, err.may_be_billed = "submit", False  # rejected at submit: free
                raise
            unclear(out, bill, job.estimated_cost_usd, err)
        except Exception as err:  # noqa: BLE001 - timeout or dropped connection
            unclear(out, bill, job.estimated_cost_usd, err)
        pending.write_text(json.dumps(job_obj))
    try:
        finished = poll(job_obj, opts)
    except MischiefError as err:
        if err.job and err.job.get("status") in ("failed", "cancelled", "expired"):
            pending.unlink(missing_ok=True)  # terminal, not billed: the next run submits a fresh job
        elif not resumed:
            bill.add(job.estimated_cost_usd, estimated=True)  # may finish and bill; counted here, not again on resume
        raise
    except Exception:  # dropped connection or timeout after the retries: the job may still finish and bill
        if not resumed:
            bill.add(job.estimated_cost_usd, estimated=True)
        raise
    try:
        pending.write_text(json.dumps(finished))  # keeps expires_at for a resumed download
    except Exception:
        if not resumed:
            bill.add(job.estimated_cost_usd, estimated=True)
        raise
    try:
        video = download(finished, opts)
    except MischiefError as err:
        # 410 only: download() also raises 410 itself once expires_at has passed. A 404 alone can be brief,
        # so it keeps the job file: dropping it would pay for a clip a later run can still download.
        if err.status == 410:
            pending.unlink(missing_ok=True)  # completed and billed, but the 24 h link expired
            if not resumed:
                bill.add(job.estimated_cost_usd, estimated=True)
            raise MischiefError(f"{out.stem} finished but its download link expired; the next run makes it again "
                                "as a new paid clip.", status=err.status) from err
        if not resumed:
            bill.add(job.estimated_cost_usd, estimated=True)
        raise
    except Exception:
        if not resumed:
            bill.add(job.estimated_cost_usd, estimated=True)
        raise
    cost = (finished.get("usage") or {}).get("cost")
    cost = float(cost) if isinstance(cost, (int, float)) else None
    if not resumed:
        bill.add(job.estimated_cost_usd if cost is None else cost, estimated=cost is None)
    tmp = out.with_suffix(".part")
    tmp.write_bytes(video)
    tmp.replace(out)
    pending.unlink(missing_ok=True)
    append_log(log, {"kind": "clip", "key": job.key, "still": job.photo.name, "prompt": job.prompt,
                     "duration": job.duration, "resolution": job.resolution, "job_id": finished.get("id"),
                     "cost_usd": cost, "estimated_cost_usd": job.estimated_cost_usd,
                     "wall_time_s": round(time.monotonic() - started, 1)})
    amount = f"${job.estimated_cost_usd:.3f} estimated" if cost is None else f"${cost:.3f}"
    print(f"  clip {job.key}: {amount}, {time.monotonic() - started:.1f} s" + (" (resumed; no new charge)" if resumed else ""))


def unclear(out: Path, bill: Bill, estimate_usd: float, err: Exception) -> None:
    """A submit that failed without a clear rejection may still have started a paid job.
    Count it, and block automatic resubmits of this clip until the user checks."""
    bill.add(estimate_usd, estimated=True)
    out.with_suffix(".unknown").write_text(f"{type(err).__name__}: {err}\n")
    e = MischiefError(f"Submit for {out.stem} failed without a clear answer ({err}). It may have been charged; "
                      f"this clip will not be resubmitted until you delete {out.with_suffix('.unknown')}.",
                      status=getattr(err, "status", None))
    e.phase, e.may_be_billed = "submit", True
    raise e from err
