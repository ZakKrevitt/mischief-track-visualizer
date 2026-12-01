"""A port of createBatchGuard from mischief-template's src/mischief.ts.

One guard per batch of paid submits. It says stop when:
  - a request is refused for the key or the account (401, 402, 403, or no key): every
    other request would fail the same way;
  - 3 submits in a row failed with a 5xx, a network error or a 429: OpenRouter is having
    a bad time, and each 5xx or network failure may still have started a paid job;
  - 5 submits in the batch failed in a way that may have been billed.

The caller marks a failure as a submit failure, and says whether it may have been billed,
by setting `phase = "submit"` and `may_be_billed` on the exception (clips.make_clip does).
"""

from __future__ import annotations

import threading

from .mischief import MischiefError

STOP_STATUSES = (401, 402, 403)


def should_stop_batch(err: BaseException) -> bool:
    """No key, bad key, no credits, or forbidden."""
    status = getattr(err, "status", None)
    return status in STOP_STATUSES or "OPENROUTER_API_KEY" in str(err)


class BatchGuard:
    def __init__(self, server_errors_in_row: int = 3, may_be_billed_total: int = 5) -> None:
        for name, value in (("server_errors_in_row", server_errors_in_row), ("may_be_billed_total", may_be_billed_total)):
            if not isinstance(value, int) or value < 1:
                raise MischiefError(f"{name} must be a whole number of 1 or more, got {value}.")
        self._in_row_limit = server_errors_in_row
        self._total_limit = may_be_billed_total
        self._in_row = 0
        self._may_be_billed = 0
        self._stopped = False
        self._lock = threading.Lock()

    def succeeded(self) -> None:
        """A clip finished (or submitted fine): the run of server errors is broken."""
        with self._lock:
            self._in_row = 0

    def failed(self, err: BaseException) -> bool:
        """A clip failed. Returns True when the batch should stop."""
        with self._lock:
            if should_stop_batch(err):
                self._stopped = True
            elif getattr(err, "phase", None) == "submit":
                billed = bool(getattr(err, "may_be_billed", False))
                if billed:
                    self._may_be_billed += 1
                    if self._may_be_billed >= self._total_limit:
                        self._stopped = True
                if billed or getattr(err, "status", None) == 429:
                    self._in_row += 1
                    if self._in_row >= self._in_row_limit:
                        self._stopped = True
            return self._stopped

    @property
    def stopped(self) -> bool:
        return self._stopped
