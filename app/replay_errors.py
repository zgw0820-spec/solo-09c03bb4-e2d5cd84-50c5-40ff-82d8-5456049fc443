"""Exception types shared by the replay buffer and its validation ledger."""

from __future__ import annotations


class EpisodeSequenceError(ValueError):
    """A reported step violates the per-episode sequence contract.

    Duplicate step index, skipped index, or a report after the terminal
    step.  The API maps this to HTTP 409; the offending step is neither
    stored nor used to trigger eviction.
    """


class ValidationStoreError(RuntimeError):
    """The episode validation record could not be read or written.

    This is a transient / infrastructure-style failure (e.g. a failing
    storage backend or I/O error).  The API maps it to HTTP 503 with
    ``retryable: true``.  The failed step is not committed to the pool and
    previous progress / fragments are preserved; retrying the same report
    is safe.
    """
