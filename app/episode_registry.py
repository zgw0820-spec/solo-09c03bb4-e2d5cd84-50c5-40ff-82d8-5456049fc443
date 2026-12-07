"""Episode sequence-validation ledger (the "校验记录").

The replay pool is allowed to evict raw trajectory steps under capacity
pressure, and per-episode *pool* bookkeeping (pending steps / fragments) is
dropped together with those steps.  Sequence validation must however survive
eviction for the whole process run:

* an unfinished episode only accepts ``next_index`` (duplicates and gaps are
  rejected with ``EpisodeSequenceError`` -> HTTP 409);
* an episode whose terminal step (``done=true``) was accepted never accepts
  another report (``EpisodeSequenceError`` -> HTTP 409).

The ledger is deliberately separated from :class:`~app.replay.ReplayBuffer`
so that its resident memory stays bounded independently of how many episodes
have had their trajectories evicted: the default backend is an LRU map with a
fixed record cap.  A backend only needs :meth:`ValidationBackend.load`,
:meth:`ValidationBackend.save` and :meth:`ValidationBackend.clear`; a backend
whose read/write fails raises :class:`ValidationStoreError`, which the API
maps to a retryable 503 without committing the step or touching the pool.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from .replay_errors import EpisodeSequenceError, ValidationStoreError

DEFAULT_VALIDATION_MAX_RECORDS = 100_000
MIN_VALIDATION_MAX_RECORDS = 1
MAX_VALIDATION_MAX_RECORDS = 1_000_000


@dataclass(frozen=True)
class EpisodeCheckpoint:
    """Minimal sequence state kept for one episode.

    ``next_index`` is the step index the collector must send next.  It is
    ``step_index_of_last_accepted + 1``.  ``finished`` is true once a
    terminal step (``done=True``) has been accepted.
    """

    next_index: int
    finished: bool = False


@runtime_checkable
class ValidationBackend(Protocol):
    """Storage seam for validation records.

    Implementations may be in-memory LRU maps, SQLite files, etc.  Any
    read/write failure must be reported as :class:`ValidationStoreError`
    (or a subclass) so the service can answer with a retryable error.
    """

    def load(self, episode_id: str) -> EpisodeCheckpoint | None:
        """Return the checkpoint for ``episode_id`` or ``None`` if unknown."""
        ...

    def save(self, episode_id: str, checkpoint: EpisodeCheckpoint) -> None:
        """Insert or replace the checkpoint for ``episode_id``."""
        ...

    def clear(self) -> None:
        """Remove every validation record (used by ``POST /api/reset``)."""
        ...

    def size(self) -> int:
        """Number of records currently retained."""
        ...


class MemoryValidationBackend:
    """Bounded LRU backend backed by an :class:`OrderedDict`.

    The map never grows beyond ``max_records`` entries: when a new record is
    inserted past the cap the least-recently-used record is evicted.  Access
    via :meth:`load` refreshes recency.  This keeps the ledger's resident
    memory O(``max_records``) instead of O(total episodes ever seen).
    """

    def __init__(self, max_records: int = DEFAULT_VALIDATION_MAX_RECORDS) -> None:
        if isinstance(max_records, bool) or not isinstance(max_records, int):
            raise ValueError("max_records must be an integer")
        if not MIN_VALIDATION_MAX_RECORDS <= max_records <= MAX_VALIDATION_MAX_RECORDS:
            raise ValueError(
                f"max_records must be between {MIN_VALIDATION_MAX_RECORDS} and "
                f"{MAX_VALIDATION_MAX_RECORDS}, got {max_records}"
            )
        self.max_records = max_records
        self._records: OrderedDict[str, EpisodeCheckpoint] = OrderedDict()

    def load(self, episode_id: str) -> EpisodeCheckpoint | None:
        checkpoint = self._records.get(episode_id)
        if checkpoint is not None:
            self._records.move_to_end(episode_id)
        return checkpoint

    def save(self, episode_id: str, checkpoint: EpisodeCheckpoint) -> None:
        self._records[episode_id] = checkpoint
        self._records.move_to_end(episode_id)
        while len(self._records) > self.max_records:
            self._records.popitem(last=False)

    def clear(self) -> None:
        self._records.clear()

    def size(self) -> int:
        return len(self._records)

    def unfinished_count(self) -> int:
        return sum(1 for cp in self._records.values() if not cp.finished)

    def entries(self) -> list[tuple[str, EpisodeCheckpoint]]:
        return list(self._records.items())


class EpisodeRegistry:
    """Sequence validation over a pluggable, possibly bounded backend."""

    def __init__(
        self,
        backend: ValidationBackend | None = None,
        *,
        max_records: int = DEFAULT_VALIDATION_MAX_RECORDS,
    ) -> None:
        self._backend: ValidationBackend = backend or MemoryValidationBackend(
            max_records=max_records
        )

    @property
    def backend(self) -> ValidationBackend:
        return self._backend

    @property
    def capacity(self) -> int | None:
        """Bound on retained records, if the backend exposes one."""
        return getattr(self._backend, "max_records", None)

    def size(self) -> int:
        return self._backend.size()

    def unfinished_count(self) -> int:
        counter = getattr(self._backend, "unfinished_count", None)
        if callable(counter):
            return counter()
        return sum(
            1
            for _, cp in getattr(self._backend, "entries", lambda: [])()
            if not cp.finished
        )

    def clear(self) -> None:
        self._backend.clear()

    def accept(
        self, episode_id: str, step_index: int, done: bool
    ) -> EpisodeCheckpoint:
        """Validate one reported step and advance the ledger.

        Raises
        ------
        EpisodeSequenceError
            duplicate / gap / finished-episode continuation (HTTP 409).
        ValidationStoreError
            the record could not be read or written (HTTP 503, retryable);
            no ledger progress is committed by this call when the write
            fails and the caller has not mutated the pool yet.
        """
        try:
            current = self._backend.load(episode_id)
        except ValidationStoreError:
            raise
        except Exception as exc:  # backend-specific I/O failure
            raise ValidationStoreError(
                f"failed to read validation record for episode {episode_id!r}: {exc}"
            ) from exc

        if current is not None:
            if current.finished:
                raise EpisodeSequenceError(
                    f"episode {episode_id!r} is already finished; "
                    f"terminal step_index {current.next_index - 1} was accepted"
                )
            if step_index != current.next_index:
                raise EpisodeSequenceError(
                    f"episode {episode_id!r}: expected step_index "
                    f"{current.next_index}, got {step_index}"
                )

        # A brand-new episode may start at any non-negative index (the
        # collector's declared start); afterwards indices must be consecutive.
        new_checkpoint = EpisodeCheckpoint(
            next_index=step_index + 1,
            finished=bool(done),
        )
        try:
            self._backend.save(episode_id, new_checkpoint)
        except ValidationStoreError:
            raise
        except Exception as exc:  # backend-specific I/O failure
            raise ValidationStoreError(
                f"failed to write validation record for episode {episode_id!r}: {exc}"
            ) from exc
        return new_checkpoint
