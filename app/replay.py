"""Replay buffer and sampling logic for cooling-station shift changes.

The collector reports each step of a cooling-station episode:

    episode_id, step_index, chiller_mode,
    temp_before, temp_after, reward, done

Episodes may interleave freely.  Fragments are built independently per
episode, from the earliest step that has not yet been committed:

* four consecutive steps of the same episode -> one fragment;
* if the terminal step (`done=true`) arrives before four steps are gathered,
  the fragment stops at the terminal step (length 1..3);
* steps of different episodes are never mixed.

Each fragment gets a unique id and starts with weight 1.0.  Capacity is
counted in raw steps; when full, the oldest steps are evicted in arrival
order, and any fragment that loses a step disappears from the pool.
"""

from __future__ import annotations

import itertools
import random
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from .episode_registry import (
    DEFAULT_VALIDATION_MAX_RECORDS,
    EpisodeRegistry,
    MemoryValidationBackend,
    ValidationBackend,
)
from .replay_errors import EpisodeSequenceError, ValidationStoreError

__all__ = [
    "FRAGMENT_LEN",
    "EpisodeSequenceError",
    "ValidationStoreError",
    "EpisodeRegistry",
    "MemoryValidationBackend",
    "ValidationBackend",
    "ReplayBuffer",
]

FRAGMENT_LEN = 4
INITIAL_WEIGHT = 1.0
ERROR_WEIGHT_BASE = 0.01


@dataclass
class Step:
    episode_id: str
    step_index: int
    chiller_mode: Any
    temp_before: float
    temp_after: float
    reward: float
    done: bool
    arrival_seq: int
    fragment_id: int | None = None

    def as_trajectory_item(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "chiller_mode": self.chiller_mode,
            "temp_before": self.temp_before,
            "temp_after": self.temp_after,
            "reward": self.reward,
            "done": self.done,
        }


@dataclass
class Fragment:
    fragment_id: int
    episode_id: str
    start_step: int
    steps: list[Step]
    weight: float = INITIAL_WEIGHT
    weight_updated_at: int | None = None

    def trajectory(self) -> list[dict[str, Any]]:
        return [s.as_trajectory_item() for s in self.steps]


@dataclass
class EpisodeState:
    """Pool-only bookkeeping for one episode's not-yet-fragmented steps.

    Sequence authority (expected next index / finished flag) lives in the
    :class:`~app.episode_registry.EpisodeRegistry`, which survives trajectory
    eviction.  This object is dropped as soon as the episode has no pending
    steps and no fragment left in the pool.
    """

    episode_id: str
    pending: list[Step] = field(default_factory=list)


class ReplayBuffer:
    """Thread-safe FIFO replay buffer with weighted fragment sampling."""

    MAX_CAPACITY = 100_000

    def __init__(
        self,
        capacity: int = 100_000,
        *,
        registry: EpisodeRegistry | None = None,
        validation_backend: ValidationBackend | None = None,
        validation_max_records: int = DEFAULT_VALIDATION_MAX_RECORDS,
    ) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise ValueError("capacity must be an integer")
        if not 1 <= capacity <= self.MAX_CAPACITY:
            raise ValueError(
                f"capacity must be between 1 and {self.MAX_CAPACITY}, got {capacity}"
            )
        self.capacity = capacity
        self._lock = threading.RLock()
        self._step_seq = itertools.count(1)
        self._fragment_seq = itertools.count(1)
        self._records: deque[Step] = deque()  # every in-pool step, by arrival
        self._episodes: dict[str, EpisodeState] = {}
        self._fragments: dict[int, Fragment] = {}
        self._fragment_count_by_episode: dict[str, int] = {}
        # Sequence validation ledger, independent of capacity eviction.  Its
        # default LRU backend bounds resident memory by validation_max_records
        # instead of growing with the number of episodes ever (or evicted).
        if registry is not None:
            self.registry = registry
        else:
            backend = validation_backend or MemoryValidationBackend(
                max_records=validation_max_records
            )
            self.registry = EpisodeRegistry(backend)
        self._next_frag_id = 1
        self._stats: dict[str, int] = {
            "steps_received": 0,
            "steps_evicted": 0,
            "fragments_created": 0,
            "fragments_evicted": 0,
            "batches_drawn": 0,
            "fragments_sampled": 0,
            "errors_reported": 0,
            "weights_updated": 0,
            "errors_skipped": 0,
            "sequence_conflicts": 0,
            "validation_store_errors": 0,
        }

    # ------------------------------------------------------------------ ingest
    def add_step(
        self,
        episode_id: str,
        step_index: int,
        chiller_mode: Any,
        temp_before: float,
        temp_after: float,
        reward: float,
        done: bool = False,
    ) -> dict[str, Any]:
        """Accept one collector step and return a per-step acknowledgment."""
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError("episode_id must be a non-empty string")
        if isinstance(step_index, bool) or not isinstance(step_index, int):
            raise ValueError("step_index must be an integer")
        if step_index < 0:
            raise ValueError("step_index must be >= 0")

        with self._lock:
            # Sequence authority first, and BEFORE any pool mutation: a
            # conflict (409) or a validation-store failure (503 retryable)
            # must leave the records, eviction counters and fragments exactly
            # as they were.  The ledger survives trajectory eviction, so the
            # checks below keep working after every old step of an episode
            # has aged out of the pool.
            try:
                self.registry.accept(episode_id, step_index, bool(done))
            except EpisodeSequenceError:
                self._stats["sequence_conflicts"] += 1
                raise
            except ValidationStoreError:
                self._stats["validation_store_errors"] += 1
                raise

            state = self._episodes.get(episode_id)
            if state is None:
                state = EpisodeState(episode_id=episode_id)
                self._episodes[episode_id] = state

            step = Step(
                episode_id=episode_id,
                step_index=step_index,
                chiller_mode=chiller_mode,
                temp_before=float(temp_before),
                temp_after=float(temp_after),
                reward=float(reward),
                done=bool(done),
                arrival_seq=next(self._step_seq),
            )
            state.pending.append(step)
            self._records.append(step)
            self._stats["steps_received"] += 1

            # Following the spec, eviction is by insertion order and happens
            # before fragment building, so no evicted step slips into a new
            # fragment.  Only a step that passed sequence validation reaches
            # this point, so a rejected report can never trigger eviction.
            evicted = self._enforce_capacity()

            created: list[dict[str, Any]]
            if done:
                created = self._flush_terminal(state)
            else:
                created = self._commit_full_chunks(state)

            return {
                "accepted": True,
                "episode_id": episode_id,
                "step_index": step_index,
                "fragments_created": created,
                "evicted_steps": evicted,
                "buffered_steps": len(self._records),
                "capacity": self.capacity,
            }

    # --------------------------------------------------------------- internals
    def _enforce_capacity(self) -> int:
        evicted = 0
        while len(self._records) > self.capacity:
            old = self._records.popleft()
            self._evict_step(old)
            evicted += 1
        return evicted

    def _evict_step(self, step: Step) -> None:
        self._stats["steps_evicted"] += 1
        if step.fragment_id is not None and step.fragment_id in self._fragments:
            # A fragment is atomic: losing any step makes it unusable, so the
            # whole fragment leaves the pool (its other steps age out normally).
            self._remove_fragment(step.fragment_id)
        state = self._episodes.get(step.episode_id)
        if state is not None:
            state.pending = [s for s in state.pending if s is not step]
        self._maybe_forget_episode(step.episode_id)

    def _remove_fragment(self, fragment_id: int) -> None:
        fragment = self._fragments.pop(fragment_id, None)
        if fragment is None:
            return
        self._stats["fragments_evicted"] += 1
        remaining = self._fragment_count_by_episode.get(fragment.episode_id, 0) - 1
        if remaining > 0:
            self._fragment_count_by_episode[fragment.episode_id] = remaining
        else:
            self._fragment_count_by_episode.pop(fragment.episode_id, None)
        for step in fragment.steps:
            if step.fragment_id == fragment_id:
                step.fragment_id = None
        self._maybe_forget_episode(fragment.episode_id)

    def _maybe_forget_episode(self, episode_id: str) -> None:
        """Drop pool-only per-episode bookkeeping that no longer protects data.

        The sequence validation record lives in ``self.registry`` and is NOT
        touched here: forgetting the pool track is what keeps
        ``_episodes`` bounded by buffered data, while the ledger still
        rejects duplicate / gap / finished-continuation reports after the
        episode's trajectory has been fully evicted.
        """
        state = self._episodes.get(episode_id)
        if (
            state is not None
            and not state.pending
            and self._fragment_count_by_episode.get(episode_id, 0) == 0
        ):
            del self._episodes[episode_id]

    def _commit_fragment(self, state: EpisodeState, count: int) -> dict[str, Any]:
        steps = [state.pending.pop(0) for _ in range(count)]
        fragment = Fragment(
            fragment_id=self._next_frag_id,
            episode_id=state.episode_id,
            start_step=steps[0].step_index,
            steps=steps,
        )
        self._next_frag_id += 1
        for step in steps:
            step.fragment_id = fragment.fragment_id
        self._fragments[fragment.fragment_id] = fragment
        self._fragment_count_by_episode[state.episode_id] = (
            self._fragment_count_by_episode.get(state.episode_id, 0) + 1
        )
        self._stats["fragments_created"] += 1
        return {
            "fragment_id": fragment.fragment_id,
            "episode_id": fragment.episode_id,
            "start_step": fragment.start_step,
            "length": len(fragment.steps),
            "full": len(fragment.steps) == FRAGMENT_LEN,
        }

    def _commit_full_chunks(self, state: EpisodeState) -> list[dict[str, Any]]:
        created: list[dict[str, Any]] = []
        while len(state.pending) >= FRAGMENT_LEN:
            created.append(self._commit_fragment(state, FRAGMENT_LEN))
        return created

    def _flush_terminal(self, state: EpisodeState) -> list[dict[str, Any]]:
        created = self._commit_full_chunks(state)
        if state.pending:  # 1..3 steps: short fragment ending at terminal
            created.append(self._commit_fragment(state, len(state.pending)))
        return created

    # ------------------------------------------------------------------ sample
    def sample_batch(self, batch_size: int) -> dict[str, Any] | None:
        """Draw ``batch_size`` fragments with replacement, weighted by weight.

        Eligibility, weights and probabilities are all read from one locked
        snapshot.  Returns None when nothing can be drawn.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise ValueError("batch_size must be an integer")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        with self._lock:
            eligible = [f for f in self._fragments.values() if f.weight > 0]
            if not eligible:
                return None
            total = sum(f.weight for f in eligible)
            chosen = random.choices(
                eligible, weights=[f.weight for f in eligible], k=batch_size
            )
            # probability of being picked in a *single* draw
            probabilities = [f.weight / total for f in chosen]
            self._stats["batches_drawn"] += 1
            self._stats["fragments_sampled"] += batch_size
            return {
                "batch_size": batch_size,
                "pool_size": len(eligible),
                "total_weight": total,
                "samples": [
                    {
                        "fragment_id": f.fragment_id,
                        "episode_id": f.episode_id,
                        "start_step": f.start_step,
                        "length": len(f.steps),
                        "weight": f.weight,
                        "probability": p,
                        "trajectory": f.trajectory(),
                    }
                    for f, p in zip(chosen, probabilities)
                ],
            }

    # ------------------------------------------------------------------ errors
    def report_error(
        self, fragment_id: int, td_error: float, update_step: int
    ) -> dict[str, Any]:
        """Apply the TD-error weight update if it is still valid.

        weight <- |td_error| + 0.01, only when the fragment is still in the
        pool and this is the fragment's first report or ``update_step`` is
        strictly greater than the last effective update step.  All other
        reports are skipped with an explicit reason.
        """
        with self._lock:
            self._stats["errors_reported"] += 1
            if isinstance(update_step, bool) or not isinstance(update_step, int):
                return self._skip(fragment_id, "invalid_update_step")
            if update_step < 0:
                return self._skip(fragment_id, "negative_update_step")
            fragment = self._fragments.get(fragment_id)
            if fragment is None:
                return self._skip(fragment_id, "fragment_not_in_buffer")

            first = fragment.weight_updated_at is None
            if first or update_step > fragment.weight_updated_at:
                old = fragment.weight
                fragment.weight = abs(float(td_error)) + ERROR_WEIGHT_BASE
                fragment.weight_updated_at = update_step
                self._stats["weights_updated"] += 1
                return {
                    "applied": True,
                    "fragment_id": fragment_id,
                    "old_weight": old,
                    "new_weight": fragment.weight,
                    "effective_update_step": update_step,
                    "reason": "first_report" if first else "newer_update_step",
                }
            return self._skip(
                fragment_id,
                "stale_update_step",
                last_effective_update_step=fragment.weight_updated_at,
                current_weight=fragment.weight,
            )

    def _skip(self, fragment_id: int, reason: str, **extra: Any) -> dict[str, Any]:
        self._stats["errors_skipped"] += 1
        return {
            "applied": False,
            "fragment_id": fragment_id,
            "reason": reason,
            **extra,
        }

    # ------------------------------------------------------------------- read
    def snapshot(self, fragment_limit: int = 0) -> dict[str, Any]:
        with self._lock:
            data: dict[str, Any] = {
                "capacity": self.capacity,
                "buffered_steps": len(self._records),
                "fragment_count": len(self._fragments),
                "episode_count": len(self._episodes),
                "episodes_unfinished": self.registry.unfinished_count(),
                "validation_records": self.registry.size(),
                "validation_capacity": self.registry.capacity,
                "pending_steps": sum(len(s.pending) for s in self._episodes.values()),
                "total_fragment_weight": sum(
                    f.weight for f in self._fragments.values()
                ),
                "stats": dict(self._stats),
            }
            if fragment_limit > 0:
                data["fragments"] = [
                    self._fragment_summary(f)
                    for f in sorted(
                        self._fragments.values(), key=lambda x: x.fragment_id
                    )[:fragment_limit]
                ]
            return data

    @staticmethod
    def _fragment_summary(fragment: Fragment) -> dict[str, Any]:
        return {
            "fragment_id": fragment.fragment_id,
            "episode_id": fragment.episode_id,
            "start_step": fragment.start_step,
            "length": len(fragment.steps),
            "weight": fragment.weight,
            "weight_updated_at": fragment.weight_updated_at,
        }

    def fragment_detail(self, fragment_id: int) -> dict[str, Any] | None:
        with self._lock:
            fragment = self._fragments.get(fragment_id)
            if fragment is None:
                return None
            return {
                **self._fragment_summary(fragment),
                "trajectory": fragment.trajectory(),
            }

    def reset(self) -> None:
        """Empty the pool AND the episode validation ledger (demo/testing).

        Fragment ids stay monotonic across resets: a trainer holding an id
        from before the reset must never have its report aliased onto a new
        fragment that reuses the id.  Sequence records are cleared as well so
        a fresh run starts with no remembered episodes.
        """
        with self._lock:
            # Clear the ledger first: if its backend fails, the error
            # propagates as a retryable 503 and the pool is left untouched so
            # the caller can retry the reset.
            self.registry.clear()
            self._records.clear()
            self._episodes.clear()
            self._fragments.clear()
            self._fragment_count_by_episode.clear()
