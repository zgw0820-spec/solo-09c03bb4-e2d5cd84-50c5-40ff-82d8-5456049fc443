"""Regression tests for the post-eviction sequence-validation fix.

Covers:
* legal continuation of an unfinished episode after its trajectory was fully
  evicted;
* duplicate / gap / finished-continuation reports -> EpisodeSequenceError
  (HTTP 409) with no pool mutation and no eviction;
* batch partial acceptance (earlier steps kept, no rollback) for 409 and for
  retryable validation-store failures (HTTP 503);
* bounded LRU validation ledger memory and reset clearing the ledger;
* validation-store read/write failure -> ValidationStoreError / HTTP 503
  retryable, with pool fragments and TD write-back still working.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import app.main as main_mod
from app.episode_registry import (
    EpisodeRegistry,
    MemoryValidationBackend,
    ValidationBackend,
)
from app.main import app
from app.replay import (
    EpisodeSequenceError,
    ReplayBuffer,
    ValidationStoreError,
)

client = TestClient(app)


def step(ep, idx, temp=26.0, mode=2, done=False, reward=-0.1):
    return dict(
        episode_id=ep,
        step_index=idx,
        chiller_mode=mode,
        temp_before=temp,
        temp_after=temp - 0.5,
        reward=reward,
        done=done,
    )


def api_step(ep="evict-api", idx=0, done=False):
    return {
        "episode_id": ep,
        "step_index": idx,
        "chiller_mode": "2档",
        "temp_before": 26.0 + idx,
        "temp_after": 25.5 + idx,
        "reward": 0.1,
        "done": done,
    }


def churn_episodes(buf: ReplayBuffer, episode_count: int, prefix: str = "churn") -> None:
    """Feed ``episode_count`` complete 4-step (terminal) filler episodes."""
    for ep in range(episode_count):
        for i in range(4):
            buf.add_step(**step(f"{prefix}-{ep}", i, done=(i == 3)))


def setup_evicted(capacity: int = 16) -> tuple[ReplayBuffer, int, int]:
    """Build a full pool where two victim episodes are fully evicted.

    Returns the buffer and the fragment ids of the unfinished and finished
    victim episodes (both must be gone from the fragment map afterwards).
    """
    buf = ReplayBuffer(capacity=capacity)
    open_ack = None
    for i in range(4):
        ack = buf.add_step(**step("open-ep", i))
        open_ack = ack
    open_fid = open_ack["fragments_created"][0]["fragment_id"]

    done_ack = None
    for i in range(4):
        done_ack = buf.add_step(**step("done-ep", i, done=(i == 3)))
    done_fid = done_ack["fragments_created"][0]["fragment_id"]

    # Enough filler steps to age all 8 victim steps out of the FIFO records.
    filler_episodes = (capacity + 8 + 3) // 4
    churn_episodes(buf, filler_episodes)

    assert buf.snapshot()["buffered_steps"] == capacity
    assert buf.fragment_detail(open_fid) is None
    assert buf.fragment_detail(done_fid) is None
    # The validation ledger still remembers both episodes.
    assert buf.registry.size() == 2 + filler_episodes
    return buf, open_fid, done_fid


# ------------------------------------------------------- post-eviction rules
def test_legal_next_step_after_full_eviction_is_accepted():
    buf, _, _ = setup_evicted(capacity=16)
    ack = buf.add_step(**step("open-ep", 4))
    assert ack["accepted"] is True
    assert ack["step_index"] == 4
    assert buf.registry.backend.load("open-ep").next_index == 5
    # Pool stays at capacity: the legal step displaced one oldest filler step.
    assert buf.snapshot()["buffered_steps"] == 16


def test_duplicate_and_gap_immediately_after_eviction_are_rejected():
    buf, _, _ = setup_evicted(capacity=16)
    before = buf.snapshot()

    # The very first report after eviction is a stale duplicate, not a fresh
    # episode baseline.
    with pytest.raises(EpisodeSequenceError, match="expected step_index 4"):
        buf.add_step(**step("open-ep", 0))
    with pytest.raises(EpisodeSequenceError, match="expected step_index 4"):
        buf.add_step(**step("open-ep", 2))
    with pytest.raises(EpisodeSequenceError, match="expected step_index 4"):
        buf.add_step(**step("open-ep", 9))

    after = buf.snapshot()
    assert after["buffered_steps"] == before["buffered_steps"]
    assert after["stats"]["steps_received"] == before["stats"]["steps_received"]
    assert after["stats"]["steps_evicted"] == before["stats"]["steps_evicted"]
    assert after["stats"]["sequence_conflicts"] == before["stats"]["sequence_conflicts"] + 3

    # The true next step still works after the rejected attempts.
    ack = buf.add_step(**step("open-ep", 4))
    assert ack["accepted"] is True


def test_duplicate_after_legal_continuation_is_rejected_without_eviction():
    buf, _, _ = setup_evicted(capacity=16)
    buf.add_step(**step("open-ep", 4))  # next becomes 5
    before = buf.snapshot()
    with pytest.raises(EpisodeSequenceError):
        buf.add_step(**step("open-ep", 4))  # duplicate of the just-accepted step
    with pytest.raises(EpisodeSequenceError):
        buf.add_step(**step("open-ep", 7))  # gap
    after = buf.snapshot()
    assert after["buffered_steps"] == before["buffered_steps"]
    assert after["stats"]["steps_evicted"] == before["stats"]["steps_evicted"]


def test_finished_episode_continuation_after_eviction_is_rejected():
    buf, _, _ = setup_evicted(capacity=16)
    before = buf.snapshot()
    with pytest.raises(EpisodeSequenceError, match="already finished"):
        buf.add_step(**step("done-ep", 4))
    with pytest.raises(EpisodeSequenceError, match="already finished"):
        buf.add_step(**step("done-ep", 3))  # duplicate terminal step
    after = buf.snapshot()
    assert after["buffered_steps"] == before["buffered_steps"]
    assert after["stats"]["steps_evicted"] == before["stats"]["steps_evicted"]


def test_conflict_on_full_pool_does_not_evict_fragment():
    buf = ReplayBuffer(capacity=4)
    for i in range(4):
        buf.add_step(**step("tight", i))
    assert buf.fragment_detail(1) is not None
    with pytest.raises(EpisodeSequenceError):
        buf.add_step(**step("tight", 9))
    snap = buf.snapshot()
    assert snap["buffered_steps"] == 4
    assert snap["stats"]["steps_evicted"] == 0
    assert buf.fragment_detail(1) is not None


# ------------------------------------------------------- bounded ledger memory
def test_validation_ledger_is_bounded_by_lru_cap():
    buf = ReplayBuffer(capacity=8, validation_max_records=64)
    for ep in range(200):
        buf.add_step(**step(f"ep-{ep}", 0))
    assert buf.registry.size() == 64
    snap = buf.snapshot()
    assert snap["validation_records"] == 64
    assert snap["validation_capacity"] == 64
    # The most recently used episode still validates its next step.
    ack = buf.add_step(**step("ep-199", 1))
    assert ack["accepted"] is True
    buf.reset()
    assert buf.registry.size() == 0
    assert buf.snapshot()["validation_records"] == 0


def test_reset_clears_validation_records_on_global_api_buffer():
    global_buffer = main_mod.buffer
    global_buffer.reset()
    r = client.post("/api/steps", json=api_step("reset-ledger", 0))
    assert r.status_code == 200
    assert client.get("/api/health").json()["validation_records"] >= 1
    assert client.post("/api/reset").status_code == 200
    health = client.get("/api/health").json()
    assert health["validation_records"] == 0
    # A finished episode from the cleared run can be reported fresh, and its
    # continuation is rejected.
    assert client.post(
        "/api/steps", json=api_step("reset-ledger", 0, done=True)
    ).status_code == 200
    r = client.post("/api/steps", json=api_step("reset-ledger", 1))
    assert r.status_code == 409
    global_buffer.reset()


# ------------------------------------------------------- validation store faults
class ToggleableFailingBackend(ValidationBackend):
    """Memory backend that can inject load/save failures."""

    def __init__(self) -> None:
        self._inner = MemoryValidationBackend()
        self.fail_load = False
        self.fail_save = False
        self.fail_clear = False
        self.load_calls = 0
        self.save_calls = 0

    def load(self, episode_id: str):
        self.load_calls += 1
        if self.fail_load:
            raise ValidationStoreError("injected backend load failure")
        return self._inner.load(episode_id)

    def save(self, episode_id: str, checkpoint) -> None:
        self.save_calls += 1
        if self.fail_save:
            raise ValidationStoreError("injected backend save failure")
        self._inner.save(episode_id, checkpoint)

    def clear(self) -> None:
        if self.fail_clear:
            raise ValidationStoreError("injected backend clear failure")
        self._inner.clear()

    def size(self) -> int:
        return self._inner.size()


def test_validation_load_failure_raises_retryable_and_preserves_pool():
    backend = ToggleableFailingBackend()
    backend.fail_load = True
    buf = ReplayBuffer(capacity=16, registry=EpisodeRegistry(backend))
    with pytest.raises(ValidationStoreError):
        buf.add_step(**step("e", 0))
    snap = buf.snapshot()
    assert snap["buffered_steps"] == 0
    assert snap["fragment_count"] == 0
    assert snap["stats"]["validation_store_errors"] == 1
    # Recovery + retry of the same step succeeds and advances exactly once.
    backend.fail_load = False
    ack = buf.add_step(**step("e", 0))
    assert ack["accepted"] is True
    assert backend.size() == 1
    assert buf.registry.backend.load("e").next_index == 1


def test_validation_save_failure_keeps_previous_progress():
    backend = ToggleableFailingBackend()
    buf = ReplayBuffer(capacity=16, registry=EpisodeRegistry(backend))
    buf.add_step(**step("e", 0))  # checkpoint next=1 persisted
    backend.fail_save = True
    with pytest.raises(ValidationStoreError):
        buf.add_step(**step("e", 1))  # check passes, write fails
    # The old checkpoint is still next=1 (progress not advanced).
    assert buf.registry.backend.load("e").next_index == 1
    assert buf.snapshot()["buffered_steps"] == 1  # failed step not pooled
    backend.fail_save = False
    ack = buf.add_step(**step("e", 1))  # retry same step
    assert ack["accepted"] is True
    assert buf.registry.backend.load("e").next_index == 2


def test_api_validation_failure_is_503_retryable_and_trainer_keeps_working(
    monkeypatch: pytest.MonkeyPatch,
):
    small = ReplayBuffer(capacity=16)
    for i in range(4):
        small.add_step(**step("train-ep", i, done=(i == 3)))
    fid = small.fragment_detail(1)["fragment_id"]
    monkeypatch.setattr(main_mod, "buffer", small)

    # Trainer works before the ledger fault.
    r = client.post("/api/samples", json={"batch_size": 2})
    assert r.status_code == 200 and len(r.json()["samples"]) == 2
    r = client.post(
        "/api/td-errors",
        json={"fragment_id": fid, "td_error": 1.5, "update_step": 1},
    )
    assert r.json()["applied"] is True

    # Inject a total ledger read failure.
    failing = ToggleableFailingBackend()
    failing.fail_load = True
    small.registry = EpisodeRegistry(failing)

    r = client.post("/api/steps", json=api_step("new-ep", 0))
    assert r.status_code == 503
    detail = r.json()["detail"]
    assert detail["retryable"] is True
    assert "重试" in detail["message"]

    # The failed step did not enter the pool; existing fragment intact.
    st = client.get("/api/state").json()
    assert st["buffered_steps"] == 4
    assert st["fragment_count"] == 1

    # Sampling and TD write-back (which do not touch the ledger) keep working.
    r = client.post("/api/samples", json={"batch_size": 3})
    assert r.status_code == 200 and len(r.json()["samples"]) == 3
    r = client.post(
        "/api/td-errors",
        json={"fragment_id": fid, "td_error": 2.0, "update_step": 2},
    )
    assert r.json()["applied"] is True
    assert r.json()["new_weight"] == pytest.approx(2.01)

    # Recover the ledger and retry the rejected report successfully.
    small.registry = EpisodeRegistry(MemoryValidationBackend())
    r = client.post("/api/steps", json=api_step("new-ep", 0))
    assert r.status_code == 200 and r.json()["accepted"] is True


def test_api_batch_validation_failure_keeps_earlier_accepted_steps(
    monkeypatch: pytest.MonkeyPatch,
):
    class SelectiveLoadFailure(MemoryValidationBackend):
        def load(self, episode_id: str):
            if episode_id == "bad-ep":
                raise ValidationStoreError("injected load failure for bad-ep")
            return super().load(episode_id)

    small = ReplayBuffer(capacity=16, registry=EpisodeRegistry(SelectiveLoadFailure()))
    monkeypatch.setattr(main_mod, "buffer", small)

    payload = [api_step("ok-ep-1", 0), api_step("bad-ep", 0), api_step("ok-ep-2", 0)]
    r = client.post("/api/steps/batch", json=payload)
    assert r.status_code == 503
    detail = r.json()["detail"]
    assert detail["index"] == 1
    assert detail["retryable"] is True
    assert len(detail["accepted_before_error"]) == 1
    # Only the first step was committed; the failing and trailing steps were not.
    st = client.get("/api/state").json()
    assert st["buffered_steps"] == 1
    assert st["validation_records"] == 1


# ------------------------------------------------------- HTTP post-eviction flow
def test_api_post_eviction_conflicts_and_batch_no_rollback(
    monkeypatch: pytest.MonkeyPatch,
):
    small, open_fid, done_fid = setup_evicted(capacity=16)
    monkeypatch.setattr(main_mod, "buffer", small)

    # Legal continuation over HTTP.
    r = client.post("/api/steps", json=api_step("open-ep", 4))
    assert r.status_code == 200 and r.json()["accepted"] is True

    # Conflicts over HTTP -> 409, no pool change.
    st_before = client.get("/api/state").json()
    for idx in (4, 0, 9):
        r = client.post("/api/steps", json=api_step("open-ep", idx))
        assert r.status_code == 409
        assert "expected step_index 5" in r.json()["detail"]
    r = client.post("/api/steps", json=api_step("done-ep", 4))
    assert r.status_code == 409 and "already finished" in r.json()["detail"]
    st_after = client.get("/api/state").json()
    assert st_after["buffered_steps"] == st_before["buffered_steps"]
    assert (
        st_after["stats"]["steps_evicted"] == st_before["stats"]["steps_evicted"]
    )

    # Batch: one legal step, then a duplicate conflict at index 1; the step
    # before the conflict stays accepted and the batch response reports it.
    payload = [api_step("open-ep", 5), api_step("open-ep", 0), api_step("never", 0)]
    r = client.post("/api/steps/batch", json=payload)
    assert r.status_code == 409
    detail = r.json()["detail"]
    assert detail["index"] == 1
    assert len(detail["accepted_before_error"]) == 1
    assert detail["accepted_before_error"][0]["step_index"] == 5

    # Trainer can still draw and write back from surviving fragments.
    r = client.post("/api/samples", json={"batch_size": 4})
    assert r.status_code == 200 and r.json()["samples"]
    fid = r.json()["samples"][0]["fragment_id"]
    r = client.post(
        "/api/td-errors",
        json={"fragment_id": fid, "td_error": 0.9, "update_step": 3},
    )
    assert r.json()["applied"] is True

    # The evicted victim fragments are gone via the detail endpoint too.
    assert client.get(f"/api/fragments/{open_fid}").status_code == 404
    assert client.get(f"/api/fragments/{done_fid}").status_code == 404


def test_reset_with_failing_ledger_returns_503_and_preserves_pool(
    monkeypatch: pytest.MonkeyPatch,
):
    small = ReplayBuffer(capacity=16)
    for i in range(4):
        small.add_step(**step("reset-fault-ep", i, done=(i == 3)))
    monkeypatch.setattr(main_mod, "buffer", small)

    failing = ToggleableFailingBackend()
    failing.fail_clear = True
    small.registry = EpisodeRegistry(failing)

    r = client.post("/api/reset")
    assert r.status_code == 503
    assert r.json()["retryable"] is True
    # Ledger clear is attempted first and failed, so the pool was not cleared.
    st = client.get("/api/state").json()
    assert st["fragment_count"] == 1
    assert st["buffered_steps"] == 4

    # Recovery: a healthy ledger + reset clears everything.
    small.registry = EpisodeRegistry(MemoryValidationBackend())
    assert client.post("/api/reset").status_code == 200
    st = client.get("/api/state").json()
    assert st["fragment_count"] == 0 and st["buffered_steps"] == 0
    assert st["validation_records"] == 0
