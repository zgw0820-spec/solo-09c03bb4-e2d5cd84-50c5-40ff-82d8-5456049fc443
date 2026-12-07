"""Tests for the replay buffer core and the FastAPI service."""

from __future__ import annotations

import threading

import pytest
from fastapi.testclient import TestClient

from app.main import app, buffer
from app.replay import FRAGMENT_LEN, EpisodeSequenceError, ReplayBuffer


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


def feed(buf: ReplayBuffer, ep: str, n: int, done_at_last: bool = True) -> list[dict]:
    out = []
    for i in range(n):
        out.append(buf.add_step(**step(ep, i, done=(done_at_last and i == n - 1))))
    return out


def created_ids(ack: dict) -> list[int]:
    return [c["fragment_id"] for c in ack["fragments_created"]]


# ---------------------------------------------------------------- fragments
def test_four_consecutive_steps_make_one_fragment():
    buf = ReplayBuffer(capacity=100)
    acks = feed(buf, "e1", 4, done_at_last=False)
    assert created_ids(acks[-1]) == [1]
    frag = buf.fragment_detail(1)
    assert [s["step_index"] for s in frag["trajectory"]] == [0, 1, 2, 3]
    assert frag["weight"] == 1.0
    assert buf.snapshot()["pending_steps"] == 0


def test_fifth_step_starts_next_fragment():
    buf = ReplayBuffer(capacity=100)
    a = feed(buf, "e1", 4, done_at_last=False)
    assert created_ids(a[-1]) == [1]
    b = buf.add_step(**step("e1", 4))
    assert created_ids(b) == []          # only step 4 pending: needs 3 more
    for i in range(5, 8):
        b = buf.add_step(**step("e1", i))
    assert created_ids(b) == [2]
    frag = buf.fragment_detail(2)
    assert [s["step_index"] for s in frag["trajectory"]] == [4, 5, 6, 7]
    assert buf.snapshot()["pending_steps"] == 0


def test_terminal_before_four_steps_truncates():
    buf = ReplayBuffer(capacity=100)
    acks = feed(buf, "e1", 3, done_at_last=True)
    assert created_ids(acks[-1]) == [1]
    frag = buf.fragment_detail(1)
    assert [s["step_index"] for s in frag["trajectory"]] == [0, 1, 2]
    assert frag["trajectory"][-1]["done"] is True


def test_single_step_terminal_fragment():
    buf = ReplayBuffer(capacity=100)
    ack = buf.add_step(**step("e1", 0, done=True))
    assert created_ids(ack) == [1]
    assert buf.fragment_detail(1)["length"] == 1


def test_terminal_after_exact_multiple():
    buf = ReplayBuffer(capacity=100)
    feed(buf, "e1", 4, done_at_last=False)
    ack = buf.add_step(**step("e1", 4, done=True))
    assert created_ids(ack) == [2]
    assert buf.fragment_detail(2)["length"] == 1
    assert buf.snapshot()["fragment_count"] == 2


def test_terminal_flushes_multiple_full_and_a_short_tail():
    buf = ReplayBuffer(capacity=100)
    for i in range(9):
        buf.add_step(**step("e1", i, done=(i == 8)))
    # steps 0-3, 4-7 full; 8 alone truncated by done
    ids = [f["fragment_id"] for f in buf.snapshot(fragment_limit=10)["fragments"]]
    assert ids == [1, 2, 3]
    assert buf.fragment_detail(3)["trajectory"][0]["step_index"] == 8
    assert buf.fragment_detail(3)["length"] == 1


def test_interleaved_episodes_never_mix():
    buf = ReplayBuffer(capacity=100)
    for i in range(4):
        buf.add_step(**step("a", i, temp=27.0))
        buf.add_step(**step("b", i, temp=31.0))
    snap = buf.snapshot(fragment_limit=10)
    assert len(snap["fragments"]) == 2
    for fid in (1, 2):
        frag = buf.fragment_detail(fid)
        ep = frag["episode_id"]
        expected_temp = 27.0 if ep == "a" else 31.0
        assert [s["step_index"] for s in frag["trajectory"]] == [0, 1, 2, 3]
        assert all(s["temp_before"] == expected_temp for s in frag["trajectory"])


def test_out_of_order_and_duplicate_rejected():
    buf = ReplayBuffer(capacity=100)
    buf.add_step(**step("e1", 0))
    with pytest.raises(EpisodeSequenceError):
        buf.add_step(**step("e1", 2))
    with pytest.raises(EpisodeSequenceError):
        buf.add_step(**step("e1", 0))
    buf.add_step(**step("e1", 1, done=True))
    with pytest.raises(EpisodeSequenceError):
        buf.add_step(**step("e1", 2))


def test_duplicate_step_index_of_other_episode_is_fine():
    buf = ReplayBuffer(capacity=100)
    buf.add_step(**step("a", 0))
    buf.add_step(**step("b", 0))
    buf.add_step(**step("a", 1))


# ----------------------------------------------------------------- capacity
def test_capacity_evicts_by_arrival_and_drops_fragments():
    buf = ReplayBuffer(capacity=4)
    for i in range(3):
        buf.add_step(**step("e1", i))
    assert buf.snapshot()["buffered_steps"] == 3
    buf.add_step(**step("e1", 3))  # fragment 1 created from steps 0..3
    assert buf.snapshot()["fragment_count"] == 1
    ack = buf.add_step(**step("e1", 4))
    assert ack["evicted_steps"] == 1
    # fragment 1's first step was evicted; the fragment is now unusable
    assert buf.fragment_detail(1) is None
    assert buf.snapshot()["fragment_count"] == 0
    # raw steps keep aging out one by one in arrival order (FIFO), even if
    # they belonged to a dropped fragment
    assert ack["buffered_steps"] == 4
    assert buf.snapshot()["stats"]["fragments_evicted"] == 1


def test_reweight_rejected_once_fragment_evicted():
    buf = ReplayBuffer(capacity=5)
    for i in range(3):
        buf.add_step(**step("e1", i))
    buf.add_step(**step("e1", 3, done=True))   # fragment 1 = steps 0..3
    assert buf.fragment_detail(1) is not None
    buf.add_step(**step("e2", 0))              # pool reaches capacity, no eviction
    assert buf.fragment_detail(1) is not None
    buf.add_step(**step("e2", 1))              # over capacity -> evict step 0 of e1
    assert buf.fragment_detail(1) is None
    r = buf.report_error(1, td_error=9.0, update_step=1)
    assert r["applied"] is False and r["reason"] == "fragment_not_in_buffer"


def test_capacity_one_keeps_only_latest():
    buf = ReplayBuffer(capacity=1)
    buf.add_step(**step("e1", 0))
    buf.add_step(**step("e1", 1, done=True))
    assert buf.snapshot()["buffered_steps"] == 1
    assert [s["step_index"] for s in buf.fragment_detail(1)["trajectory"]] == [1]


def test_capacity_bounds():
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=0)
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=ReplayBuffer.MAX_CAPACITY + 1)
    ReplayBuffer(capacity=ReplayBuffer.MAX_CAPACITY)


# ------------------------------------------------------------------ sampling
def _three_fragments() -> ReplayBuffer:
    buf = ReplayBuffer(capacity=100)
    for ep in ("a", "b", "c"):
        for i in range(4):
            buf.add_step(**step(ep, i, done=(i == 3)))
    return buf


def test_probability_matches_weight_ratio():
    buf = _three_fragments()
    # make weights distinct
    buf.report_error(2, td_error=2.0, update_step=1)
    batch = buf.sample_batch(50)
    weights = {f.fragment_id: f.weight for f in buf._fragments.values()}
    assert set(weights) == {1, 2, 3}
    total = sum(weights.values())
    for s in batch["samples"]:
        assert s["probability"] == pytest.approx(weights[s["fragment_id"]] / total)
        assert s["probability"] == s["weight"] / total
    assert batch["samples"]
    assert all(s["fragment_id"] in {1, 2, 3} for s in batch["samples"])


def test_sampling_with_replacement_can_repeat():
    buf = ReplayBuffer(capacity=100)
    for i in range(4):
        buf.add_step(**step("e1", i, done=(i == 3)))
    batch = buf.sample_batch(10)
    assert [s["fragment_id"] for s in batch["samples"]] == [1] * 10
    assert batch["samples"][0]["probability"] == 1.0


def test_sampling_empty_returns_none():
    buf = ReplayBuffer(capacity=100)
    assert buf.sample_batch(4) is None
    buf.add_step(**step("e1", 0))  # only 1 pending step, no fragment yet
    assert buf.sample_batch(4) is None
    with pytest.raises(ValueError):
        buf.sample_batch(0)


# ------------------------------------------------------------------- errors
def test_error_weight_first_apply_then_stale():
    buf = ReplayBuffer(capacity=100)
    feed(buf, "e1", 4, done_at_last=False)
    r = buf.report_error(1, td_error=-0.7, update_step=5)
    assert r["applied"] is True
    assert r["new_weight"] == pytest.approx(0.71)
    assert r["reason"] == "first_report"
    r2 = buf.report_error(1, td_error=-0.7, update_step=5)
    assert r2["applied"] is False and r2["reason"] == "stale_update_step"
    r3 = buf.report_error(1, td_error=0.2, update_step=4)
    assert r3["applied"] is False and r3["reason"] == "stale_update_step"
    r4 = buf.report_error(1, td_error=0.2, update_step=6)
    assert r4["applied"] is True and r4["new_weight"] == pytest.approx(0.21)


def test_error_unknown_or_evicted_fragment_skipped():
    buf = ReplayBuffer(capacity=100)
    r = buf.report_error(99, td_error=1, update_step=1)
    assert r["applied"] is False and r["reason"] == "fragment_not_in_buffer"
    buf_cap = ReplayBuffer(capacity=4)
    for i in range(5):
        buf_cap.add_step(**step("e1", i, done=(i == 4)))
    assert buf_cap.fragment_detail(1) is None
    r = buf_cap.report_error(1, td_error=1, update_step=1)
    assert r["applied"] is False and r["reason"] == "fragment_not_in_buffer"


def test_error_negative_update_step_skipped():
    buf = ReplayBuffer(capacity=100)
    feed(buf, "e1", 4, done_at_last=False)
    r = buf.report_error(1, td_error=1, update_step=-1)
    assert r["applied"] is False and r["reason"] == "negative_update_step"


# -------------------------------------------------------------- concurrency
def test_concurrent_ingest_sample_and_reweight():
    buf = ReplayBuffer(capacity=200)
    errors: list[BaseException] = []
    seen_ids: set[int] = set()

    def producer(ep: str):
        try:
            for i in range(60):
                buf.add_step(**step(ep, i, temp=20.0 + i, done=(i == 59)))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def trainer():
        try:
            for _ in range(200):
                batch = buf.sample_batch(3)
                if batch is None:
                    continue
                for s in batch["samples"]:
                    seen_ids.add(s["fragment_id"])
                    buf.report_error(s["fragment_id"], td_error=0.5, update_step=7)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=producer, args=(f"ep{i}",)) for i in range(4)]
    threads += [threading.Thread(target=trainer) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    snap = buf.snapshot(fragment_limit=500)
    # every fragment is self-consistent: same episode, consecutive indices
    for frag in snap["fragments"]:
        detail = buf.fragment_detail(frag["fragment_id"])
        idx = [s["step_index"] for s in detail["trajectory"]]
        assert len(idx) <= FRAGMENT_LEN
        assert idx == list(range(idx[0], idx[0] + len(idx)))
        assert all(s["temp_before"] == 20.0 + s["step_index"] for s in detail["trajectory"])
    assert snap["total_fragment_weight"] > 0
    assert seen_ids


# ---------------------------------------------------------------------- API
client = TestClient(app)


@pytest.fixture(autouse=True)
def _clean_buffer():
    """Each test starts from an empty pool (the app shares one global buffer)."""
    buffer.reset()
    yield
    buffer.reset()


def _api_step(ep="api-e", idx=0, done=False):
    return {
        "episode_id": ep,
        "step_index": idx,
        "chiller_mode": "2档",
        "temp_before": 26.0 + idx,
        "temp_after": 25.5 + idx,
        "reward": 0.1,
        "done": done,
    }


def test_api_health_and_timing_header():
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert "X-Process-Time-Ms" in r.headers


def test_api_step_and_empty_sampling_message():
    r = client.post("/api/steps", json=_api_step(idx=0))
    assert r.status_code == 200 and r.json()["accepted"] is True
    body = client.post("/api/samples", json={"batch_size": 4}).json()
    assert body["waiting_for_data"] is True
    assert "继续采集" in body["message"]
    assert body["elapsed_ms"] >= 0


def test_api_fulls_flow_with_error_reasons():
    for i in range(4):
        client.post("/api/steps", json=_api_step(idx=i, done=(i == 3)))
    body = client.post("/api/samples", json={"batch_size": 8}).json()
    fid = body["samples"][0]["fragment_id"]
    first = client.post(
        "/api/td-errors", json={"fragment_id": fid, "td_error": 0.4, "update_step": 3}
    ).json()
    assert first["applied"] is True and first["new_weight"] == pytest.approx(0.41)
    stale = client.post(
        "/api/td-errors", json={"fragment_id": fid, "td_error": 0.4, "update_step": 3}
    ).json()
    assert stale["applied"] is False and "跳过" in stale["message"]
    missing = client.post(
        "/api/td-errors", json={"fragment_id": 9999, "td_error": 0.4, "update_step": 3}
    ).json()
    assert missing["applied"] is False and "不在缓冲池" in missing["message"]


def test_api_409_on_out_of_order():
    client.post("/api/reset")
    client.post("/api/steps", json=_api_step(idx=0))
    r = client.post("/api/steps", json=_api_step(idx=2))
    assert r.status_code == 409


def test_api_batch_endpoints():
    r = client.post("/api/reset")
    assert r.status_code == 200
    steps = [_api_step(idx=i, done=(i == 3)) for i in range(4)]
    r = client.post("/api/steps/batch", json=steps)
    assert r.status_code == 200 and r.json()["accepted"] == 4
    fid = r.json()["results"][-1]["fragments_created"][0]["fragment_id"]
    r = client.post(
        "/api/td-errors/batch",
        json={"reports": [
            {"fragment_id": fid, "td_error": 0.2, "update_step": 1},
            {"fragment_id": fid, "td_error": 0.2, "update_step": 1},
            {"fragment_id": fid, "td_error": 0.3, "update_step": 2},
        ]},
    )
    assert r.status_code == 200
    assert r.json()["applied"] == 2 and r.json()["skipped"] == 1


def test_api_validation():
    assert client.post("/api/steps", json={**_api_step(), "bogus": 1}).status_code == 422
    assert client.post("/api/samples", json={"batch_size": 0}).status_code == 422
    assert client.post("/api/td-errors", json={"fragment_id": 1, "td_error": 1, "update_step": -1}).status_code == 422
    too_many = [_api_step(idx=i) for i in range(10_001)]
    assert client.post("/api/steps/batch", json=too_many).status_code == 413


def test_api_state_and_fragment_detail():
    for i in range(4):
        client.post("/api/steps", json=_api_step(idx=i, done=(i == 3)))
    st = client.get("/api/state", params={"fragment_limit": 10}).json()
    assert st["fragment_count"] == 1
    fid = st["fragments"][0]["fragment_id"]
    assert fid >= 1
    d = client.get(f"/api/fragments/{fid}").json()
    assert d["length"] == 4 and d["episode_id"] == "api-e"
    assert client.get("/api/fragments/999999").status_code == 404


def test_fragment_ids_stay_unique_across_reset():
    client.post("/api/steps", json=_api_step(idx=0, done=True))
    first = client.get("/api/state?fragment_limit=10").json()["fragments"][0]["fragment_id"]
    client.post("/api/reset")
    for i in range(4):
        client.post("/api/steps", json=_api_step(idx=i, done=(i == 3)))
    second = client.get("/api/state?fragment_limit=10").json()["fragments"][0]["fragment_id"]
    assert second > first
    # a report aimed at the pre-reset id is rejected, not aliased
    r = client.post(
        "/api/td-errors", json={"fragment_id": first, "td_error": 1, "update_step": 1}
    ).json()
    assert r["applied"] is False and r["reason"] == "fragment_not_in_buffer"


def test_index_page_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "冷站" in r.text or "cooling" in r.text.lower()
