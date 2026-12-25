"""Cancel of jobs and the claim guard (stale job of another server). Redis is faked, storage calls are patched."""
import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

fakeredis = pytest.importorskip("fakeredis")

from jobs import storage as storage_mod
from utils import claim_ut
from utils.claim_ut import JobStopped, superseded


@pytest.fixture()
def st(monkeypatch):
    s = storage_mod.Storage.__new__(storage_mod.Storage)
    s.r = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(s, "publish_status", lambda *a, **k: None, raising=False)
    return s


def _job(st, jid, status="QUEUED"):
    st.r.hset(st._job_key(jid), mapping={"job_id": jid, "video_id": "v", "status": status})


def test_cancel_queued_removes_from_queue(st):
    _job(st, "a")
    _job(st, "b")
    st.r.rpush(storage_mod.settings.redis_queue_key, "a", "b")
    r = st.request_cancel("a")
    assert r["ok"] and r["state"] == "CANCELED"
    assert st.r.lrange(storage_mod.settings.redis_queue_key, 0, -1) == ["b"]
    assert st.r.hget(st._job_key("a"), "status") == "CANCELED"


def test_cancel_running_sets_flag(st):
    _job(st, "a", "PROCESSING")
    r = st.request_cancel("a")
    assert r["ok"] and r["state"] == "PROCESSING"
    assert st.is_cancel_requested("a")
    assert st.r.hget(st._job_key("a"), "status") == "PROCESSING"


def test_cancel_finished_or_missing(st):
    _job(st, "a", "DONE")
    assert not st.request_cancel("a")["ok"]
    assert st.r.hget(st._job_key("a"), "status") == "DONE"
    assert st.request_cancel("zzz")["state"] == "NOT_FOUND"


def test_superseded_rules():
    now = time.time()
    claim = {"node": "veda", "job_id": "x", "ts": now}
    # newer claim of another node -> stale
    assert superseded(claim, node="orion", job_id="j", created_at=now - 100)[0]
    # the job is newer than the claim -> goes on
    assert not superseded(claim, node="orion", job_id="j", created_at=now + 1)[0]
    # own node never supersedes
    assert not superseded(claim, node="veda", job_id="j", created_at=now - 100)[0]
    # own claim
    assert not superseded({"node": "o", "job_id": "j", "ts": now}, node="orion", job_id="j", created_at=now - 5)[0]
    # nothing / garbage -> goes on
    assert not superseded(None, node="o", job_id="j", created_at=0)[0]
    assert not superseded({"node": "x", "ts": "bad"}, node="o", job_id="j", created_at=0)[0]


def test_jobstopped_is_not_swallowed_by_except_exception():
    try:
        try:
            raise JobStopped("canceled")
        except Exception:
            pytest.fail("JobStopped must not be an Exception")
    except JobStopped:
        pass


def test_claim_roundtrip_and_timeout(monkeypatch, tmp_path):
    store = {}

    def up(*, address, tls, token, rel_path, payload, overwrite=True):
        store[rel_path] = payload

    def down(*, address, tls, token, rel_path, dst_abs):
        if rel_path not in store:
            raise FileNotFoundError(rel_path)
        Path(dst_abs).write_bytes(store[rel_path])

    monkeypatch.setattr(claim_ut, "upload_bytes", up)
    monkeypatch.setattr(claim_ut, "download_to_file", down)
    assert claim_ut.read_claim(address="a", tls=False, token="", captions_dir_rel="d/captions") is None
    assert claim_ut.write_claim(address="a", tls=False, token="", captions_dir_rel="d/captions",
                                node="orion", job_id="j1", ts=5.0, mode="transcribe")
    c = claim_ut.read_claim(address="a", tls=False, token="", captions_dir_rel="d/captions")
    assert c["node"] == "orion" and c["job_id"] == "j1"
    assert "d/captions/.ytcms-claim.json" in store

    # a hanging storage must not hang the job
    monkeypatch.setattr(claim_ut, "upload_bytes", lambda **k: time.sleep(5))
    t0 = time.time()
    assert not claim_ut.write_claim(address="a", tls=False, token="", captions_dir_rel="d", node="n",
                                    job_id="j", ts=1.0, mode="m", timeout=0.3)
    assert time.time() - t0 < 2
