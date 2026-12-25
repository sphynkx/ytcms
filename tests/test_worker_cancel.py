"""Worker: a canceled job writes nothing, a superseded job stops, a normal job still finishes."""
import asyncio
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jobs.queue_job as q
from utils import claim_ut

VTT = "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nПервая реплика.\n\n00:00:04.000 --> 00:00:06.000\nВторая реплика.\n"


class FakeStorage:
    def __init__(self, info):
        self.info = info
        self.log = []
        self.cancel = False
        self.cancel_after_calls = None
        self.calls = 0

    def get_job_info(self, j):
        return self.info

    def update_status(self, job_id, **k):
        self.log.append(k)

    def is_cancel_requested(self, job_id):
        self.calls += 1
        if self.cancel_after_calls is not None and self.calls > self.cancel_after_calls:
            return True
        return self.cancel


@pytest.fixture()
def env(monkeypatch):
    uploads = {}

    def dl(address, tls, token, rel_path, dst_abs):
        if rel_path.endswith("original.webm"):
            import wave
            with wave.open(dst_abs, "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
                w.writeframes(b"\x00\x00" * 16000 * 8)
        elif rel_path.endswith("in.vtt"):
            Path(dst_abs).write_text(VTT, encoding="utf-8")
        else:
            raise FileNotFoundError(rel_path)

    def up(address, tls, token, rel_path, payload, overwrite=True):
        uploads[rel_path] = payload

    monkeypatch.setattr(q, "download_to_file", dl)
    monkeypatch.setattr(q, "upload_bytes", up)
    monkeypatch.setattr(q, "mkdirs", lambda **k: None)
    monkeypatch.setattr(q, "_ffmpeg_extract_audio", lambda src, dst, *a, **k: Path(dst).write_bytes(Path(src).read_bytes()))
    info = {"video_id": "v1", "lang": "auto", "task": "transcribe", "status": "QUEUED", "created_at": str(time.time() - 100),
            "src_address": "x", "src_tls": "0", "src_token": "", "src_rel_path": "a/original.webm",
            "out_address": "x", "out_tls": "0", "out_token": "", "out_base_rel_dir": "a/captions",
            "vtt_rel_path": "a/captions/in.vtt", "meta_rel_path": "a/captions/in.normalize.json",
            "options": json.dumps({"diarize_mode": "normalize", "label_vtt_rel_path": "a/captions/in.vtt",
                                   "label_out_rel_path": "a/captions/in.vtt", "allow_overwrite": True,
                                   "backup_rel_path": "a/captions/in.prenorm.vtt"})}
    fs = FakeStorage(info)
    monkeypatch.setattr(q, "storage", fs)
    monkeypatch.setattr(q.settings, "claim_guard", True, raising=False)
    monkeypatch.setattr(q.settings, "node_id", "orion", raising=False)
    monkeypatch.setattr(q, "read_claim", lambda **k: None)
    return fs, uploads, info


def run(job="j1"):
    asyncio.run(q.JobQueue()._process_job(job, None))


def statuses(fs):
    return [l["status"] for l in fs.log if l.get("status")]


def test_normal_job_finishes(env):
    fs, up, _ = env
    run()
    assert statuses(fs)[-1] == "DONE"
    assert "a/captions/in.vtt" in up


def test_canceled_while_queued_is_skipped(env):
    fs, up, info = env
    info["status"] = "CANCELED"
    run()
    assert fs.log == [] and up == {}


def test_cancel_requested_writes_nothing(env):
    fs, up, _ = env
    fs.cancel = True
    run()
    assert statuses(fs)[-1] == "CANCELED"
    assert up == {}


def test_superseded_by_other_node_stops_before_start(env, monkeypatch):
    fs, up, _ = env
    monkeypatch.setattr(q, "read_claim", lambda **k: {"node": "veda", "job_id": "new", "ts": time.time()})
    run()
    assert statuses(fs) == ["CANCELED"]
    assert up == {}


def test_superseded_in_the_middle_writes_nothing(env, monkeypatch):
    fs, up, _ = env
    calls = {"n": 0}

    def claim(**k):
        calls["n"] += 1
        return None if calls["n"] == 1 else {"node": "veda", "job_id": "new", "ts": time.time()}

    monkeypatch.setattr(q, "read_claim", claim)
    run()
    assert statuses(fs)[-1] == "CANCELED"
    assert up == {}


def test_claim_of_own_node_does_not_stop(env, monkeypatch):
    fs, up, _ = env
    monkeypatch.setattr(q, "read_claim", lambda **k: {"node": "orion", "job_id": "other", "ts": time.time()})
    run()
    assert statuses(fs)[-1] == "DONE"
