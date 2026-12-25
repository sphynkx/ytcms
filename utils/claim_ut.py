"""
A claim of the output folder: protection against a stale job of another ytcms server.

Several ytcms servers can serve one site (a spare server while the main one is down, then the main one comes back
with its old queue). Every SubmitJob writes a small file `<captions dir>/.ytcms-claim.json` into the shared storage:
{node, job_id, ts, mode}. A job that is about to start (and again before it writes its results) reads the claim; if
the claim was written by ANOTHER node later than this job was submitted, the job is superseded: it is stopped and
writes nothing. Jobs of the same node never supersede each other (the queue order decides there).

Everything is best effort: when the claim cannot be written or read (storage is slow or unreachable) the job goes on
as before. Every storage call has a time limit.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

from utils.ytstorage_client import download_to_file, upload_bytes

logger = logging.getLogger("ytcms.claim")

class JobStopped(BaseException):
    """The job was canceled or superseded. A BaseException on purpose: the many `except Exception` blocks of the
    recognition code (which keep the first pass when a later one fails) must not swallow it."""


CLAIM_NAME = ".ytcms-claim.json"


def claim_rel(captions_dir_rel: str) -> str:
    d = (captions_dir_rel or "").strip("/")
    return f"{d}/{CLAIM_NAME}" if d else CLAIM_NAME


def _with_timeout(fn: Callable[[], Any], timeout: float) -> Tuple[bool, Any]:
    """(finished, result). A call that does not finish in time is left to die in its daemon thread."""
    box: Dict[str, Any] = {}

    def run() -> None:
        try:
            box["r"] = fn()
        except Exception as e:
            box["e"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        return False, None
    if "e" in box:
        raise box["e"]
    return True, box.get("r")


def write_claim(*, address: str, tls: bool, token: str, captions_dir_rel: str, node: str, job_id: str,
                ts: float, mode: str, timeout: float = 8.0) -> bool:
    payload = json.dumps({"node": node, "job_id": job_id, "ts": ts, "mode": mode}).encode("utf-8")
    try:
        done, _ = _with_timeout(lambda: upload_bytes(address=address, tls=tls, token=token,
                                                     rel_path=claim_rel(captions_dir_rel), payload=payload,
                                                     overwrite=True), timeout)
        return bool(done)
    except Exception as e:
        logger.warning(f"claim not written ({captions_dir_rel}): {e}")
        return False


def read_claim(*, address: str, tls: bool, token: str, captions_dir_rel: str, timeout: float = 8.0) -> Optional[Dict[str, Any]]:
    tmp = tempfile.NamedTemporaryFile(prefix="ytcms_claim_", suffix=".json", delete=False)
    tmp.close()
    try:
        done, _ = _with_timeout(lambda: download_to_file(address=address, tls=tls, token=token,
                                                         rel_path=claim_rel(captions_dir_rel), dst_abs=tmp.name), timeout)
        if not done:
            return None
        with open(tmp.name, "rb") as f:
            data = json.loads(f.read().decode("utf-8", "replace") or "{}")
        return data if isinstance(data, dict) else None
    except Exception:
        return None            # no claim (old site, first job) or storage trouble: nothing to compare with
    finally:
        try:
            os.remove(tmp.name)
        except OSError:
            pass


def superseded(claim: Optional[Dict[str, Any]], *, node: str, job_id: str, created_at: float) -> Tuple[bool, str]:
    """True when the claim belongs to another node and is newer than this job."""
    if not claim:
        return False, ""
    other = str(claim.get("node") or "")
    if not other or other == node or str(claim.get("job_id") or "") == job_id:
        return False, ""
    try:
        ts = float(claim.get("ts") or 0.0)
    except (TypeError, ValueError):
        return False, ""
    if ts > float(created_at or 0.0):
        return True, f"superseded: a newer request ({str(claim.get('job_id'))[:8]}) was submitted to {other}"
    return False, ""
