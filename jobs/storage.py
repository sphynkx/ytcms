import hashlib
import json
import logging
import time
import redis
from typing import Any, Optional, Dict

from config import get_settings

settings = get_settings()
logger = logging.getLogger("storage")

_ACTIVE = ("QUEUED", "PROCESSING", "RUNNING")
_IDEM_TTL_SEC = 7 * 24 * 3600


class Storage:
    def __init__(self):
        self.r = redis.from_url(settings.redis_url, decode_responses=True)

    def _job_key(self, job_id: str) -> str:
        return f"{settings.redis_job_prefix}{job_id}"

    def create_job_v2(
        self,
        *,
        job_id: str,
        video_id: str,
        lang: str,
        task: str,
        source: Dict[str, Any],
        output: Dict[str, Any],
        vtt_rel_path: str,
        meta_rel_path: str,
        idempotency_key: str = "",
        options: Optional[Dict[str, Any]] = None,
    ) -> None:
        job_data = {
            "job_id": job_id,
            "video_id": video_id,
            "lang": lang,
            "task": task,
            "status": "QUEUED",
            "percent": -1,
            "created_at": time.time(),
            "error": "",
            "idempotency_key": idempotency_key or "",

            # SubmitJobRequest.options (JSON), see jobs/queue_job.py for the known keys
            "options": json.dumps(options or {}, ensure_ascii=False),

            # source refs
            "src_address": source.get("address", ""),
            "src_tls": "1" if bool(source.get("tls")) else "0",
            "src_token": source.get("token", ""),
            "src_rel_path": source.get("rel_path", ""),

            # output refs
            "out_address": output.get("address", ""),
            "out_tls": "1" if bool(output.get("tls")) else "0",
            "out_token": output.get("token", ""),
            "out_base_rel_dir": output.get("base_rel_dir", ""),

            # resolved artifact paths (fixed names)
            "vtt_rel_path": vtt_rel_path,
            "meta_rel_path": meta_rel_path,

            # result meta
            "detected_lang": "",
            "duration_sec": "",
            "model": "",
            "device": "",
            "compute_type": "",

            # diarization result (filled by the worker)
            "diarized": "0",
            "speakers": "0",
            "diarize_error": "",
        }

        self.r.hset(self._job_key(job_id), mapping=job_data)
        if idempotency_key:
            self.r.set(self._idem_key(idempotency_key), job_id, ex=_IDEM_TTL_SEC)
        self.r.rpush(settings.redis_queue_key, job_id)
        self.publish_status(job_id, video_id, "QUEUED", percent=-1)

    @staticmethod
    def _idem_key(idem: str) -> str:
        # not under the job prefix: scanning the jobs must not meet these keys
        return "ytcms:idem:" + hashlib.sha1(idem.encode("utf-8")).hexdigest()

    def find_active_by_idem(self, idem: str) -> Optional[str]:
        """Job id of a job with this idempotency key that is still queued or running, else None.
        A finished job is not returned: the same request after it means "do it again"."""
        if not idem:
            return None
        job_id = self.r.get(self._idem_key(idem))
        if not job_id:
            return None
        st = self.r.hget(self._job_key(job_id), "status")
        return job_id if st in _ACTIVE else None

    def interrupt_orphans(self) -> int:
        """At the start of the service nothing can be running: a job that is still PROCESSING lost its worker
        (the service was killed, e.g. out of memory). Without this it stays "running" forever."""
        n = 0
        for key in self.r.scan_iter(match=settings.redis_job_prefix + "*", count=200):
            try:
                if self.r.hget(key, "status") in ("PROCESSING", "RUNNING"):
                    job_id = key[len(settings.redis_job_prefix):]
                    self.update_status(job_id, status="ERROR", error_msg="interrupted: the service was restarted")
                    n += 1
            except redis.RedisError:
                continue
        if n:
            logger.warning("%d job(s) that were running when the service stopped are marked as failed", n)
        return n

    def get_job_info(self, job_id: str) -> dict:
        return self.r.hgetall(self._job_key(job_id))

    def update_status(
        self,
        job_id: str,
        *,
        status: Optional[str] = None,
        percent: Optional[int] = None,
        error_msg: Optional[str] = None,
        result_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        key = self._job_key(job_id)

        update_data = {}
        if status is not None:
            update_data["status"] = status
        if percent is not None:
            update_data["percent"] = int(percent)
        if error_msg is not None:
            update_data["error"] = error_msg

        if result_meta:
            for k in ("detected_lang", "duration_sec", "model", "device", "compute_type",
                      "diarized", "speakers", "diarize_error"):
                if k in result_meta and result_meta[k] is not None:
                    update_data[k] = str(result_meta[k])

        if update_data:
            self.r.hset(key, mapping=update_data)

        if status is None:
            status = self.r.hget(key, "status")
        if percent is None:
            p_val = self.r.hget(key, "percent")
            percent = int(p_val) if p_val else -1
        video_id = self.r.hget(key, "video_id")
        self.publish_status(job_id, video_id, status, error=error_msg, percent=percent)

    def publish_status(self, job_id: str, video_id: str, status: str, error: str = None, percent: int = -1):
        message = {
            "job_id": job_id,
            "video_id": video_id,
            "status": status,
            "percent": percent,
            "timestamp": time.time(),
        }
        if error:
            message["error"] = error
        self.r.publish(settings.redis_pub_channel, json.dumps(message))

    def request_cancel(self, job_id: str) -> Dict[str, Any]:
        """
        Cancel a job. QUEUED: taken out of the queue at once. PROCESSING: a flag is set, the worker stops at the next
        check (it writes nothing). Finished jobs are left as they are.
        Returns {"ok": bool, "state": <status>, "message": str}.
        """
        key = self._job_key(job_id)
        info = self.r.hgetall(key)
        if not info:
            return {"ok": False, "state": "NOT_FOUND", "message": "Job not found"}
        st = (info.get("status") or "").upper()
        if st == "QUEUED":
            self.r.lrem(settings.redis_queue_key, 0, job_id)
            self.r.hset(key, mapping={"status": "CANCELED", "error": "canceled", "cancel_requested": "1"})
            self.publish_status(job_id, info.get("video_id") or "", "CANCELED", percent=-1)
            return {"ok": True, "state": "CANCELED", "message": "removed from the queue"}
        if st in ("PROCESSING", "RUNNING"):
            self.r.hset(key, "cancel_requested", "1")
            return {"ok": True, "state": "PROCESSING", "message": "stopping"}
        return {"ok": False, "state": st or "UNKNOWN", "message": "job is not active"}

    def is_cancel_requested(self, job_id: str) -> bool:
        try:
            return self.r.hget(self._job_key(job_id), "cancel_requested") == "1"
        except redis.RedisError:
            return False

    def pop_task(self):
        try:
            item = self.r.blpop(settings.redis_queue_key, timeout=1)
            if item:
                return item[1]
        except redis.RedisError:
            return None
        return None

    def pubsub(self):
        return self.r.pubsub()


storage = Storage()