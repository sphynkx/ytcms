import json
import os
import logging
import threading
import time
import uuid
from typing import Any, Dict

import grpc
from google.protobuf.json_format import MessageToDict

from config import get_settings
from jobs.storage import storage
from proto import ytcms_pb2, ytcms_pb2_grpc

from utils.ytstorage_client import remove as storage_remove
from utils.claim_ut import write_claim
from utils.glossary_ut import load_glossary
from provider.diarization_prv import diarization_available, diarization_models

settings = get_settings()
logger = logging.getLogger("server")


def _norm_rel(p: str) -> str:
    s = (p or "").replace("\\", "/").strip().lstrip("/")
    parts = [x for x in s.split("/") if x and x != "."]
    return "/".join(parts)


def _join_rel(a: str, b: str) -> str:
    a2 = _norm_rel(a)
    b2 = _norm_rel(b)
    if not a2:
        return b2
    if not b2:
        return a2
    return f"{a2}/{b2}"


def _has_dotdot(p: str) -> bool:
    return any(x == ".." for x in (p or "").replace("\\", "/").split("/"))


# SubmitJobRequest.options keys understood by the service (everything else is ignored):
#   diarize            bool   label speakers in the produced captions (transcribe mode)
#   diarize_mode       str    "transcribe" (default) | "label"
#                             "label" = do NOT run Whisper: take an existing VTT from the
#                             storage and only add speaker tags to it (manual edits are kept)
#   label_vtt_rel_path str    label mode: existing VTT in the output storage (required)
#   label_out_rel_path str    label mode: where to write the result
#                             (default: <label_vtt_rel_path without .vtt>.diarized.vtt)
#   allow_overwrite    bool   label mode: allow label_out_rel_path == label_vtt_rel_path
#   num_speakers       int    exact number of speakers, if known
#   threshold          float  clustering threshold override
#   asr_profile        str    "default" | "hard" (poor audio: no text carry-over, temperature retries; see config)
#   cond_prev, vad     bool   per-job overrides of condition_on_previous_text / vad_filter
#   temperature        float|list  per-job override ("0,0.2,0.4" = retries)
#   denoise            bool   clean the audio (ffmpeg filter chain YTCMS_ENHANCE_FILTER) before recognition
#   fill_gaps          bool   second pass over the long pauses between captions
#   diarize_mode="normalize": like "label" (label_vtt_rel_path, label_out_rel_path, backup_rel_path,
#                      allow_overwrite) but the captions are cleaned up: "+"/"-" cues, splitting, timing;
#                      norm_max_chars / norm_max_sec tune the splitting
#   diarize_mode="glossary": text only (no audio): the terms of the glossary (ytglossary/) are put in place of
#                      the similar-sounding words; same paths as "normalize" (backup_rel_path, allow_overwrite)
#   glossary           bool   transcribe mode: the same correction as the last step of the generation
#   glossary_title     str    title of the video (helps to pick the topic of the glossary)
#   glossary_llm       bool   use the model check of doubtful replacements when YTCMS_GLOSSARY_LLM_URL is set (default true)
#   diarize_model      str    id of the embedding model (Info label "diarization_models"); default = the service default
def _options_from_request(request: ytcms_pb2.SubmitJobRequest) -> Dict[str, Any]:
    if not request.HasField("options"):
        return {}
    try:
        raw = MessageToDict(request.options)
    except Exception:
        return {}

    out: Dict[str, Any] = {}
    if "diarize" in raw:
        out["diarize"] = bool(raw.get("diarize"))
    if raw.get("diarize_mode"):
        out["diarize_mode"] = str(raw["diarize_mode"]).strip().lower()
    for k in ("label_vtt_rel_path", "label_out_rel_path", "backup_rel_path"):
        if raw.get(k):
            out[k] = _norm_rel(str(raw[k]))
    if "allow_overwrite" in raw:
        out["allow_overwrite"] = bool(raw.get("allow_overwrite"))
    if raw.get("num_speakers") not in (None, "", 0):
        n = _parse_int(raw.get("num_speakers"), 0)
        if n > 0:
            out["num_speakers"] = n
    if raw.get("threshold") not in (None, ""):
        t = _parse_float(raw.get("threshold"), -1.0)
        if t > 0:
            out["threshold"] = t
    if raw.get("diarize_model"):
        out["diarize_model"] = str(raw["diarize_model"]).strip()
    # recognition quality (transcribe mode)
    prof = str(raw.get("asr_profile") or "").strip().lower()
    if prof in ("default", "hard"):
        out["asr_profile"] = prof
    for k in ("cond_prev", "vad", "denoise", "fill_gaps"):
        if k in raw and raw.get(k) not in (None, ""):
            out[k] = bool(raw.get(k))
    if raw.get("temperature") not in (None, "", []):
        t = raw["temperature"]
        try:
            if isinstance(t, (list, tuple)):
                vals = [float(x) for x in t]
            else:
                vals = [float(x) for x in str(t).replace(";", ",").split(",") if x.strip() != ""]
            if vals and all(0.0 <= v <= 1.5 for v in vals):
                out["temperature"] = vals[0] if len(vals) == 1 else vals
        except (TypeError, ValueError):
            pass
    # glossary correction of terms
    if raw.get("glossary") not in (None, ""):
        out["glossary"] = str(raw.get("glossary")).strip().lower() in ("1", "true", "yes", "on")
    if raw.get("glossary_llm") not in (None, ""):
        out["glossary_llm"] = str(raw.get("glossary_llm")).strip().lower() in ("1", "true", "yes", "on")
    if raw.get("glossary_title"):
        out["glossary_title"] = str(raw["glossary_title"]).strip()[:300]
    # normalization (mode "normalize")
    if raw.get("norm_anchor") not in (None, ""):
        out["norm_anchor"] = str(raw.get("norm_anchor")).strip().lower() in ("1", "true", "yes", "on")
    for k, lo, hi in (("norm_max_chars", 20, 200), ("norm_max_sec", 1, 20)):
        if raw.get(k) not in (None, ""):
            v = _parse_float(raw.get(k), -1.0)
            if lo <= v <= hi:
                out[k] = v
    return out


def _derive_label_out(label_in: str) -> str:
    stem = label_in[:-4] if label_in.lower().endswith(".vtt") else label_in
    return f"{stem}.diarized.vtt"


def _map_status_to_state(raw: str) -> int:
    st = (raw or "").strip().upper()
    if st in ("QUEUED",):
        return ytcms_pb2.JobStatus.QUEUED
    if st in ("PROCESSING", "RUNNING"):
        return ytcms_pb2.JobStatus.RUNNING
    if st in ("DONE",):
        return ytcms_pb2.JobStatus.DONE
    if st in ("ERROR", "FAILED", "FAIL"):
        return ytcms_pb2.JobStatus.FAILED
    if st in ("CANCELED", "CANCELLED"):
        return ytcms_pb2.JobStatus.CANCELED
    return ytcms_pb2.JobStatus.STATE_UNSPECIFIED


def _parse_int(val: Any, default: int) -> int:
    try:
        return int(val)
    except Exception:
        return default


def _parse_float(val: Any, default: float) -> float:
    try:
        return float(val)
    except Exception:
        return default


def _job_status_from_job(job_id: str, job_info: Dict[str, Any]) -> ytcms_pb2.JobStatus:
    raw_status = job_info.get("status") or ""
    percent = _parse_int(job_info.get("percent"), -1)
    if percent < 0:
        percent = 0
    if percent > 100:
        percent = 100

    err = (job_info.get("error") or "").strip()
    state = _map_status_to_state(raw_status)

    st = ytcms_pb2.JobStatus(
        job_id=job_id,
        state=state,
        percent=percent,
        message=err if err else "",
    )
    if err:
        st.error.CopyFrom(ytcms_pb2.JobError(code="error", message=err))
    return st


_SUBMIT_LOCK = threading.Lock()      # "is there such a job already" + "create it" must not interleave


class CaptionsServiceImpl(ytcms_pb2_grpc.CaptionsServiceServicer):
    def __init__(self, queue):
        self.queue = queue

    def SubmitJob(self, request: ytcms_pb2.SubmitJobRequest, context) -> ytcms_pb2.JobAck:
        locked = False
        try:
            video_id = (request.video_id or "").strip()
            if not video_id:
                return ytcms_pb2.JobAck(accepted=False, reused=False, message="video_id is required")

            lang = (request.lang or "auto").strip() or "auto"
            task = (request.task or "transcribe").strip() or "transcribe"
            idem = (request.idempotency_key or "").strip()

            if not request.source or not request.source.storage:
                return ytcms_pb2.JobAck(accepted=False, reused=False, message="source.storage is required")
            src_addr = (request.source.storage.address or "").strip()
            if not src_addr:
                return ytcms_pb2.JobAck(accepted=False, reused=False, message="source.storage.address is required")

            src_rel = _norm_rel(request.source.rel_path)
            if not src_rel:
                return ytcms_pb2.JobAck(accepted=False, reused=False, message="source.rel_path is required")

            if not request.output or not request.output.storage:
                return ytcms_pb2.JobAck(accepted=False, reused=False, message="output.storage is required")
            out_addr = (request.output.storage.address or "").strip()
            if not out_addr:
                return ytcms_pb2.JobAck(accepted=False, reused=False, message="output.storage.address is required")

            out_base = _norm_rel(request.output.base_rel_dir)
            if not out_base:
                base = src_rel.rsplit("/", 1)[0] if "/" in src_rel else ""
                out_base = _join_rel(base, "captions")

            # Fixed artifact names expected by YurTube app
            vtt_rel = _join_rel(out_base, "captions.vtt")
            meta_rel = _join_rel(out_base, "captions.meta.json")

            # Optional job options (diarization etc.)
            opts = _options_from_request(request)
            mode = opts.get("diarize_mode") or "transcribe"
            if mode not in ("transcribe", "label", "normalize", "glossary"):
                return ytcms_pb2.JobAck(accepted=False, reused=False, message=f"unknown diarize_mode: {mode}")

            if opts.get("diarize_model") and (opts.get("diarize") or mode == "label"):
                ids = [m["id"] for m in diarization_models()[0]]
                if opts["diarize_model"] not in ids:
                    return ytcms_pb2.JobAck(
                        accepted=False, reused=False,
                        message=f"unknown diarization model: {opts['diarize_model']} (available: {', '.join(ids) or 'none'})")

            if mode == "glossary" and not load_glossary(settings.glossary_dir, settings.glossary_autosort).terms:
                return ytcms_pb2.JobAck(accepted=False, reused=False,
                                        message="the glossary of this server is empty (see YTCMS_GLOSSARY_DIR, README)")

            if mode in ("label", "normalize", "glossary"):
                if mode == "label":
                    ok, why = diarization_available()
                    if not ok:
                        return ytcms_pb2.JobAck(accepted=False, reused=False, message=f"diarization is not available: {why}")

                label_in = opts.get("label_vtt_rel_path") or ""
                if not label_in:
                    return ytcms_pb2.JobAck(accepted=False, reused=False, message="label_vtt_rel_path is required for diarize_mode=label/normalize")
                label_out = opts.get("label_out_rel_path") or _derive_label_out(label_in)
                if _has_dotdot(label_in) or _has_dotdot(label_out) or _has_dotdot(opts.get("backup_rel_path") or ""):
                    return ytcms_pb2.JobAck(accepted=False, reused=False, message="'..' is not allowed in paths")
                if label_out == label_in and not opts.get("allow_overwrite"):
                    return ytcms_pb2.JobAck(accepted=False, reused=False, message="label_out_rel_path equals label_vtt_rel_path (set allow_overwrite to do it in place)")

                opts["label_out_rel_path"] = label_out
                if mode == "label":
                    opts["diarize"] = True
                vtt_rel = label_out
                stem = label_out[:-4] if label_out.lower().endswith(".vtt") else label_out
                # in-place labelling must not clobber the Whisper meta (model, language) of the same captions
                if label_out == label_in:
                    meta_rel = {"label": f"{stem}.diarization.json", "glossary": f"{stem}.glossary.json"}.get(mode, f"{stem}.normalize.json")
                else:
                    meta_rel = f"{stem}.meta.json"

            _SUBMIT_LOCK.acquire()
            locked = True
            # the same idempotency key while that job is queued or running = the same request: join it, do not queue
            # one more (they would all write the same captions.vtt)
            existing = storage.find_active_by_idem(idem) if idem else None
            if existing:
                logger.info(f"SubmitJob reused job_id={existing} video_id={video_id} idempotency_key={idem}")
                return ytcms_pb2.JobAck(job_id=existing, accepted=True, reused=True, message="reused")

            job_id = uuid.uuid4().hex

            storage.create_job_v2(
                job_id=job_id,
                video_id=video_id,
                lang=lang,
                task=task,
                source={
                    "address": src_addr,
                    "tls": bool(request.source.storage.tls),
                    "token": (request.source.storage.token or ""),
                    "rel_path": src_rel,
                },
                output={
                    "address": out_addr,
                    "tls": bool(request.output.storage.tls),
                    "token": (request.output.storage.token or ""),
                    "base_rel_dir": out_base,
                },
                vtt_rel_path=vtt_rel,
                meta_rel_path=meta_rel,
                idempotency_key=idem,
                options=opts,
            )

            # claim of the output folder (see utils/claim_ut.py): older jobs of OTHER servers for this video stop
            _SUBMIT_LOCK.release()
            locked = False
            if settings.claim_guard:
                write_claim(address=out_addr, tls=bool(request.output.storage.tls),
                            token=(request.output.storage.token or ""),
                            captions_dir_rel=_norm_rel(os.path.dirname(vtt_rel)) or out_base,
                            node=settings.node_id, job_id=job_id, ts=time.time(), mode=mode)

            logger.info(
                f"SubmitJob accepted job_id={job_id} video_id={video_id} "
                f"src={src_rel} out={out_base} lang={lang} task={task} options={opts}"
            )
            return ytcms_pb2.JobAck(job_id=job_id, accepted=True, reused=False, message="queued")

        except Exception as e:
            logger.error(f"SubmitJob failed: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return ytcms_pb2.JobAck(accepted=False, reused=False, message=str(e))
        finally:
            if locked:
                _SUBMIT_LOCK.release()

    def GetStatus(self, request: ytcms_pb2.GetStatusRequest, context) -> ytcms_pb2.GetStatusReply:
        job_id = (request.job_id or "").strip()
        if not job_id:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "job_id is required")

        job_info = storage.get_job_info(job_id)
        if not job_info:
            st = ytcms_pb2.JobStatus(
                job_id=job_id,
                state=ytcms_pb2.JobStatus.FAILED,
                percent=0,
                message="Job not found",
            )
            st.error.CopyFrom(ytcms_pb2.JobError(code="not_found", message="Job not found"))
            return ytcms_pb2.GetStatusReply(status=st)

        return ytcms_pb2.GetStatusReply(status=_job_status_from_job(job_id, job_info))

    def CancelJob(self, request: ytcms_pb2.CancelJobRequest, context) -> ytcms_pb2.CancelJobReply:
        job_id = (request.job_id or "").strip()
        if not job_id:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "job_id is required")
        r = storage.request_cancel(job_id)
        logger.info(f"CancelJob job_id={job_id} -> {r}")
        return ytcms_pb2.CancelJobReply(ok=bool(r["ok"]), state=str(r["state"]), message=str(r["message"]))

    def GetResult(self, request: ytcms_pb2.GetResultRequest, context) -> ytcms_pb2.JobResult:
        job_id = (request.job_id or "").strip()
        if not job_id:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "job_id is required")

        job_info = storage.get_job_info(job_id)
        if not job_info:
            context.set_code(grpc.StatusCode.NOT_FOUND)
            context.set_details("Job not found")
            res = ytcms_pb2.JobResult(state=ytcms_pb2.JobStatus.FAILED, message="Job not found")
            res.error.CopyFrom(ytcms_pb2.JobError(code="not_found", message="Job not found"))
            return res

        state = _map_status_to_state(job_info.get("status") or "")
        err = (job_info.get("error") or "").strip()

        res = ytcms_pb2.JobResult(
            state=state,
            message=err if err else "",
            detected_lang=(job_info.get("detected_lang") or "").strip(),
            vtt_rel_path=_norm_rel(job_info.get("vtt_rel_path") or ""),
            meta_rel_path=_norm_rel(job_info.get("meta_rel_path") or ""),
            duration_sec=_parse_float(job_info.get("duration_sec"), 0.0),
            model=(job_info.get("model") or "").strip(),
            device=(job_info.get("device") or "").strip(),
            compute_type=(job_info.get("compute_type") or "").strip(),
            task=(job_info.get("task") or "").strip(),
        )
        if err:
            res.error.CopyFrom(ytcms_pb2.JobError(code="error", message=err))

        # Extra, non-breaking info for the app: whether speaker tags are present.
        res.meta.update({
            "diarized": (job_info.get("diarized") or "0") == "1",
            "speakers": _parse_int(job_info.get("speakers"), 0),
            "diarize_error": (job_info.get("diarize_error") or "").strip(),
        })
        return res

    def DeleteCaptions(self, request: ytcms_pb2.DeleteCaptionsRequest, context) -> ytcms_pb2.DeleteCaptionsReply:
        """
        Variant A: delete {storage_rel}/captions recursively in ytstorage.
        """
        try:
            if not request.storage or not (request.storage.address or "").strip():
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, "storage.address is required")

            storage_rel = _norm_rel(request.storage_rel)
            if not storage_rel:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, "storage_rel is required")

            captions_dir = _join_rel(storage_rel, "captions")

            try:
                storage_remove(
                    address=request.storage.address,
                    tls=bool(request.storage.tls),
                    token=(request.storage.token or ""),
                    rel_path=captions_dir,
                    recursive=True,
                )
            except grpc.RpcError as e:
                # nothing to delete (the folder is already gone, e.g. after a failed job) is not an error
                if e.code() != grpc.StatusCode.NOT_FOUND:
                    raise
                logger.info(f"DeleteCaptions: nothing to delete storage_rel={storage_rel}")

            logger.info(f"DeleteCaptions ok storage_rel={storage_rel}")
            return ytcms_pb2.DeleteCaptionsReply(ok=True, message="deleted")

        except grpc.RpcError:
            raise
        except Exception as e:
            logger.error(f"DeleteCaptions failed: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return ytcms_pb2.DeleteCaptionsReply(ok=False, message=str(e))