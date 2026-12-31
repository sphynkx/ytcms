import os
import json
import time
import logging
import threading
import asyncio
import tempfile
import subprocess
from typing import Any, Dict, List, Optional, Tuple

import grpc

from config import get_settings
from jobs.storage import storage
from provider.faster_whisper_prv import get_provider
from provider.diarization_prv import get_diarizer, diarization_available
from utils.diarize_ut import label_vtt_text, Turn
from utils.normalize_ut import normalize_vtt, Params as NormParams
from utils.audio_ut import WavFile
from utils.glossary_ut import Params as GlosParams, correct_vtt, llm_check_factory, load_glossary
from utils.punct_ut import punct_llm_factory
from utils.claim_ut import JobStopped, read_claim, superseded, write_claim, claim_rel

from utils.ytstorage_client import download_to_file, mkdirs, upload_bytes

settings = get_settings()
logging.basicConfig(level=getattr(logging, settings.log_level), format='%(asctime)s [ytcms-worker] %(message)s', datefmt='%H:%M:%S')
logger = logging.getLogger("worker")


def _parse_bool01(v: str) -> bool:
    return str(v or "").strip() in ("1", "true", "True", "yes", "on")


def _norm_rel(p: str) -> str:
    return (p or "").replace("\\", "/").strip().lstrip("/")


def _load_options(raw: Any) -> Dict[str, Any]:
    """Job options were validated and stored as JSON by the gRPC layer (server/service_impl_srvr.py)."""
    if not raw:
        return {}
    try:
        obj = json.loads(raw) if isinstance(raw, (str, bytes)) else dict(raw)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        logger.warning("Job options are not valid JSON, ignored")
        return {}


def _ffmpeg_extract_audio(src_video_abs: str, dst_wav_abs: str, audio_filter: str = "") -> None:
    """
    Extract mono 16kHz 16-bit wav for whisper (and for diarization: it needs exactly this format).
    You can later tune via SubmitJobRequest.options.
    """
    cmd = [
        "ffmpeg",
        "-y",
        "-i", src_video_abs,
        "-vn",
    ]
    if audio_filter:
        cmd += ["-af", audio_filter]
    cmd += [
        "-ac", "1",
        "-ar", "16000",
        "-f", "wav",
        dst_wav_abs,
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({p.returncode}): {p.stderr.decode('utf-8', 'ignore')[:2000]}")


class JobQueue:
    def __init__(self):
        self.workers = []
        self.running = False

    async def init(self):
        logger.info("Initializing Provider (loading model into shared memory)...")
        get_provider(settings.model, settings.device, settings.compute_type)
        logger.info("Provider initialized.")
        ok, why = diarization_available()
        logger.info(f"Diarization: {'available' if ok else 'not available'} ({why})")

    async def start_workers(self):
        await self.init()
        try:
            from jobs.storage import storage as _st
            _st.interrupt_orphans()
        except Exception:
            logger.exception("cannot check the jobs interrupted by the previous run")

        self.running = True
        for i in range(settings.worker_concurrency):
            t = threading.Thread(target=self._worker_loop, args=(i,), daemon=True)
            t.start()
            self.workers.append(t)
        logger.info(f"Started {len(self.workers)} worker threads.")

    async def stop(self):
        logger.info("Stopping workers...")
        self.running = False

    async def close(self):
        for t in self.workers:
            if t.is_alive():
                t.join(timeout=1.0)
        logger.info("Workers stopped.")

    def _worker_loop(self, worker_id):
        logger.info(f"Worker-{worker_id} started.")
        provider = get_provider(settings.model, settings.device, settings.compute_type)

        while self.running:
            try:
                job_id = storage.pop_task()
                if not job_id:
                    continue
                asyncio.run(self._process_job(job_id, provider))
            except Exception as e:
                logger.error(f"Worker-{worker_id} loop error: {e}")
                time.sleep(1)

    # ------------------------------------------------------------------
    # diarization helper
    # ------------------------------------------------------------------
    def _run_diarization(self, job_id: str, audio_abs: str, opts: Dict[str, Any], lo: int, hi: int) -> List[Turn]:
        """Blocking. Maps the diarizer progress (0..1) onto job percent lo..hi."""
        last = {"pct": -1}

        def cb(frac: float) -> None:
            pct = int(lo + (hi - lo) * max(0.0, min(1.0, frac)))
            if pct != last["pct"]:
                last["pct"] = pct
                self._check_cancel(job_id)
                storage.update_status(job_id, percent=pct)

        return get_diarizer().diarize(
            audio_abs,
            num_speakers=opts.get("num_speakers"),
            threshold=opts.get("threshold"),
            model=opts.get("diarize_model"),
            progress_cb=cb,
        )

    @staticmethod
    def _model_spec(opts: Optional[Dict[str, Any]]):
        """Catalog entry of the embedding model of this job (None if it cannot be resolved)."""
        try:
            return get_diarizer().resolve_model((opts or {}).get("diarize_model"))
        except Exception:
            return None

    def _label(self, vtt_text: str, turns: List[Turn], opts: Optional[Dict[str, Any]] = None):
        try:
            exact = int((opts or {}).get("num_speakers") or 0)
        except (TypeError, ValueError):
            exact = 0
        spec = self._model_spec(opts)
        ratio = spec.min_speaker_ratio if (spec and spec.min_speaker_ratio is not None) else settings.diarize_min_speaker_ratio
        return label_vtt_text(
            vtt_text,
            turns,
            prefix=settings.diarize_class_prefix,
            min_speaker_sec=settings.diarize_min_speaker_sec,
            min_speaker_ratio=ratio,
            max_speakers=settings.diarize_max_speakers,
            nearest_sec=settings.diarize_nearest_sec,
            exact_speakers=exact,
        )

    # ------------------------------------------------------------------
    # cancel / superseded checks
    # ------------------------------------------------------------------
    @staticmethod
    def _check_cancel(job_id: str) -> None:
        if storage.is_cancel_requested(job_id):
            raise JobStopped("canceled")

    def _retry_storage(self, job_id: str, what: str, fn):
        """
        The storage of the engine is unreachable (the server is off, the network is down): the result of a long job
        (an hour of diarization) must not be thrown away. Wait and try again for YTCMS_DELIVER_RETRY_SEC; a cancel request
        stops the waiting. Any other error is raised at once.
        """
        limit = float(getattr(settings, "deliver_retry_sec", 0) or 0)
        deadline = time.time() + limit
        delay = 20.0
        while True:
            try:
                return fn()
            except JobStopped:
                raise
            except Exception as e:
                code = e.code() if isinstance(e, grpc.RpcError) and hasattr(e, "code") else None
                unreachable = code in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED) \
                    or isinstance(e, (ConnectionError, TimeoutError))
                if not unreachable or time.time() + delay > deadline:
                    raise
                logger.warning(f"job_id={job_id}: storage unreachable ({what}), the result is kept, next try in {int(delay)}s "
                               f"(gives up in {int(deadline - time.time())}s)")
                end = time.time() + delay
                while time.time() < end:
                    self._check_cancel(job_id)
                    time.sleep(min(5.0, max(0.1, end - time.time())))
                delay = min(delay * 2, 300.0)

    def _up(self, job_id: str, **kw) -> None:
        self._retry_storage(job_id, "upload " + str(kw.get("rel_path") or ""), lambda: upload_bytes(**kw))

    def _check_claim(self, job_id: str, *, address: str, tls: bool, token: str, captions_dir: str, created_at: float) -> None:
        """Another server took the same video after this job was submitted: stop, write nothing."""
        if not settings.claim_guard:
            return
        claim = read_claim(address=address, tls=tls, token=token, captions_dir_rel=captions_dir)
        stale, why = superseded(claim, node=settings.node_id, job_id=job_id, created_at=created_at)
        if stale:
            raise JobStopped(why)

    # ------------------------------------------------------------------
    async def _process_job(self, job_id, provider):
        job_info = storage.get_job_info(job_id)
        if not job_info:
            logger.error(f"Job {job_id} popped but not found in storage.")
            return

        if (job_info.get("status") or "").upper() not in ("QUEUED", ""):
            logger.info(f"Job {job_id} skipped: status={job_info.get('status')}")
            return

        video_id = job_info.get("video_id")
        lang_req = job_info.get("lang") or "auto"
        task = job_info.get("task") or "transcribe"
        try:
            created_at = float(job_info.get("created_at") or 0.0)
        except (TypeError, ValueError):
            created_at = 0.0

        src_address = job_info.get("src_address") or ""
        src_tls = _parse_bool01(job_info.get("src_tls"))
        src_token = job_info.get("src_token") or ""
        src_rel_path = _norm_rel(job_info.get("src_rel_path") or "")

        out_address = job_info.get("out_address") or ""
        out_tls = _parse_bool01(job_info.get("out_tls"))
        out_token = job_info.get("out_token") or ""
        out_base_rel_dir = _norm_rel(job_info.get("out_base_rel_dir") or "")

        vtt_rel_path = _norm_rel(job_info.get("vtt_rel_path") or "")
        meta_rel_path = _norm_rel(job_info.get("meta_rel_path") or "")

        opts = _load_options(job_info.get("options"))
        mode = opts.get("diarize_mode") or "transcribe"
        label_only = mode == "label"
        normalize_only = mode == "normalize"
        glossary_only = mode == "glossary"
        text_only = label_only or normalize_only or glossary_only      # no recognition: meta without model fields
        want_diarize = (bool(opts.get("diarize")) or label_only) and not (normalize_only or glossary_only)

        # recognition quality options (see server/service_impl_srvr.py)
        hard = opts.get("asr_profile") == "hard"
        asr_opts: Dict[str, Any] = {k: opts[k] for k in ("asr_profile", "cond_prev", "vad", "temperature") if k in opts}
        asr_opts["fill_gaps"] = bool(opts.get("fill_gaps", hard))
        want_denoise = bool(opts.get("denoise", hard))

        logger.info(f"Processing job_id={job_id} video_id={video_id} mode={mode} task={task} lang={lang_req} "
                    f"diarize={want_diarize} src={src_rel_path}")

        captions_dir = _norm_rel(os.path.dirname(vtt_rel_path)) or out_base_rel_dir
        # a job of another server that was submitted before ours is not stopped by us; ours is checked here
        try:
            self._check_claim(job_id, address=out_address, tls=out_tls, token=out_token,
                              captions_dir=captions_dir, created_at=created_at)
        except JobStopped as e:
            logger.warning(f"job_id={job_id}: {e}")
            storage.update_status(job_id, status="CANCELED", error_msg=str(e))
            return

        storage.update_status(job_id, status="PROCESSING", percent=0)

        tmpdir = tempfile.mkdtemp(prefix="ytcms_")
        src_video_abs = os.path.join(tmpdir, "source.video")
        audio_abs = os.path.join(tmpdir, "audio.wav")
        asr_audio_abs = os.path.join(tmpdir, "audio_asr.wav")
        old_vtt_abs = os.path.join(tmpdir, "existing.vtt")

        try:
            if not glossary_only:                 # the glossary mode works with the text only
                # 1) download
                download_to_file(
                    address=src_address,
                    tls=src_tls,
                    token=src_token,
                    rel_path=src_rel_path,
                    dst_abs=src_video_abs,
                )

                # 2) extract audio
                _ffmpeg_extract_audio(src_video_abs, audio_abs)

            start_time = time.time()

            dz_ok, dz_why = diarization_available() if want_diarize else (False, "not requested")
            dz_info: Dict[str, Any] = {"requested": want_diarize, "diarized": False, "speakers": 0, "error": ""}
            meta: Dict[str, Any] = {}
            norm_info: Optional[Dict[str, Any]] = None
            glos_info: Optional[Dict[str, Any]] = None

            if glossary_only:
                # ---- glossary mode: terms of the glossary instead of similar-sounding words, text only ----
                storage.update_status(job_id, percent=5)
                label_in = _norm_rel(opts.get("label_vtt_rel_path") or "")
                download_to_file(address=out_address, tls=out_tls, token=out_token, rel_path=label_in, dst_abs=old_vtt_abs)
                with open(old_vtt_abs, "rb") as f:
                    old_raw = f.read()
                backup_rel = _norm_rel(opts.get("backup_rel_path") or "")
                self._check_cancel(job_id)
                self._check_claim(job_id, address=out_address, tls=out_tls, token=out_token,
                                  captions_dir=captions_dir, created_at=created_at)
                if backup_rel and backup_rel != label_in:
                    # the version before the run (the user's text) is kept every time
                    self._up(job_id, address=out_address, tls=out_tls, token=out_token,
                                 rel_path=backup_rel, payload=old_raw, overwrite=True)
                    logger.info(f"job_id={job_id}: backup written to {backup_rel}")
                storage.update_status(job_id, percent=20)
                vtt_payload, glos_info = self._glossary(job_id, old_raw.decode("utf-8-sig", "replace"), opts)
                meta = {"lang": lang_req}
                storage.update_status(job_id, percent=95)

            elif normalize_only:
                # ---- normalize mode: no Whisper, no diarization: clean up hand-edited captions ----
                storage.update_status(job_id, percent=5)
                label_in = _norm_rel(opts.get("label_vtt_rel_path") or "")
                download_to_file(address=out_address, tls=out_tls, token=out_token, rel_path=label_in, dst_abs=old_vtt_abs)
                with open(old_vtt_abs, "rb") as f:
                    old_raw = f.read()
                backup_rel = _norm_rel(opts.get("backup_rel_path") or "")
                if backup_rel and backup_rel != label_in:
                    # even the backup is a write: a canceled / superseded job makes none
                    self._check_cancel(job_id)
                    self._check_claim(job_id, address=out_address, tls=out_tls, token=out_token,
                                      captions_dir=captions_dir, created_at=created_at)
                    # the backup of the version BEFORE normalization is written every time: it is the user's text
                    self._up(job_id, address=out_address, tls=out_tls, token=out_token,
                                 rel_path=backup_rel, payload=old_raw, overwrite=True)
                    logger.info(f"job_id={job_id}: backup written to {backup_rel}")
                storage.update_status(job_id, percent=20)
                prm = NormParams(
                    max_chars=int(opts.get("norm_max_chars") or settings.norm_max_chars),
                    max_sec=float(opts.get("norm_max_sec") or settings.norm_max_sec),
                    min_sec=settings.norm_min_sec,
                    prefix=settings.diarize_class_prefix,
                )
                wavf = None
                try:
                    wavf = WavFile(audio_abs)
                except Exception as e:
                    logger.warning(f"job_id={job_id}: audio not usable for the pause detection, text is spread evenly: {e}")
                asr_fn = None
                want_anchor = opts.get("norm_anchor")
                if want_anchor is None:
                    want_anchor = settings.norm_anchor
                if wavf is not None and want_anchor:
                    budget = {"left": float(settings.norm_anchor_max_sec)}

                    def asr_fn(lo, hi, _text, _prov=provider, _wav=audio_abs, _lang=lang_req, _b=budget):
                        # Whisper over the window: the recognized words become anchors of the placement.
                        # The total audio per job is limited, after that the plain placement is used.
                        span = hi - lo
                        self._check_cancel(job_id)
                        if span > 240.0 or _b["left"] < span:
                            return []
                        _b["left"] -= span
                        return _prov.recognize_window(_wav, lo, hi, _lang)
                try:
                    vtt_payload, nrep = normalize_vtt(old_raw.decode("utf-8-sig", "replace"), wavf, prm, asr_fn)
                finally:
                    if wavf:
                        wavf.close()
                norm_info = nrep.as_dict()
                meta = {"lang": lang_req}
                storage.update_status(job_id, percent=95)
                logger.info(f"job_id={job_id}: normalized {norm_info['cues_in']} -> {norm_info['cues_out']} cues, "
                            f"+{norm_info['plus']} -{norm_info['minus']} soft={norm_info['soft']} "
                            f"anchors={norm_info.get('anchors', 0)} in {norm_info.get('anchored_runs', 0)} runs "
                            f"warnings={norm_info['warnings_total']}")

            elif label_only:
                # ---- label mode: no Whisper, only speaker tags for an existing VTT ----
                if not dz_ok:
                    raise RuntimeError(f"diarization is not available: {dz_why}")

                storage.update_status(job_id, percent=5)

                label_in = _norm_rel(opts.get("label_vtt_rel_path") or "")
                download_to_file(
                    address=out_address,
                    tls=out_tls,
                    token=out_token,
                    rel_path=label_in,
                    dst_abs=old_vtt_abs,
                )
                with open(old_vtt_abs, "rb") as f:
                    old_raw = f.read()
                old_vtt = old_raw.decode("utf-8-sig", "replace")

                # In-place labelling: keep the very first version of the file as a backup
                # (an existing backup is never overwritten).
                backup_rel = _norm_rel(opts.get("backup_rel_path") or "")
                if backup_rel and backup_rel != label_in:
                    try:
                        download_to_file(
                            address=out_address, tls=out_tls, token=out_token,
                            rel_path=backup_rel, dst_abs=os.path.join(tmpdir, "backup.probe"),
                        )
                        logger.info(f"job_id={job_id}: backup {backup_rel} already exists, kept")
                    except Exception:
                        self._up(job_id, address=out_address, tls=out_tls, token=out_token,
                                     rel_path=backup_rel, payload=old_raw, overwrite=False)
                        logger.info(f"job_id={job_id}: backup written to {backup_rel}")

                turns = self._run_diarization(job_id, audio_abs, opts, 5, 90)
                vtt_payload, info = self._label(old_vtt, turns, opts)
                dz_info.update(diarized=info["speakers"] >= 2, speakers=info["speakers"], **{
                    "cues": info["cues"], "cues_labelled": info["cues_labelled"], "raw_clusters": info["raw_clusters"],
                    "raw_speaker_sec": info["raw_speaker_sec"]})
                meta = {"lang": lang_req}
                storage.update_status(job_id, percent=95)

            else:
                # ---- normal mode: Whisper (+ optional diarization) ----
                # Whisper gets the first part of the progress bar if diarization follows.
                scale = 0.8 if (want_diarize and dz_ok) else 1.0

                def progress_callback(p_float: float):
                    pct = int(p_float * 100 * scale)
                    if pct > 100:
                        pct = 100
                    self._check_cancel(job_id)
                    storage.update_status(job_id, percent=pct)

                # the recognition copy of the audio may be cleaned up; diarization keeps the original
                asr_in = audio_abs
                if want_denoise and settings.enhance_filter:
                    try:
                        _ffmpeg_extract_audio(src_video_abs, asr_audio_abs, settings.enhance_filter)
                        asr_in = asr_audio_abs
                        logger.info(f"job_id={job_id}: audio cleaned up for recognition ({settings.enhance_filter})")
                    except Exception as e:
                        logger.warning(f"job_id={job_id}: audio clean-up failed, original audio used: {e}")

                segs, meta = await provider.transcribe(
                    video_path=asr_in,
                    lang=lang_req,
                    task=task,
                    progress_cb=progress_callback,
                    asr_opts=asr_opts,
                )

                # 3) build VTT
                vtt_lines = ["WEBVTT\n"]
                for s in segs:
                    start_s = self._format_timestamp(float(s["start"]))
                    end_s = self._format_timestamp(float(s["end"]))
                    text = (s.get("text") or "").strip()
                    vtt_lines.append(f"{start_s} --> {end_s}\n{text}\n")
                vtt_payload = "\n".join(vtt_lines)
                if not vtt_payload.endswith("\n"):
                    vtt_payload += "\n"

                # 3a) terms of the glossary (optional). A problem here must never lose the recognition.
                if opts.get("glossary"):
                    try:
                        vtt_payload, glos_info = self._glossary(job_id, vtt_payload, opts)
                    except JobStopped:
                        raise
                    except Exception as e:
                        logger.error(f"job_id={job_id}: glossary correction failed, captions kept as recognized: {e}")
                        glos_info = {"error": str(e)[:300]}

                # 3b) speaker labelling. Transcription took the longest time, so a diarization
                # problem must never lose it: on any error we keep the plain captions.
                if want_diarize:
                    if not dz_ok:
                        dz_info["error"] = dz_why
                        logger.warning(f"job_id={job_id}: diarization requested but not available: {dz_why}")
                    else:
                        try:
                            turns = self._run_diarization(job_id, audio_abs, opts, 80, 96)
                            labelled, info = self._label(vtt_payload, turns, opts)
                            vtt_payload = labelled
                            dz_info.update(diarized=info["speakers"] >= 2, speakers=info["speakers"], **{
                                "cues": info["cues"], "cues_labelled": info["cues_labelled"], "raw_clusters": info["raw_clusters"],
                    "raw_speaker_sec": info["raw_speaker_sec"]})
                        except Exception as e:
                            dz_info["error"] = str(e)[:300]
                            logger.error(f"job_id={job_id}: diarization failed, keeping plain captions: {e}")

            duration = time.time() - start_time

            # 4) write artifacts to ytstorage (fixed paths)
            # the last chance to stop: nothing is written for a canceled / superseded job
            self._check_cancel(job_id)
            self._retry_storage(job_id, "claim check", lambda: self._check_claim(
                job_id, address=out_address, tls=out_tls, token=out_token, captions_dir=captions_dir, created_at=created_at))
            self._retry_storage(job_id, "mkdirs", lambda: mkdirs(address=out_address, tls=out_tls, token=out_token,
                                rel_dir=_norm_rel(os.path.dirname(vtt_rel_path)) or out_base_rel_dir, exist_ok=True))
            self._up(job_id, address=out_address, tls=out_tls, token=out_token, rel_path=vtt_rel_path, payload=vtt_payload.encode("utf-8"), overwrite=True)

            meta_obj = {
                "video_id": video_id,
                "lang": (meta.get("lang") if isinstance(meta, dict) else None) or lang_req,
                "model": meta.get("model") if isinstance(meta, dict) and meta.get("model") else (None if text_only else settings.model),
                "device": meta.get("device") if isinstance(meta, dict) and meta.get("device") else (None if text_only else settings.device),
                "compute_type": meta.get("compute_type") if isinstance(meta, dict) and meta.get("compute_type") else (None if text_only else settings.compute_type),
                "duration_sec": float(meta.get("duration_sec")) if isinstance(meta, dict) and meta.get("duration_sec") else None,
                "task": task,
                "mode": mode,
                "source": "ytcms",
                "job_id": job_id,
            }
            if isinstance(meta, dict) and meta.get("hallucinations_removed") is not None:
                meta_obj["hallucinations_removed"] = int(meta.get("hallucinations_removed") or 0)
            if isinstance(meta, dict) and meta.get("gap_fill"):
                meta_obj["gap_fill"] = meta["gap_fill"]
            if not text_only:
                meta_obj["asr"] = {k: opts[k] for k in ("asr_profile", "cond_prev", "vad", "temperature", "fill_gaps", "denoise") if k in opts}
            if norm_info is not None:
                meta_obj["normalize"] = norm_info
            if glos_info is not None:
                meta_obj["glossary"] = glos_info
            if want_diarize:
                spec = self._model_spec(opts)
                meta_obj["diarization"] = dict(dz_info, backend=settings.diarize_backend,
                                               class_prefix=settings.diarize_class_prefix,
                                               model=spec.id if spec else (opts.get("diarize_model") or ""),
                                               threshold=opts.get("threshold") or (spec.threshold if spec else settings.diarize_threshold))
            self._up(job_id, address=out_address, tls=out_tls, token=out_token, rel_path=meta_rel_path, payload=json.dumps(meta_obj).encode("utf-8"), overwrite=True)

            storage.update_status(
                job_id,
                status="DONE",
                percent=100,
                result_meta={
                    "detected_lang": meta_obj["lang"],
                    "duration_sec": meta_obj.get("duration_sec") or "",
                    "model": meta_obj.get("model") or "",
                    "device": meta_obj.get("device") or "",
                    "compute_type": meta_obj.get("compute_type") or "",
                    "diarized": "1" if dz_info["diarized"] else "0",
                    "speakers": dz_info["speakers"],
                    "diarize_error": dz_info["error"],
                },
            )

            logger.info(f"Done job_id={job_id} time={duration:.2f}s vtt={vtt_rel_path} "
                        f"diarized={dz_info['diarized']} speakers={dz_info['speakers']}")

        except JobStopped as e:
            logger.warning(f"Stopped job_id={job_id}: {e}")
            storage.update_status(job_id, status="CANCELED", error_msg=str(e))
        except Exception as e:
            logger.error(f"Failed job_id={job_id}: {e}")
            storage.update_status(job_id, status="ERROR", error_msg=str(e))
        finally:
            try:
                for fn in (audio_abs, asr_audio_abs, src_video_abs, old_vtt_abs):
                    if os.path.exists(fn):
                        os.remove(fn)
            except Exception:
                pass
            try:
                import shutil
                shutil.rmtree(tmpdir, ignore_errors=True)
            except Exception:
                pass

    def _glossary(self, job_id: str, vtt_text: str, opts: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        """Corrects the terms of the glossary; returns (new text, report)."""
        g = load_glossary(settings.glossary_dir, settings.glossary_autosort)
        if not g.terms:
            logger.warning(f"job_id={job_id}: glossary is empty ({settings.glossary_dir}), nothing to correct")
            return vtt_text, {"terms": 0, "topics": [], "active_topics": [], "changes_total": 0, "changes": [],
                              "warning": "the glossary of this server is empty"}
        llm = None
        if settings.glossary_llm_url and opts.get("glossary_llm", True):
            inner = llm_check_factory(settings.glossary_llm_url, settings.glossary_llm_model, settings.glossary_llm_timeout)

            def llm(before, after, term, _inner=inner):
                self._check_cancel(job_id)
                return _inner(before, after, term)
        punct = None
        if settings.glossary_llm_url and settings.glossary_fix_punct and opts.get("glossary_llm", True):
            pin = punct_llm_factory(settings.glossary_llm_url, settings.glossary_llm_model, settings.punct_timeout)

            def punct(text, _inner=pin):
                self._check_cancel(job_id)
                return _inner(text)
        prm = GlosParams(punct_llm=punct, punct_min_chars=settings.punct_min_chars,
                         punct_chunk_words=settings.punct_chunk_words, punct_max_calls=settings.punct_max_calls, punct_max_sentence=settings.punct_max_sentence,
                         use_dict=settings.glossary_dict, dict_score=settings.glossary_dict_score,
                         real_score=settings.glossary_real_score,
                         lead_ratio=settings.glossary_lead_ratio,
                         score_active=settings.glossary_score, score_other=settings.glossary_score_other,
                         llm_sure=settings.glossary_llm_sure, fix_case=settings.glossary_fix_case,
                         fix_spaces=settings.glossary_fix_spaces,
                         fix_sentences=settings.glossary_fix_sentences, fix_ellipsis=settings.glossary_fix_ellipsis,
                         topic_min_hits=settings.glossary_topic_min_hits, topic_rel=settings.glossary_topic_rel)
        new_text, rep = correct_vtt(vtt_text, g, opts.get("glossary_title") or "", prm, llm)
        logger.info(f"job_id={job_id}: glossary: {rep['changes_total']} replacements, {rep.get('case_fixes', 0)} letter case, "
                    f"{rep.get('space_fixes', 0)} spaces, {rep.get('sentence_fixes', 0)} sentence starts, punctuation {rep.get('punct')}, topics in use {rep['active_topics']} (leading {rep.get('lead_topic')}) (hits {rep.get('topic_hits')}), "
                    f"rejected by the model {rep['rejected_by_model']}")
        return new_text, rep

    def _format_timestamp(self, seconds: float):
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours:02}:{minutes:02}:{secs:06.3f}"
