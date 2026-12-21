"""
Speaker diarization provider (who spoke when).

Backend: sherpa-onnx (https://github.com/k2-fsa/sherpa-onnx)
  - speaker segmentation: pyannote segmentation 3.0 exported to ONNX
  - speaker embeddings: any sherpa-onnx speaker embedding model
  - clustering: fast agglomerative clustering with a distance threshold
It runs on CPU through onnxruntime, needs no torch and no Hugging Face token.

The heavy work is done in a SEPARATE PROCESS (provider/diarize_worker.py):
the native code keeps the GIL for many seconds, which would freeze the gRPC
server (status polling timeouts) if it ran inside the service process.

This module imports nothing heavy, so ytcms starts (and works as before)
even when sherpa-onnx or the models are not installed.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import wave
from typing import Callable, List, Optional, Tuple

from config import get_settings
from utils.diarize_ut import Turn
from utils.diarize_models_ut import ModelSpec, get_catalog

logger = logging.getLogger("diarization")

_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diarize_worker.py")


class DiarizationUnavailable(RuntimeError):
    """Diarization is switched off or not installed correctly."""


def wav_duration_sec(path: str) -> float:
    try:
        with wave.open(path, "rb") as w:
            return w.getnframes() / float(w.getframerate() or 1)
    except (wave.Error, EOFError, OSError) as e:
        raise RuntimeError(f"cannot read audio for diarization: {e}")


class SherpaDiarizer:
    def __init__(self) -> None:
        self._s = get_settings()
        self._lock = threading.Lock()   # one diarization at a time: CPU is the bottleneck

    def resolve_model(self, model: Optional[str] = None) -> ModelSpec:
        """The embedding model for a job: the requested id, or the default one of the catalog."""
        spec = get_catalog(self._s).get(model)
        if spec is None:
            ids = ", ".join(m.id for m in get_catalog(self._s).available()) or "none"
            raise DiarizationUnavailable(
                f"diarization model {model!r} is not available (available: {ids}; run install/get_diarization_models.sh)")
        return spec

    def _check_ready(self) -> None:
        s = self._s
        if not s.diarize_enabled:
            raise DiarizationUnavailable("diarization is disabled (YTCMS_DIARIZE_ENABLED=false)")
        if not s.diarize_seg_model or not os.path.isfile(s.diarize_seg_model):
            raise DiarizationUnavailable(
                f"segmentation model not found: {s.diarize_seg_model!r} (run install/get_diarization_models.sh)")

    def diarize(
        self,
        wav_path: str,
        *,
        num_speakers: Optional[int] = None,
        threshold: Optional[float] = None,
        model: Optional[str] = None,
        emb_model_path: Optional[str] = None,
        progress_cb: Optional[Callable[[float], None]] = None,
    ) -> List[Turn]:
        """
        Returns speaker turns [(start, end, speaker_id), ...] sorted by start.
        wav_path: 16 kHz / mono / 16-bit wav (what the worker's ffmpeg step produces).
        num_speakers: exact number if known (overrides the threshold).
        threshold: clustering threshold override (default: the threshold of the chosen model).
        model: id of the embedding model from the catalog (default: the catalog default).
        emb_model_path: a .onnx file to use instead of a catalog model (calibration tool only).
        progress_cb: called with 0..1.
        """
        s = self._s
        self._check_ready()

        if emb_model_path:
            emb_path, thr_default = emb_model_path, s.diarize_threshold
            if not os.path.isfile(emb_path):
                raise DiarizationUnavailable(f"embedding model not found: {emb_path!r}")
        else:
            spec = self.resolve_model(model)
            emb_path, thr_default = spec.path, spec.threshold
        thr = float(threshold) if threshold is not None else thr_default
        ncl = int(num_speakers) if num_speakers and int(num_speakers) > 0 else -1

        dur = wav_duration_sec(wav_path)
        if s.diarize_max_audio_sec and dur > s.diarize_max_audio_sec:
            raise DiarizationUnavailable(
                f"audio is too long for diarization: {dur:.0f}s > {s.diarize_max_audio_sec:.0f}s")

        cmd = [
            sys.executable, _WORKER, wav_path,
            "--seg-model", s.diarize_seg_model,
            "--emb-model", emb_path,
            "--threshold", repr(thr),
            "--num-speakers", str(ncl),
            "--num-threads", str(s.diarize_num_threads),
            "--min-on", repr(s.diarize_min_duration_on),
            "--min-off", repr(s.diarize_min_duration_off),
        ]
        if s.diarize_turn_cluster and ncl >= 2:
            cmd += ["--turn-cluster", "1", "--turn-min-sec", repr(s.diarize_turn_min_sec)]

        with self._lock:
            logger.info(f"Diarizing {dur:.0f}s of audio in a subprocess "
                        f"(model={os.path.basename(emb_path)}, threshold={thr}, num_speakers={ncl})")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)

            # drain stderr so the child never blocks on a full pipe; keep the tail for diagnostics
            err_tail: List[str] = []

            def _drain() -> None:
                for line in proc.stderr:  # type: ignore[union-attr]
                    err_tail.append(line)
                    del err_tail[:-30]

            t_err = threading.Thread(target=_drain, daemon=True)
            t_err.start()

            timed_out = {"v": False}

            def _kill() -> None:
                timed_out["v"] = True
                try:
                    proc.kill()
                except Exception:
                    pass

            timer: Optional[threading.Timer] = None
            if s.diarize_timeout_sec and s.diarize_timeout_sec > 0:
                timer = threading.Timer(s.diarize_timeout_sec, _kill)
                timer.daemon = True
                timer.start()

            turns: Optional[List[Turn]] = None
            err_msg = ""
            try:
                for line in proc.stdout:  # type: ignore[union-attr]
                    tag, _, payload = line.rstrip("\n").partition(" ")
                    if tag == "P" and progress_cb:
                        try:
                            progress_cb(float(payload))
                        except Exception:
                            pass
                    elif tag == "R":
                        turns = [(float(a), float(b), int(c)) for a, b, c in json.loads(payload)]
                    elif tag == "I":
                        logger.info(f"diarization: {payload}")
                    elif tag == "E":
                        err_msg = payload
                rc = proc.wait()
            finally:
                if timer:
                    timer.cancel()
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                t_err.join(timeout=2)

        if timed_out["v"]:
            raise RuntimeError(f"diarization timed out after {s.diarize_timeout_sec:.0f}s")
        if rc == 3:
            raise DiarizationUnavailable(err_msg or "diarization is not available")
        if rc != 0 or turns is None:
            tail = "".join(err_tail)[-500:].strip()
            raise RuntimeError(f"diarization process failed (rc={rc}): {err_msg or tail or 'no details'}")

        logger.info(f"Diarization done: {len(turns)} turns, {len({t[2] for t in turns})} raw speakers")
        return turns


_diarizer: Optional[SherpaDiarizer] = None
_diarizer_lock = threading.Lock()


def get_diarizer() -> SherpaDiarizer:
    global _diarizer
    with _diarizer_lock:
        if _diarizer is None:
            backend = get_settings().diarize_backend
            if backend != "sherpa":
                raise DiarizationUnavailable(f"unknown diarization backend {backend!r}")
            _diarizer = SherpaDiarizer()
        return _diarizer


def diarization_available() -> Tuple[bool, str]:
    """Cheap check (no model loading, no subprocess) used for Info labels and early rejects."""
    s = get_settings()
    if not s.diarize_enabled:
        return False, "disabled"
    try:
        import importlib.util
        if importlib.util.find_spec("sherpa_onnx") is None:
            return False, "sherpa-onnx is not installed"
    except Exception as e:
        return False, f"sherpa-onnx check failed: {e}"
    if not s.diarize_seg_model or not os.path.isfile(s.diarize_seg_model):
        return False, f"model missing: {s.diarize_seg_model}"
    cat = get_catalog(s)
    if not cat.available():
        return False, "no embedding model available (run install/get_diarization_models.sh)"
    return True, "ok"


def diarization_models() -> Tuple[List[dict], str]:
    """([{id, title, threshold, default}, ...] of the available models, default id) - for Info and the checks."""
    cat = get_catalog(get_settings())
    return cat.public_list(), cat.default_id
