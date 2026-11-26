"""
Speaker diarization provider (who spoke when).

Backend: sherpa-onnx (https://github.com/k2-fsa/sherpa-onnx)
  - speaker segmentation: pyannote segmentation 3.0 exported to ONNX
  - speaker embeddings: any sherpa-onnx speaker embedding model
  - clustering: fast agglomerative clustering with a distance threshold
It runs on CPU through onnxruntime, needs no torch and no Hugging Face token.

The module imports sherpa_onnx lazily, so ytcms starts (and works as before)
even when the package or the models are not installed.
"""
from __future__ import annotations

import logging
import os
import threading
import wave
from typing import Callable, Dict, List, Optional, Tuple

from config import get_settings
from utils.diarize_ut import Turn

logger = logging.getLogger("diarization")


class DiarizationUnavailable(RuntimeError):
    """Diarization is switched off or not installed correctly."""


def read_wav_mono16k(path: str, max_sec: float = 0.0):
    """
    Read the 16 kHz / mono / 16-bit wav produced by the worker's ffmpeg step.
    Returns (float32 numpy array in [-1, 1], duration_sec).
    """
    import numpy as np

    with wave.open(path, "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        if sr != 16000 or ch != 1 or sw != 2:
            raise ValueError(f"unexpected wav format: {sr} Hz, {ch} ch, {sw * 8} bit (need 16000/1/16)")
        dur = n / float(sr)
        if max_sec and dur > max_sec:
            raise DiarizationUnavailable(f"audio is too long for diarization: {dur:.0f}s > {max_sec:.0f}s")
        raw = w.readframes(n)
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return samples, dur


class SherpaDiarizer:
    def __init__(self) -> None:
        self._s = get_settings()
        self._lock = threading.Lock()   # sherpa objects are not documented as thread-safe
        self._sd = None
        self._sherpa = None

    # -- setup ---------------------------------------------------------------
    def _config(self, threshold: float, num_clusters: int):
        s, sh = self._s, self._sherpa
        return sh.OfflineSpeakerDiarizationConfig(
            segmentation=sh.OfflineSpeakerSegmentationModelConfig(
                pyannote=sh.OfflineSpeakerSegmentationPyannoteModelConfig(model=s.diarize_seg_model),
                num_threads=s.diarize_num_threads,
            ),
            embedding=sh.SpeakerEmbeddingExtractorConfig(
                model=s.diarize_emb_model,
                num_threads=s.diarize_num_threads,
            ),
            clustering=sh.FastClusteringConfig(num_clusters=int(num_clusters), threshold=float(threshold)),
            min_duration_on=s.diarize_min_duration_on,
            min_duration_off=s.diarize_min_duration_off,
        )

    def _ensure_loaded(self, threshold: float, num_clusters: int):
        s = self._s
        if not s.diarize_enabled:
            raise DiarizationUnavailable("diarization is disabled (YTCMS_DIARIZE_ENABLED=false)")
        for label, path in (("segmentation", s.diarize_seg_model), ("embedding", s.diarize_emb_model)):
            if not path or not os.path.isfile(path):
                raise DiarizationUnavailable(
                    f"{label} model not found: {path!r} (run install/get_diarization_models.sh)")
        if self._sherpa is None:
            try:
                import sherpa_onnx  # type: ignore
            except Exception as e:  # ImportError and friends
                raise DiarizationUnavailable(f"sherpa-onnx is not installed: {e}")
            self._sherpa = sherpa_onnx

        cfg = self._config(threshold, num_clusters)
        if self._sd is None:
            if not cfg.validate():
                raise DiarizationUnavailable("sherpa-onnx rejected the diarization config (check model paths)")
            logger.info(f"Loading diarization models seg={s.diarize_seg_model} emb={s.diarize_emb_model}")
            self._sd = self._sherpa.OfflineSpeakerDiarization(cfg)
        else:
            self._sd.set_config(cfg)   # only clustering differs between calls; no model reload

    # -- API -----------------------------------------------------------------
    def diarize(
        self,
        wav_path: str,
        *,
        num_speakers: Optional[int] = None,
        threshold: Optional[float] = None,
        progress_cb: Optional[Callable[[float], None]] = None,
    ) -> List[Turn]:
        """
        Returns speaker turns [(start, end, speaker_id), ...] sorted by start.
        num_speakers: exact number if known (overrides the threshold).
        threshold: clustering threshold override.
        progress_cb: called with 0..1.
        """
        s = self._s
        thr = float(threshold) if threshold is not None else s.diarize_threshold
        ncl = int(num_speakers) if num_speakers and int(num_speakers) > 0 else -1

        samples, dur = read_wav_mono16k(wav_path, s.diarize_max_audio_sec)

        with self._lock:
            self._ensure_loaded(thr, ncl)
            if int(self._sd.sample_rate) != 16000:
                raise DiarizationUnavailable(f"unsupported model sample rate {self._sd.sample_rate}")

            def _cb(done: int, total: int) -> int:
                if progress_cb and total:
                    try:
                        progress_cb(min(1.0, float(done) / float(total)))
                    except Exception:
                        pass
                return 0   # 0 = continue

            logger.info(f"Diarizing {dur:.0f}s of audio (threshold={thr}, num_speakers={ncl})")
            res = self._sd.process(samples, callback=_cb).sort_by_start_time()
            turns: List[Turn] = [(float(r.start), float(r.end), int(r.speaker)) for r in res]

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
    """Cheap check (no model loading) used for Info labels and early rejects."""
    s = get_settings()
    if not s.diarize_enabled:
        return False, "disabled"
    try:
        import sherpa_onnx  # type: ignore  # noqa: F401
    except Exception as e:
        return False, f"sherpa-onnx missing: {e}"
    for p in (s.diarize_seg_model, s.diarize_emb_model):
        if not p or not os.path.isfile(p):
            return False, f"model missing: {p}"
    return True, "ok"
