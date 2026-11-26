#!/usr/bin/env python3
"""
Diarization subprocess (started by provider/diarization_prv.py).

Why a separate process: sherpa-onnx runs long native calls that keep the Python GIL,
so inside the service process the gRPC server stops answering (GetStatus timeouts,
health checks) for many seconds. In its own process this cannot happen, and a crash
of the native code cannot take the service down either.

Everything comes from the command line (no config/.env here). Protocol on stdout,
one message per line; all other lines are ignored:
    P <0..1>        progress
    R <json>        result: [[start, end, speaker], ...]
    E <text>        error
Exit codes: 0 ok, 2 failed, 3 diarization unavailable (missing package / model).
"""
import argparse
import json
import sys
import wave


def say(tag: str, payload: str) -> None:
    sys.stdout.write(f"{tag} {payload}\n")
    sys.stdout.flush()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--seg-model", required=True)
    ap.add_argument("--emb-model", required=True)
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--num-speakers", type=int, default=-1)
    ap.add_argument("--num-threads", type=int, default=2)
    ap.add_argument("--min-on", type=float, default=0.3)
    ap.add_argument("--min-off", type=float, default=0.5)
    a = ap.parse_args()

    try:
        import numpy as np
        import sherpa_onnx
    except Exception as e:
        say("E", f"sherpa-onnx is not installed: {e}")
        return 3

    try:
        with wave.open(a.wav, "rb") as w:
            sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
            if sr != 16000 or ch != 1 or sw != 2:
                say("E", f"unexpected wav format: {sr} Hz, {ch} ch, {sw * 8} bit (need 16000/1/16)")
                return 2
            raw = w.readframes(n)
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        del raw

        cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=a.seg_model),
                num_threads=a.num_threads,
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=a.emb_model, num_threads=a.num_threads),
            clustering=sherpa_onnx.FastClusteringConfig(num_clusters=a.num_speakers, threshold=a.threshold),
            min_duration_on=a.min_on,
            min_duration_off=a.min_off,
        )
        if not cfg.validate():
            say("E", "sherpa-onnx rejected the diarization config (check model paths)")
            return 3

        sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
        if int(sd.sample_rate) != 16000:
            say("E", f"unsupported model sample rate {sd.sample_rate}")
            return 3

        def cb(done: int, total: int) -> int:
            if total:
                say("P", f"{min(1.0, done / total):.4f}")
            return 0  # 0 = continue

        res = sd.process(samples, callback=cb).sort_by_start_time()
        turns = [[float(r.start), float(r.end), int(r.speaker)] for r in res]
        say("R", json.dumps(turns))
        return 0
    except Exception as e:  # noqa: BLE001
        say("E", f"{type(e).__name__}: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
