#!/usr/bin/env python3
"""
Calibration tool for speaker diarization.

Runs the diarizer over a media file with several clustering thresholds and prints,
for each of them, how many speakers were found and how long each of them talks.
Pick the threshold that gives the right number of speakers on a video where you
know it, and put it into YTCMS_DIARIZE_THRESHOLD.

Usage (from the service directory, venv active):
    python install/diarize_probe.py /path/to/video.webm
    python install/diarize_probe.py video.webm --thresholds 0.4,0.5,0.6,0.7,0.8,0.9
    python install/diarize_probe.py video.webm --emb-model models/diarization/other.onnx
    python install/diarize_probe.py video.webm --threshold 0.7 --timeline   # print who speaks when
Tip: for a quick test cut a few minutes:  ffmpeg -i in.webm -t 300 -vn probe.wav
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import get_settings  # noqa: E402
from provider.diarization_prv import get_diarizer, DiarizationUnavailable  # noqa: E402


def to_wav(src: str, dst: str) -> None:
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", dst]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise SystemExit("ffmpeg failed: " + p.stderr.decode("utf-8", "ignore")[:500])


def fmt(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("media")
    ap.add_argument("--thresholds", default="0.4,0.5,0.6,0.7,0.8,0.9")
    ap.add_argument("--threshold", type=float, help="single threshold (use with --timeline)")
    ap.add_argument("--num-speakers", type=int, help="exact number of speakers, if known")
    ap.add_argument("--emb-model")
    ap.add_argument("--seg-model")
    ap.add_argument("--timeline", action="store_true", help="print the turns")
    args = ap.parse_args()

    s = get_settings()
    s.diarize_enabled = True  # the tool works regardless of the service switch
    if args.emb_model:
        s.diarize_emb_model = os.path.abspath(args.emb_model)
    if args.seg_model:
        s.diarize_seg_model = os.path.abspath(args.seg_model)

    thresholds = [args.threshold] if args.threshold is not None else [float(x) for x in args.thresholds.split(",") if x.strip()]

    with tempfile.TemporaryDirectory(prefix="ytcms_probe_") as tmp:
        wav = os.path.join(tmp, "a.wav")
        to_wav(args.media, wav)
        print(f"embedding model: {s.diarize_emb_model}")
        d = get_diarizer()
        for thr in thresholds:
            t0 = time.time()
            try:
                turns = d.diarize(wav, num_speakers=args.num_speakers, threshold=thr)
            except DiarizationUnavailable as e:
                raise SystemExit(f"Cannot run: {e}")
            tot = defaultdict(float)
            for a, b, spk in turns:
                tot[spk] += b - a
            print(f"\nthreshold={thr}: {len(tot)} speakers, {len(turns)} turns, {time.time() - t0:.1f}s")
            for spk, sec in sorted(tot.items(), key=lambda kv: -kv[1]):
                print(f"    speaker {spk}: {sec:7.1f}s")
            if args.timeline:
                for a, b, spk in turns:
                    print(f"    {fmt(a)} - {fmt(b)}  speaker {spk}")
    print("\nSpeakers with very little talk time are removed by YTCMS_DIARIZE_MIN_SPEAKER_SEC afterwards,")
    print("so a slightly too low threshold is safer than a too high one (which merges different people).")


if __name__ == "__main__":
    main()
