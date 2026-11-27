"""
Test client for ytcms (ytcms.v1 protocol: the service reads the video from ytstorage itself).

Run from the service directory with the venv active, e.g.:

  # plain transcription of an already uploaded video
  python install/sample_client.py --token CHANGE_ME --storage 127.0.0.1:9092 \
      --src RV/xxxx/original.webm --out RV/xxxx/captions --video-id testvid1

  # + colour captions by speaker
  python install/sample_client.py ... --diarize

  # only add speaker tags to existing captions (no speech recognition;
  # the existing text is kept as is, the result goes to a NEW file)
  python install/sample_client.py ... --label-vtt RV/xxxx/captions/ru.vtt
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import grpc  # noqa: E402
from proto import ytcms_pb2, ytcms_pb2_grpc  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9099)
    ap.add_argument("--tls", action="store_true", help="TLS to the ytcms server (e.g. behind the nginx grpc proxy: --host veda.wiki --port 8443 --tls)")
    ap.add_argument("--token", required=True, help="ytcms token")
    ap.add_argument("--storage", required=True, help="ytstorage address host:port")
    ap.add_argument("--storage-token", default="")
    ap.add_argument("--storage-tls", action="store_true")
    ap.add_argument("--src", required=True, help="rel path of the video in the storage, e.g. RV/xxxx/original.webm")
    ap.add_argument("--out", required=True, help="rel dir for captions, e.g. RV/xxxx/captions")
    ap.add_argument("--video-id", default="vid1")
    ap.add_argument("--lang", default="auto")
    ap.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
    ap.add_argument("--diarize", action="store_true", help="label speakers in the captions")
    ap.add_argument("--label-vtt", help="rel path of an existing VTT: only label speakers in it (no Whisper)")
    ap.add_argument("--label-out", help="where to write the labelled VTT (default <label-vtt>.diarized.vtt)")
    ap.add_argument("--allow-overwrite", action="store_true")
    ap.add_argument("--backup", help="rel path for a one-time backup of the VTT before in-place labelling")
    ap.add_argument("--num-speakers", type=int)
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--wait", type=float, default=2.0)
    args = ap.parse_args()

    ref = ytcms_pb2.StorageRef(address=args.storage, tls=args.storage_tls, token=args.storage_token)
    req = ytcms_pb2.SubmitJobRequest(
        video_id=args.video_id,
        lang=args.lang,
        task=args.task,
        source=ytcms_pb2.SourceRef(storage=ref, rel_path=args.src, filename=os.path.basename(args.src)),
        output=ytcms_pb2.OutputRef(storage=ref, base_rel_dir=args.out),
    )
    opts = {}
    if args.diarize:
        opts["diarize"] = True
    if args.label_vtt:
        opts["diarize_mode"] = "label"
        opts["label_vtt_rel_path"] = args.label_vtt
        if args.label_out:
            opts["label_out_rel_path"] = args.label_out
        if args.allow_overwrite:
            opts["allow_overwrite"] = True
        if args.backup:
            opts["backup_rel_path"] = args.backup
    if args.num_speakers:
        opts["num_speakers"] = args.num_speakers
    if args.threshold:
        opts["threshold"] = args.threshold
    if opts:
        req.options.update(opts)

    md = [("authorization", f"Bearer {args.token}")]
    target = f"{args.host}:{args.port}"
    channel = grpc.secure_channel(target, grpc.ssl_channel_credentials()) if args.tls else grpc.insecure_channel(target)
    stub = ytcms_pb2_grpc.CaptionsServiceStub(channel)

    ack = stub.SubmitJob(req, metadata=md, timeout=60)
    if not ack.accepted:
        raise SystemExit(f"Rejected: {ack.message}")
    print("Job accepted:", ack.job_id, "options:", opts or "-")

    last = None
    errors = 0
    while True:
        try:
            st = stub.GetStatus(ytcms_pb2.GetStatusRequest(job_id=ack.job_id), metadata=md, timeout=30).status
            errors = 0
        except grpc.RpcError as e:  # a status poll may fail now and then; the job itself keeps running
            errors += 1
            print(f"status poll failed ({e.code().name}), retry {errors}/5")
            if errors >= 5:
                raise
            time.sleep(args.wait)
            continue
        if st.percent != last:
            print(f"state={ytcms_pb2.JobStatus.State.Name(st.state)} percent={st.percent}")
            last = st.percent
        if st.state in (ytcms_pb2.JobStatus.DONE, ytcms_pb2.JobStatus.FAILED, ytcms_pb2.JobStatus.CANCELED):
            break
        time.sleep(args.wait)

    res = stub.GetResult(ytcms_pb2.GetResultRequest(job_id=ack.job_id), metadata=md, timeout=30)
    print("state:", ytcms_pb2.JobStatus.State.Name(res.state), "| message:", res.message or "-")
    print("vtt:", res.vtt_rel_path, "| meta:", res.meta_rel_path)
    print("lang:", res.detected_lang, "| model:", res.model, "| duration:", res.duration_sec)
    print("diarization:", dict(res.meta.items()) if res.HasField("meta") else "-")


if __name__ == "__main__":
    main()
