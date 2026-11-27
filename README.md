This is supplemental service for [YurTube app](https://github.com/sphynkx/yurtube) for WebVTT-captions generation. Based on faster-whisper, gRPC+protobuf, Redis.

## Install and config
If ffmpeg andd its devel-packages not installed:
```bash
sudo dnf install --nogpgcheck   https://download1.rpmfusion.org/free/fedora/rpmfusion-free-release-$(rpm -E %fedora).noarch.rpm
sudo dnf install -y ffmpeg ffmpeg-devel pkgconf-pkg-config redis python3 python3-devel gcc gcc-c++ grpcurl
```

Next:
```bash
cd /opt
git clone https://github.com/sphynkx/ytcms
cd ytcms
mkdir models
wget https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin -O models/lid.176.bin
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r install/requirements.txt
```

Optionaly - edit `proto/captions.proto` and generate stubs:
```bash
python -m grpc_tools.protoc  -I proto --python_out=. --grpc_python_out=. proto/captions.proto
```

Make sure that `captions_pb2.py` and `captions_pb2_grpc.py` have been created in the root service dir.

Default config is 127.0.0.1:9099 but you may reconfigure it to multiserver configuration and redefine other params via `.env`:
```conf
YTCMS_WORKER_CONCURRENCY=2
YTCMS_MODEL=large-v3
YTCMS_COMPUTE_TYPE=float32

# Transcription parameters
YTCMS_BEAM_SIZE=8
YTCMS_VAD_FILTER=true
YTCMS_TEMPERATURE=0.2
YTCMS_COMPRESSION_RATIO_THRESHOLD=2.2
YTCMS_LOG_PROB_THRESHOLD=-1.0
YTCMS_NO_SPEECH_THRESHOLD=0.6
YTCMS_PATIENCE=1
YTCMS_PROGRESS_ASSUMED_MAX_SEGS=20
YTCMS_CONDITION_ON_PREVIOUS_TEXT=false
YTCMS_SUPPRESS_BLANK=true

# Mixed-language mode
##YTCMS_INITIAL_PROMPT="Transcribe the following audio in its spoken language. Do not translate."
YTCMS_MIXED_CHUNK_SEC=30
YTCMS_MIXED_OVERLAP_SEC=2
YTCMS_MIXED_RETRY_ISOLATED_LANG=true
YTCMS_MIXED_LOOKBEHIND_SEC=1.0
YTCMS_MAX_SEGMENT_SEC=10
YTCMS_MAX_SEGMENT_CHARS=50
YTCMS_SUBSEG_MAX_CHARS=50
YTCMS_SUBSEG_MAX_SEC=6
YTCMS_DISCLAIMER_MAX_SEC=4
YTCMS_FILTER_NOISE_SEGMENTS=true
# FastText
YTCMS_LID_ENABLED=true
YTCMS_LID_MODEL_PATH=/opt/ytcms/models/lid.176.bin
YTCMS_LID_CONFIDENCE=0.85
YTCMS_LID_FAVOR_NEIGHBORS=true
```

Make first run manually to initially download big model files:
```bash
export YTCMS_TOKEN="MY_SECRET_TOKEN"
python -m ytcms.server.run_server --host 0.0.0.0 --port 9099
```
or via `./run.sh`

__Note:__ At first run service downloads model and put it to
 `~/.cache/huggingface`. If you modify config and set another model - may be need to delete this cache before service rerun.
 

## Run via systemd
```bash
cp install/ytcms.service /etc/systemd/system/ytcms.service
sudo systemctl daemon-reload
sudo systemctl enable --now ytcms.service
sudo systemctl status ytcms.service
journalctl -u ytcms.service -f
```

## Run via docker
As above:
```bash
git clone https://github.com/sphynkx/ytcms
cd ytcms
mkdir models
curl -L -o models/lid.176.bin https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin
```
And:
```bash
cd install/docker
docker-compose up -d --build
docker-compose logs -f
```

## Speaker diarization (optional)
The service can mark who speaks in the captions, so that the player may colour the lines of different speakers differently.
It runs on CPU (sherpa-onnx + onnxruntime, no torch, no Hugging Face token) and is **off by default**: with `YTCMS_DIARIZE_ENABLED=false` the service works exactly as before.

Enable:
```bash
source .venv/bin/activate
pip install sherpa-onnx                      # or: pip install -r install/requirements.txt
install/get_diarization_models.sh            # downloads models into models/diarization/
```
and in `.env`:
```conf
YTCMS_DIARIZE_ENABLED=true
YTCMS_DIARIZE_THRESHOLD=0.7
```
Restart the service. `grpcurl -plaintext 127.0.0.1:9099 grpc.health.v1.Info/All` should show label `diarization: 1`.

__Calibration.__ The clustering threshold depends on the speaker-embedding model and on the language. Take a video where you know the number of speakers and run:
```bash
python install/diarize_probe.py /path/to/video.webm --thresholds 0.5,0.6,0.7,0.8,0.9
```
Pick the threshold that gives the right number of speakers and put it into `YTCMS_DIARIZE_THRESHOLD`. A bit too low is safer than too high (the latter merges different people).
Speed is roughly 0.1x of the real time on 2 CPU cores. Diarization runs in a separate process (`provider/diarize_worker.py`), so it does not block the gRPC server and a crash of the native code cannot take the service down.

__Output format.__ Each cue is wrapped into a WebVTT class span, speakers are numbered by the first appearance:
```
00:00:01.000 --> 00:00:03.500
<c.spk1>Hello there.</c>

00:00:03.600 --> 00:00:05.000
<c.spk2>Hi!</c>
```
Captions with a single speaker are left without tags. The class prefix is `YTCMS_DIARIZE_CLASS_PREFIX` (default `spk`).

__Job options__ (`SubmitJobRequest.options`, all optional, unknown keys are ignored):

| key | type | meaning |
|---|---|---|
| `diarize` | bool | transcribe as usual, then label speakers. If diarization fails, plain captions are still saved and the reason is returned in `GetResult().meta.diarize_error` |
| `diarize_mode` | string | `transcribe` (default) or `label` |
| `label_vtt_rel_path` | string | mode `label`: existing VTT in the output storage. Whisper is **not** run, the text of the cues is never changed - only wrapped into tags. Safe for hand-edited captions |
| `label_out_rel_path` | string | mode `label`: where to write the result (default `<label_vtt_rel_path without .vtt>.diarized.vtt`; the metadata goes to `<same>.meta.json`) |
| `allow_overwrite` | bool | mode `label`: allow `label_out_rel_path` == `label_vtt_rel_path` |
| `backup_rel_path` | string | mode `label`, in-place only: the first version of the VTT is saved here once (an existing backup is never overwritten); the meta is then written to `<name>.diarization.json` so that the Whisper meta stays intact |
| `num_speakers` | int | exact number of speakers, if known |
| `threshold` | float | clustering threshold for this job |

`GetResult().meta` contains `diarized` (bool), `speakers` (int) and `diarize_error` (string). In mode `label` `vtt_rel_path` of the result points to the output file.
Mode `label` is rejected at submit time when diarization is not available. Labelling is idempotent: already tagged captions are re-labelled, not double-wrapped.

Test client: `python install/sample_client.py --help`.

## Test
Health check/show methods via reflections:
```bash
dnf -y install grpcurl
grpcurl -plaintext 127.0.0.1:9099 list
grpcurl -plaintext 127.0.0.1:9099 list ytcms.CaptionsService
```

Put in the root service dir some short video file and run test:
```bash
source .venv/bin/activate
python -m client.sample_client --host 127.0.0.1 --port 9099 --token CHANGE_ME --video ./test.webm --video-id testvid1 --lang auto --task transcribe
```
You may see transcribe progress and finally output WebVTT content.

### Tuning for a language / recording type

If one person is split into several "speakers" (intonation changes) raise `YTCMS_DIARIZE_THRESHOLD` (larger = fewer speakers),
raise `YTCMS_DIARIZE_MIN_SPEAKER_RATIO` (speakers who talk less than this share of all speech are merged into the neighbouring
speaker) or pass the exact number of speakers in the job (`num_speakers`) - the most reliable way when it is known.
Use `install/diarize_probe.py` to compare thresholds and embedding models on a real recording.

## Running on a remote host (behind nginx)

ytcms can run outside the local network of the application. The application talks to it through an nginx
TLS gRPC proxy; ytcms itself stays on `127.0.0.1` and is not visible from the internet.

1. `.env` on the ytcms host: `YTCMS_HOST=127.0.0.1`, a real `YTCMS_TOKEN`.
2. nginx on that host: `install/nginx/ytcms_grpc.conf` (own port, own `server` block, source IP allow list,
   `client_max_body_size 0`).
3. In the application: `YTCMS_SERVERS=grpcs://host.example.org:8443`, the same `YTCMS_TOKEN`
   (see the application's README for `YTSTORAGE_PUBLIC_GRPC_*`).

ytcms downloads the video from the application's ytstorage and uploads the captions back by the storage address
that comes with every job, so that storage must be reachable from the ytcms host (TLS + token + IP allow list).
