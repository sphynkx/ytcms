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
# CPU performance (see "Performance on CPU" below): CPU_THREADS * WORKER_CONCURRENCY ~ number of cores
YTCMS_CPU_THREADS=8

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

# Long media (2+ hours) on a small machine: transcribe in pieces of N minutes so the whole audio is not held in memory (0 = off)
#YTCMS_LONG_CHUNK_MIN=20
#YTCMS_LONG_OVERLAP_SEC=4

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

All settings are described in `config/config.py` (a commented example is in `install/.env.example`).
The service reads `.env` from its own directory (another file: `YTCMS_DOTENV_PATH`).
If `--host/--port` are not given on the command line, `YTCMS_HOST`/`YTCMS_PORT` from `.env` are used.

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
The unit starts `/opt/ytcms/.venv/bin/python /opt/ytcms/run.py` directly (without `run.sh`; host and port come from `.env`)
and starts after Redis (`After=`/`Wants=redis.service`): without Redis the service cannot accept jobs
(the application shows "Captions: error"). Make sure Redis starts at boot (`systemctl enable redis`);
if its unit has another name on your host, fix it in the unit file.

## Performance on CPU
By default CTranslate2 uses only **4 threads** for a transcription, so on a many-core host the load stays low
and the work runs on a few cores. Tune:

| setting | meaning |
|---|---|
| `YTCMS_CPU_THREADS` | threads used by one transcription (`WhisperModel(cpu_threads=...)`). `0` = library default (4) |
| `YTCMS_WORKER_CONCURRENCY` | how many jobs are processed at the same time (worker threads) |
| `YTCMS_NUM_WORKERS` | how many transcriptions the shared model really runs in parallel (`WhisperModel(num_workers=...)`); `0` = same as `YTCMS_WORKER_CONCURRENCY` |

Rule of thumb: `CPU_THREADS * WORKER_CONCURRENCY` about the number of physical cores (`nproc`). A single job gets faster with
more `CPU_THREADS` (the gain flattens out above 8-16 threads); several parallel jobs raise throughput, but each of them is
slower and needs its own working memory. Raising `YTCMS_WORKER_CONCURRENCY` alone does nothing useful: with the default
`num_workers=1` the model still runs one transcription at a time (`YTCMS_NUM_WORKERS` follows it automatically).
Diarization runs in a separate process and has its own `YTCMS_DIARIZE_NUM_THREADS`.
`YTCMS_COMPUTE_TYPE=int8` is about 1.5-2 times faster than `float32` with a small loss of quality.

## Whisper hallucinations
Whisper was trained on video subtitles and over silence, music or noise it likes to "recognize" credits and sign-offs
that nobody said: `Субтитры сделал DimaTorzok`, `Subtitles by the Amara.org community`, `Titulky vytvořil JohnyX`,
`Altyazı M.K.`, `ترجمة نانسي قنقر`, `Thanks for watching`... ytcms removes them from the captions (on by default,
`YTCMS_HALLUCINATION_FILTER=false` switches it off):

* **credits** - distinctive credit phrases are removed everywhere (the whole sentence that contains them; a segment with
  nothing else is dropped, in a longer segment only the credit sentence is cut out);
* **weak phrases** - `thank you`, `спасибо за просмотр`, `продолжение следует`... are removed only if Whisper itself marks the
  segment as not speech (`no_speech_prob >= YTCMS_HALLUCINATION_WEAK_NSP`, default 0.35), so a person who really says
  "thank you" is safe;
* **loops** - more than `YTCMS_HALLUCINATION_MAX_REPEAT` (6) identical segments in a row are collapsed to two;
* optionally `YTCMS_HALLUCINATION_SILENCE_THRESHOLD` (seconds) turns on the faster-whisper option of the same name.

The phrases are regular expressions in `config/hallucinations.txt` (sections `[credits]` and `[weak]`): when you meet a new
phantom line, add it there and restart the service. The number of removed items is written to the captions meta file as `hallucinations_removed`, details go to the log.
The filter works at generation time; captions that already exist (and the label mode) are never modified.

## Poor audio: recognition profile, gap pass, normalization of hand-edited captions

**Profile "hard"** (job option `asr_profile=hard`; YurTube: *Recognition: Poor audio* in the generation form).
Whisper on a distant microphone loses speech, and after one weak window it often drifts into lower case without
punctuation and skips minutes. The profile switches on:

- no text carry-over between windows (`condition_on_previous_text=false`; `YTCMS_HARD_CONDITION_ON_PREVIOUS_TEXT`);
- temperature retries `0,0.2,...,1.0` (`YTCMS_HARD_TEMPERATURE`): a window that fails the compression-ratio /
  log-prob checks is decoded again, instead of being kept as it is;
- clean-up of the recognition copy of the audio (`YTCMS_ENHANCE_FILTER`, an ffmpeg `-af` chain: high-pass, noise
  reduction, level normalization). Diarization keeps using the original audio;
- a second pass over the gaps: a pause between two captions longer than `YTCMS_GAP_MIN_SEC` (4 s) that still has
  speech-like sound is decoded again with permissive settings. What comes back must pass strict checks
  (`YTCMS_GAP_MAX_NSP`, `YTCMS_GAP_MIN_LOGPROB`, no repeat of the neighbouring captions, no impossible speech rate,
  hallucination filter) - a gap is better than a phantom line.

Single settings can also be given per job: `cond_prev`, `vad`, `temperature` (number or list), `denoise`,
`fill_gaps`. `YTCMS_TEMPERATURE` accepts a comma separated list for all jobs (default `0.0` = no retries, as before).

**Hallucination filter.** `utils/hallucination_ut.py` has a built-in list that is always added to
`config/hallucinations.txt` (variants like "Дима Торжок", other verbs and word orders, credit lines with a name
only, "Продолжение следует" style phrases for segments Whisper marks as non-speech).

**Normalization** (`diarize_mode=normalize`; YurTube: *Normalize* in the WebVTT editor). Works on existing captions,
no Whisper. A marker goes at the end of the timing line (where WebVTT cue settings go, players ignore an unknown
setting, so a forgotten marker breaks nothing) or at the very start of the text:

    00:00:10.000 --> 00:00:12.000 +     new text, its times are ignored (only the order in the file counts)
    00:00:10.000 --> 00:00:12.000 -     the text is the correct one, the old times are only a hint
    ... +2   ... -2                     the same with speaker 2; otherwise the speaker of the neighbouring cue
    ++ text   -- text   ++[2] text      the same markers at the start of the text

A single "-" or "+" at the start of a text is a dialogue dash, not a marker. Cue ids and cue settings of the
captions are not kept by the normalization.

A run of such cues is placed between the previous and the next normal cue: pauses are found in the audio (energy
detector, no models) and the text is spread over the speech time, the breaks snapped to pauses. A normal cue whose
text cannot be said in its range (> 28 chars/s) is treated as "-". Long cues are split into pieces of at most
`YTCMS_NORM_MAX_CHARS` (84) characters, on sentence ends, then commas, avoiding a cue that ends with a preposition;
inline tags (`<b>`, `<font ...>`, ...) are closed and reopened at the break, `<c.spkN>` wrappers are kept.
Overlaps are removed, tiny fragments merged. The version before the run is saved as `<name>.prenorm.vtt`; the report
(counts, places to check) is in `<name>.normalize.json`.

Anchoring by recognition (`YTCMS_NORM_ANCHOR`, default true; per job `norm_anchor`): spreading by length cannot know
where the words really are when part of the speech is not typed yet. So for every run of new text Whisper (permissive
settings, word timestamps) is run over the window between the neighbouring normal cues; the words found both in the
recognition and in the typed text (compared by the first letters, in order) become anchors with known times, and the
text between them is spread as before. Text after the last anchor goes at the speaking rate measured between the
anchors instead of being stretched to the next cue. Limits: a window up to 240 s, total `YTCMS_NORM_ANCHOR_MAX_SEC`
(1800) seconds of audio per job; where nothing is recognized or the recognition fails, the plain placement is used
and a warning is added to the report.

## Cancel and protection from stale jobs

`CancelJob(job_id)` (gRPC, `CaptionsService`): a queued job is taken out of the queue and gets the state `CANCELED`; a
running job gets a flag and stops at the next check (between the recognition chunks, diarization steps, before every
write) with the state `CANCELED`; it writes nothing. Finished jobs are not touched. A job that is already `CANCELED` is
skipped when it is popped from the queue.

Several ytcms servers can serve one site (a spare one while the main one is down). Then the main server comes back with
its OLD queue and could overwrite the results made meanwhile. So `SubmitJob` writes a small claim
`<captions dir>/.ytcms-claim.json` (`node`, `job_id`, `ts`) into the shared storage. Before it starts and again before
it writes anything, a job reads the claim: if it was written by ANOTHER node later than this job was submitted, the job
is superseded: it ends as `CANCELED` ("superseded: ...") and writes nothing. Jobs of one node never supersede each
other. If the claim cannot be read or written (every call has a time limit), the job goes on as before.

* `YTCMS_CLAIM_GUARD` - `true` (default) / `false`: switch the claim off.
* `YTCMS_NODE_ID` - name of this server in the claim (default: the host name). Must differ between the servers.

After updating, `proto/` stubs are already regenerated (`proto/gen_proto.sh`); restart the service. The same
`ytcms.proto` must be on the site side (yurtube).

## Glossary of terms

A text-only post-correction of captions by a glossary of terms (`ytglossary/<topic>.txt`, a separate git repository
cloned into the service directory): similar-sounding common words are replaced by the right terms (names, ancient
devices, archaeological terms ...) in any case/gender, the topic is found from the text and the video title; an
optional check of doubtful cases by a local llama.cpp model. Job mode `diarize_mode=glossary` and the option
`glossary=true` of a generation. Full description, file format, install and llama-server: `install/GLOSSARY.md`.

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
It runs on CPU (sherpa-onnx + onnxruntime, no torch, no Hugging Face token) and is **on by default** (`YTCMS_DIARIZE_ENABLED=true`). If the models are not installed (see below) the service reports diarization as unavailable and produces plain captions as before; with `YTCMS_DIARIZE_ENABLED=false` it is switched off completely.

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

Clean-up of "extra" speakers: a speaker is dropped if he talks less than `YTCMS_DIARIZE_MIN_SPEAKER_SEC` (but not more than
15% of all speech, so that a short clip with a short reply of a real second speaker keeps both) or less than
`YTCMS_DIARIZE_MIN_SPEAKER_RATIO` of all speech. When `num_speakers` is given nobody is dropped. The speaking time of every raw
cluster (before the clean-up) is stored in the diarization meta as `raw_speaker_sec` - use it to see why speakers disappeared.

### Diarization models

Several speaker-embedding models can be installed side by side; the application gets the list from the service
(Info label `diarization_models`, a JSON list; `diarization_default_model` is the default one) and can send the
chosen id in the job option `diarize_model`. The clustering threshold depends on the model, so every model has its own
parameters in **`config/diarization.json`**:

```json
{
  "default": "nemo_en_titanet_small",
  "models": {
    "nemo_en_titanet_small": {"title": "TitaNet small (EN, fast)", "file": "nemo_en_titanet_small.onnx", "threshold": 0.7},
    "campplus_zh_en": {"title": "CAM++ 3D-Speaker (ZH+EN)", "file": "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
                       "threshold": 0.5, "min_speaker_ratio": 0.05}
  }
}
```

| field | meaning |
|---|---|
| key (`id`) | name used by the application; letters, digits, `_ . + -` |
| `title` | text for the drop-down list (default: the id) |
| `file` | plain file name inside `models/diarization/` (`YTCMS_DIARIZE_MODELS_DIR`), default `<id>.onnx` |
| `threshold` | clustering threshold of this model (larger = fewer speakers) |
| `min_speaker_ratio` | optional, replaces `YTCMS_DIARIZE_MIN_SPEAKER_RATIO` for this model |
| `note` | free text for yourself |

`install/get_diarization_models.sh` downloads the segmentation model and the standard set described in that file
(`--list` shows it, or pass file names to download others). Only models whose file exists are offered.
`.env` settings: `YTCMS_DIARIZE_EMB_MODEL` - the default model (an id; a path to a `.onnx` file still works),
`YTCMS_DIARIZE_MODELS` - optional comma separated list of ids to offer (a subset and their order; default: all described),
`YTCMS_DIARIZE_MODELS_FILE` - another JSON file. `YTCMS_DIARIZE_THRESHOLD` is only used for models that have no own `threshold`.

**What happens when something does not match** - the service never fails because of this, it logs a warning (`journalctl -u ytcms | grep "diarization models"`) and falls back:

| problem | result |
|---|---|
| JSON missing, broken or of a wrong structure | built-in list with the one default model |
| a field of an entry is invalid (e.g. threshold is not a number) | the global value is used, the entry stays |
| invalid id, or `file` with a path in it | that entry is skipped |
| an id in `YTCMS_DIARIZE_MODELS` without an entry in the JSON | file `<id>.onnx` and the global threshold are used |
| the model file is not on disk | the model is not offered |
| the default model is unknown or not available | the first available model |
| no model is available | diarization is reported as unavailable, captions are produced without speakers |
| the application asks for an unknown model | the job is rejected with a message that lists the available ids |

**Adding a model**
1. Put a sherpa-onnx compatible speaker-embedding `.onnx` file into `models/diarization/`
   (`install/get_diarization_models.sh FILE.onnx`, or copy it).
2. Find its threshold on a recording with a known number of speakers:
   `python install/diarize_probe.py video.webm --emb-model models/diarization/FILE.onnx --num-speakers 3`
   (without `--num-speakers` it prints the number of speakers found for a range of thresholds; take the middle of the range that gives
   the right number). `--all-models` runs every model of the catalog, `--model ID` one of them.
3. Add an entry with `file` and `threshold` to `config/diarization.json`.
4. Restart ytcms (the JSON is re-read when it changes, but a restart is the simplest check); look at the Info label with
   `grpcurl -d '{}' host:9099 grpc.health.v1.Info/All`.

The thresholds shipped in `config/diarization.json` are starting values: for every model the middle of the range that gave the right
number of speakers on one 4-speaker test clip (Chinese speech). Check them on your own recordings (Russian) with the probe.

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

## Memory

Whisper large-v3 (int8) holds about 3 GB, a piece of a long recording (`YTCMS_LONG_CHUNK_MIN`) up to 2 GB more; the log shows
`rss=... machine: available=...` at the start and after every piece. When the host runs out of memory the kernel kills the biggest
process, which is usually ytcms (`journalctl -k | grep -A45 "Out of memory"` tells who held the memory). What helps: other
services of the host that are not used now stopped or put to sleep (`llama-server --sleep-idle-seconds`), a smaller piece
(`YTCMS_LONG_CHUNK_MIN=10`), `MALLOC_ARENA_MAX=2` and `MemoryMax` in `install/ytcms.service`, zram / swap.
