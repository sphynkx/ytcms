import os
import socket
from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv


# This file lives in <service dir>/config/, so the service directory is one level up.
_SERVICE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    env_path = os.getenv("YTCMS_DOTENV_PATH", str(_SERVICE_DIR / ".env"))
    load_dotenv(env_path, override=False)

_load_dotenv()


def _resolve_path(p: str) -> str:
    """Relative paths are relative to the service directory (not to the CWD)."""
    p = (p or "").strip()
    if not p or os.path.isabs(p):
        return p
    return str(_SERVICE_DIR / p)


def _parse_temperature(val: str, default):
    try:
        vals = [float(x) for x in str(val).replace(";", ",").split(",") if x.strip() != ""]
    except ValueError:
        return default
    if not vals:
        return default
    return vals[0] if len(vals) == 1 else tuple(vals)


def _parse_bool(val: str, default: bool) -> bool:
    if val is None:
        return default
    v = val.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    return default


class Settings:
    def __init__(self) -> None:
        # Base model/device
        self.model = os.getenv("YTCMS_MODEL", "tiny").strip()
        self.device = os.getenv("YTCMS_DEVICE", "cpu").strip()
        self.compute_type = os.getenv("YTCMS_COMPUTE_TYPE", "int8").strip()

        # auth
        self.token = os.getenv("YTCMS_TOKEN", "CHANGE_ME").strip()

        # Redis
        self.redis_url = os.getenv("YTCMS_REDIS_URL", "redis://localhost:6379/0").strip()

        # limits/workers/statuses
        self.max_in_memory_video_bytes = int(os.getenv("YTCMS_MAX_VIDEO_BYTES", "524288000"))  # 500MB
        # Number of jobs processed at the same time (worker threads). All of them share ONE model.
        self.worker_concurrency = max(1, int(os.getenv("YTCMS_WORKER_CONCURRENCY", "1")))
        # CTranslate2 threads used by ONE transcription on CPU (WhisperModel cpu_threads).
        # 0 = library default, which is only 4 threads even on a 16-core machine.
        self.cpu_threads = max(0, int(os.getenv("YTCMS_CPU_THREADS", "0")))
        # How many transcriptions the model can really run in parallel (WhisperModel num_workers).
        # 0 = same as YTCMS_WORKER_CONCURRENCY. Rule of thumb: CPU_THREADS * NUM_WORKERS ~ number of cores.
        self.num_workers = max(0, int(os.getenv("YTCMS_NUM_WORKERS", "0"))) or self.worker_concurrency
        self.status_push_interval = float(os.getenv("YTCMS_STATUS_PUSH_INTERVAL", "1.0"))

        # temp directory
        self.temp_dir = os.getenv("YTCMS_TEMP_DIR", "/tmp/ytcms")

        # logging
        self.log_level = os.getenv("YTCMS_LOG_LEVEL", "INFO").upper()

        # gRPC host/port (for run.sh)
        self.host = os.getenv("YTCMS_HOST", "0.0.0.0")
        self.port = int(os.getenv("YTCMS_PORT", "9099"))

        # Transcribe params
        self.beam_size = int(os.getenv("YTCMS_BEAM_SIZE", "5"))
        self.vad_filter = _parse_bool(os.getenv("YTCMS_VAD_FILTER", "false"), False)
        # One number (0.0 = no retries, the old behaviour) or a comma separated list "0,0.2,0.4,0.6,0.8,1.0":
        # a segment that fails the compression-ratio / log-prob checks is decoded again at the next temperature.
        self.temperature = _parse_temperature(os.getenv("YTCMS_TEMPERATURE", "0.0"), 0.0)
        self.compression_ratio_threshold = float(os.getenv("YTCMS_COMPRESSION_RATIO_THRESHOLD", "2.4"))
        self.log_prob_threshold = float(os.getenv("YTCMS_LOG_PROB_THRESHOLD", "-1.0"))
        self.no_speech_threshold = float(os.getenv("YTCMS_NO_SPEECH_THRESHOLD", "0.6"))
        self.patience = int(os.getenv("YTCMS_PATIENCE", "1"))

        # --- "hard audio" profile (job option asr_profile="hard", see jobs/queue_job.py) ---
        # Poor recordings (distant microphone, room noise): Whisper loses speech, drifts into lower case without
        # punctuation and skips minutes. The profile switches on: no text carry-over between windows, temperature
        # retries, audio clean-up before recognition, a second pass over the gaps.
        self.hard_temperature = _parse_temperature(os.getenv("YTCMS_HARD_TEMPERATURE", "0,0.2,0.4,0.6,0.8,1.0"), (0.0, 0.2, 0.4, 0.6, 0.8, 1.0))
        self.hard_condition_on_previous_text = _parse_bool(os.getenv("YTCMS_HARD_CONDITION_ON_PREVIOUS_TEXT", "false"), False)
        # ffmpeg audio filter chain used for the recognition copy of the audio (diarization keeps the original audio)
        self.enhance_filter = os.getenv(
            "YTCMS_ENHANCE_FILTER",
            "highpass=f=70,lowpass=f=7800,afftdn=nr=10:nf=-28,dynaudnorm=f=250:g=13:p=0.95").strip()
        # Second pass over the gaps: a pause between two captions longer than this is decoded again with permissive
        # settings (0 = never). Decoded text is dropped when it looks like a hallucination (see utils/gapfill_ut.py).
        self.gap_min_sec = max(0.0, float(os.getenv("YTCMS_GAP_MIN_SEC", "4.0")))
        self.gap_min_speech_sec = max(0.0, float(os.getenv("YTCMS_GAP_MIN_SPEECH_SEC", "1.0")))
        self.gap_max_nsp = float(os.getenv("YTCMS_GAP_MAX_NSP", "0.85"))
        self.gap_min_logprob = float(os.getenv("YTCMS_GAP_MIN_LOGPROB", "-1.6"))

        # --- normalization of hand-edited captions (mode "normalize") ---
        self.norm_max_chars = max(20, int(os.getenv("YTCMS_NORM_MAX_CHARS", "84")))
        self.norm_max_sec = max(1.0, float(os.getenv("YTCMS_NORM_MAX_SEC", "6.0")))
        self.norm_anchor = os.getenv("YTCMS_NORM_ANCHOR", "true").strip().lower() in ("1", "true", "yes", "on")
        # protection against a stale job of another ytcms server (see utils/claim_ut.py)
        self.claim_guard = os.getenv("YTCMS_CLAIM_GUARD", "true").strip().lower() in ("1", "true", "yes", "on")
        self.node_id = (os.getenv("YTCMS_NODE_ID", "").strip() or socket.gethostname())
        self.norm_anchor_max_sec = max(0.0, float(os.getenv("YTCMS_NORM_ANCHOR_MAX_SEC", "1800")))
        self.norm_min_sec = max(0.2, float(os.getenv("YTCMS_NORM_MIN_SEC", "1.0")))

        # --- glossary correction of terms (utils/glossary_ut.py) ---
        # directory with <topic>.txt files, one term per line; a separate git repository cloned into the service dir
        self.glossary_dir = _resolve_path(os.getenv("YTCMS_GLOSSARY_DIR", "ytglossary"))
        # put the glossary files in order (sorted, no duplicates) when they change; a file edited a moment ago is skipped
        self.glossary_autosort = os.getenv("YTCMS_GLOSSARY_AUTOSORT", "true").strip().lower() in ("1", "true", "yes", "on")
        self.glossary_score = min(0.99, max(0.5, float(os.getenv("YTCMS_GLOSSARY_SCORE", "0.80"))))
        self.glossary_score_other = min(0.99, max(0.5, float(os.getenv("YTCMS_GLOSSARY_SCORE_OTHER", "0.95"))))
        # optional check of the doubtful replacements by a local model (llama.cpp llama-server), empty = off
        self.glossary_llm_url = os.getenv("YTCMS_GLOSSARY_LLM_URL", "").strip()
        self.glossary_llm_model = os.getenv("YTCMS_GLOSSARY_LLM_MODEL", "").strip()
        # replacements with a score from this value up are made without asking the model
        self.glossary_llm_sure = min(1.01, max(0.5, float(os.getenv("YTCMS_GLOSSARY_LLM_SURE", "0.90"))))
        self.glossary_fix_case = os.getenv("YTCMS_GLOSSARY_FIX_CASE", "true").strip().lower() in ("1", "true", "yes", "on")
        self.glossary_fix_spaces = os.getenv("YTCMS_GLOSSARY_FIX_SPACES", "true").strip().lower() in ("1", "true", "yes", "on")
        self.glossary_fix_sentences = os.getenv("YTCMS_GLOSSARY_FIX_SENTENCES", "true").strip().lower() in ("1", "true", "yes", "on")
        self.glossary_fix_ellipsis = os.getenv("YTCMS_GLOSSARY_FIX_ELLIPSIS", "true").strip().lower() in ("1", "true", "yes", "on")
        self.glossary_topic_min_hits = max(1, int(os.getenv("YTCMS_GLOSSARY_TOPIC_MIN_HITS", "3")))
        self.glossary_topic_rel = min(1.0, max(0.0, float(os.getenv("YTCMS_GLOSSARY_TOPIC_REL", "0.4"))))
        # Lost punctuation is put by the model of YTCMS_GLOSSARY_LLM_URL (utils/punct_ut.py); the words never change.
        self.glossary_fix_punct = _parse_bool(os.getenv("YTCMS_GLOSSARY_FIX_PUNCT", "true"), True)
        self.punct_min_chars = max(40, int(os.getenv("YTCMS_PUNCT_MIN_CHARS", "150")))
        self.punct_chunk_words = max(20, int(os.getenv("YTCMS_PUNCT_CHUNK_WORDS", "60")))
        self.punct_max_calls = max(0, int(os.getenv("YTCMS_PUNCT_MAX_CALLS", "400")))
        self.punct_timeout = max(10.0, float(os.getenv("YTCMS_PUNCT_TIMEOUT", "90")))
        self.punct_max_sentence = max(100, int(os.getenv("YTCMS_PUNCT_MAX_SENTENCE", "350")))
        # a heard word that is no Russian word is replaced without the model (needs pymorphy3, see utils/dict_ut.py)
        self.glossary_dict = _parse_bool(os.getenv("YTCMS_GLOSSARY_DICT", "true"), True)
        self.glossary_dict_score = min(0.99, max(0.6, float(os.getenv("YTCMS_GLOSSARY_DICT_SCORE", "0.84"))))
        # the storage of the engine is unreachable when the result is ready: wait for it this long (seconds), the result is kept
        self.deliver_retry_sec = max(0, int(os.getenv("YTCMS_DELIVER_RETRY_SEC", "43200")))
        self.glossary_lead_ratio = max(0.0, float(os.getenv("YTCMS_GLOSSARY_LEAD_RATIO", "2.0")))
        self.glossary_real_score = min(1.0, max(0.8, float(os.getenv("YTCMS_GLOSSARY_REAL_SCORE", "0.95"))))
        self.glossary_llm_timeout = max(2.0, float(os.getenv("YTCMS_GLOSSARY_LLM_TIMEOUT", "20")))

        # Progress euristics when duration == 0
        self.progress_assumed_max_segs = int(os.getenv("YTCMS_PROGRESS_ASSUMED_MAX_SEGS", "20"))

        # Disable context carry-over if needed
        self.condition_on_previous_text = _parse_bool(os.getenv("YTCMS_CONDITION_ON_PREVIOUS_TEXT", "true"), True)

        # Decoder extras
        self.suppress_blank = _parse_bool(os.getenv("YTCMS_SUPPRESS_BLANK", "false"), False)
        self.initial_prompt = os.getenv("YTCMS_INITIAL_PROMPT", "").strip()

        # Long media: transcribe in pieces of this many MINUTES (0 = off, the whole file at once, as before).
        # faster-whisper keeps the whole decoded audio in memory (about 0.6 GB per 2.5 hours, several copies at peak),
        # so a long video can be killed by the OOM killer on a small machine. Pieces are cut with a small overlap
        # and every phrase is taken from the piece it is in the middle of. Only media longer than 1.25 pieces is cut.
        self.long_chunk_min = max(0, int(os.getenv("YTCMS_LONG_CHUNK_MIN", "0")))
        self.long_overlap_sec = max(0.0, float(os.getenv("YTCMS_LONG_OVERLAP_SEC", "4")))

        # Mixed-language mode (chunk-based)
        # Chunk size in seconds for mixed mode
        self.mixed_chunk_sec = int(os.getenv("YTCMS_MIXED_CHUNK_SEC", "30"))
        # Overlap in seconds between chunks (helps reduce boundary artifacts)
        self.mixed_overlap_sec = int(os.getenv("YTCMS_MIXED_OVERLAP_SEC", "0"))
        # Retry isolated chunk language: if chunk language differs from both neighbors which agree, re-run chunk with neighbor language
        self.mixed_retry_isolated_lang = _parse_bool(os.getenv("YTCMS_MIXED_RETRY_ISOLATED_LANG", "true"), True)
        # Lookbehind (seconds of audio prepended to each chunk to avoid cutting beginnings of words)
        self.mixed_lookbehind_sec = float(os.getenv("YTCMS_MIXED_LOOKBEHIND_SEC", "1.0"))

        # Post-processing tuning (segment splitting / filtering)
        # Maximum duration (sec) of final segment before forced split
        self.max_segment_sec = float(os.getenv("YTCMS_MAX_SEGMENT_SEC", "10"))
        # Maximum characters per final segment
        self.max_segment_chars = int(os.getenv("YTCMS_MAX_SEGMENT_CHARS", "140"))
        # Maximum characters per sub-segment while splitting long segments using word timestamps
        self.subseg_max_chars = int(os.getenv("YTCMS_SUBSEG_MAX_CHARS", "70"))
        # Maximum duration (sec) of sub-segment (word-based slicing)
        self.subseg_max_sec = float(os.getenv("YTCMS_SUBSEG_MAX_SEC", "6"))
        # Max seconds from start to consider and remove disclaimer hallucinations
        self.disclaimer_max_sec = float(os.getenv("YTCMS_DISCLAIMER_MAX_SEC", "4"))
        # Filter noise segments (like '____', '---', mostly punctuation)
        self.filter_noise_segments = _parse_bool(os.getenv("YTCMS_FILTER_NOISE_SEGMENTS", "true"), True)

        # Whisper hallucinations over silence/music: "Субтитры сделал DimaTorzok", "Subtitles by the
        # Amara.org community", "Thanks for watching" ... (see utils/hallucination_ut.py)
        self.hallucination_filter = _parse_bool(os.getenv("YTCMS_HALLUCINATION_FILTER", "true"), True)
        # Editable list of known phrases (regexes), relative paths are relative to the service directory
        self.hallucination_file = _resolve_path(os.getenv("YTCMS_HALLUCINATION_FILE", "config/hallucinations.txt"))
        # "Weak" phrases (thank you, thanks for watching...) are removed only if Whisper itself thinks
        # the segment is not speech: no_speech_prob >= this value. 1.1 = never remove weak phrases.
        self.hallucination_weak_nsp = float(os.getenv("YTCMS_HALLUCINATION_WEAK_NSP", "0.35"))
        # Collapse runs of identical consecutive segments (decoder loops) longer than this (0 = off)
        self.hallucination_max_repeat = max(0, int(os.getenv("YTCMS_HALLUCINATION_MAX_REPEAT", "6")))
        # faster-whisper option: skip a segment that looks like a hallucination when it is surrounded
        # by silence longer than N sec (needs word timestamps). 0 = off.
        self.hallucination_silence_threshold = max(0.0, float(os.getenv("YTCMS_HALLUCINATION_SILENCE_THRESHOLD", "0")))

        # Language ID (fastText)
        self.lid_enabled = _parse_bool(os.getenv("YTCMS_LID_ENABLED", "false"), False)
        self.lid_model_path = os.getenv("YTCMS_LID_MODEL_PATH", "").strip()
        self.lid_confidence = float(os.getenv("YTCMS_LID_CONFIDENCE", "0.70"))
        self.lid_favor_neighbors = _parse_bool(os.getenv("YTCMS_LID_FAVOR_NEIGHBORS", "true"), True)

        # === NEW QUEUE SETTINGS ===
        self.redis_queue_key = os.getenv("YTCMS_REDIS_QUEUE_KEY", "ytcms:queue:tasks")
        self.redis_job_prefix = os.getenv("YTCMS_REDIS_JOB_PREFIX", "ytcms:job:")
        self.redis_pub_channel = os.getenv("YTCMS_REDIS_PUB_CHANNEL", "ytcms:notifications")

        # === Speaker diarization (optional; colouring of captions by speaker) ===
        # Master switch. When false the service behaves exactly as before and
        # ignores the "diarize" job option (label-only jobs are rejected).
        self.diarize_enabled = _parse_bool(os.getenv("YTCMS_DIARIZE_ENABLED", "true"), True)
        # Only "sherpa" (sherpa-onnx: pyannote segmentation + speaker embeddings, CPU, no torch).
        self.diarize_backend = os.getenv("YTCMS_DIARIZE_BACKEND", "sherpa").strip().lower()
        # Model paths; relative ones are resolved against the service directory.
        self.diarize_seg_model = _resolve_path(os.getenv(
            "YTCMS_DIARIZE_SEG_MODEL",
            "models/diarization/sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx"))
        self.diarize_emb_model = _resolve_path(os.getenv(
            "YTCMS_DIARIZE_EMB_MODEL",
            "models/diarization/nemo_en_titanet_small.onnx"))
        # Catalog of embedding models (see utils/diarize_models_ut.py, config/diarization.json):
        # the file with the models and their own parameters, the directory with the .onnx files,
        # an optional comma separated list of ids to offer (default: all that are described) and the
        # default model: an id from the catalog (or, as before, a path to a .onnx file; empty = the catalog default).
        self.diarize_models_file = _resolve_path(os.getenv("YTCMS_DIARIZE_MODELS_FILE", "config/diarization.json"))
        self.diarize_models_dir = _resolve_path(os.getenv("YTCMS_DIARIZE_MODELS_DIR", "models/diarization"))
        self.diarize_models_list = [x.strip() for x in os.getenv("YTCMS_DIARIZE_MODELS", "").split(",") if x.strip()]
        self.diarize_emb_model_raw = os.getenv("YTCMS_DIARIZE_EMB_MODEL", "").strip()
        # Clustering threshold: higher -> fewer speakers. Depends on the embedding model!
        # Calibrate with install/diarize_probe.py on a video with a known number of speakers.
        self.diarize_threshold = float(os.getenv("YTCMS_DIARIZE_THRESHOLD", "0.7"))
        # With a forced number of speakers (job option num_speakers>=2): cluster whole turns by their
        # embeddings instead of sherpa's chunk clustering (which fails on long files). Falls back to
        # sherpa's result on any problem. No effect when the number of speakers is not forced.
        self.diarize_turn_cluster = _parse_bool(os.getenv("YTCMS_DIARIZE_TURN_CLUSTER", "true"), True)
        self.diarize_turn_min_sec = float(os.getenv("YTCMS_DIARIZE_TURN_MIN_SEC", "1.5"))
        self.diarize_num_threads = max(1, int(os.getenv("YTCMS_DIARIZE_NUM_THREADS", "2")))
        self.diarize_min_duration_on = float(os.getenv("YTCMS_DIARIZE_MIN_DURATION_ON", "0.3"))
        self.diarize_min_duration_off = float(os.getenv("YTCMS_DIARIZE_MIN_DURATION_OFF", "0.5"))
        # Post-processing of the labels (see utils/diarize_ut.py)
        self.diarize_max_speakers = max(2, int(os.getenv("YTCMS_DIARIZE_MAX_SPEAKERS", "8")))
        self.diarize_min_speaker_sec = float(os.getenv("YTCMS_DIARIZE_MIN_SPEAKER_SEC", "3.0"))
        self.diarize_min_speaker_ratio = float(os.getenv("YTCMS_DIARIZE_MIN_SPEAKER_RATIO", "0.05"))
        self.diarize_nearest_sec = float(os.getenv("YTCMS_DIARIZE_NEAREST_SEC", "1.5"))
        # CSS class prefix in the VTT: <c.spk1>..</c>. Must match the player CSS.
        self.diarize_class_prefix = os.getenv("YTCMS_DIARIZE_CLASS_PREFIX", "spk").strip() or "spk"
        # Refuse to diarize audio longer than this (0 = no limit). The whole
        # track is held in memory as float32 (~230 MB per hour of audio) by the
        # diarization subprocess.
        self.diarize_max_audio_sec = float(os.getenv("YTCMS_DIARIZE_MAX_AUDIO_SEC", "0"))
        # Kill the diarization subprocess if it runs longer than this (0 = never)
        self.diarize_timeout_sec = float(os.getenv("YTCMS_DIARIZE_TIMEOUT_SEC", "7200"))


@lru_cache()
def get_settings() -> Settings:
    return Settings()