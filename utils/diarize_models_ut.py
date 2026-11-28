"""
Catalog of speaker-embedding models for diarization.

Sources (in this order of authority):
  1. config/diarization.json (YTCMS_DIARIZE_MODELS_FILE): the models the service knows, with
     their own parameters (the clustering threshold depends on the model!);
  2. YTCMS_DIARIZE_MODELS: optional comma separated list of model ids to OFFER (a subset / the order);
  3. YTCMS_DIARIZE_EMB_MODEL: the default model, an id from the catalog or (legacy) a path to a .onnx file.

The catalog NEVER raises: whatever is wrong with the files or the settings, the service must keep
running. Problems are collected in `Catalog.warnings` (logged once) and the nearest sane value is used:
  - JSON missing / broken / wrong structure  -> built-in catalog (the one default model);
  - an entry with a bad field                -> the field is replaced by the global default, the entry stays;
  - an id listed in YTCMS_DIARIZE_MODELS without a JSON entry -> file "<id>.onnx" and global parameters;
  - the model file is not on disk            -> the model is not offered (but stays described);
  - the default model is unknown/unavailable -> the first available model.

This module imports nothing heavy (no sherpa, no onnxruntime).
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("diarization")

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+\-]{0,63}$")
# Used when config/diarization.json cannot be used at all
BUILTIN_DEFAULT_ID = "nemo_en_titanet_small"
BUILTIN_DEFAULT_FILE = "nemo_en_titanet_small.onnx"


@dataclass
class ModelSpec:
    id: str
    title: str
    path: str                      # absolute path of the .onnx file
    threshold: float               # clustering threshold for this model
    min_speaker_ratio: Optional[float] = None   # None = global YTCMS_DIARIZE_MIN_SPEAKER_RATIO
    available: bool = False        # the file exists on disk
    note: str = ""


@dataclass
class Catalog:
    models: Dict[str, ModelSpec] = field(default_factory=dict)   # offered + described models, in order
    default_id: str = ""
    warnings: List[str] = field(default_factory=list)

    def available(self) -> List[ModelSpec]:
        return [m for m in self.models.values() if m.available]

    def get(self, model_id: Optional[str]) -> Optional[ModelSpec]:
        """Spec of an AVAILABLE model; empty id = the default one; None if there is no such model."""
        mid = (model_id or "").strip() or self.default_id
        m = self.models.get(mid)
        return m if (m and m.available) else None

    def public_list(self) -> List[Dict[str, Any]]:
        """What the application is told (Info label): only available models."""
        return [{"id": m.id, "title": m.title, "threshold": m.threshold, "default": m.id == self.default_id}
                for m in self.available()]


def _num(val: Any, default: Optional[float], what: str, warns: List[str], lo: float = 0.0, hi: float = 2.0) -> Optional[float]:
    if val is None:
        return default
    try:
        x = float(val)
        if lo < x <= hi:
            return x
    except (TypeError, ValueError):
        pass
    warns.append(f"{what}: bad value {val!r}, using {default!r}")
    return default


def _read_json(path: str, warns: List[str]) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        warns.append(f"{path} not found, built-in model list is used")
        return None
    except Exception as e:  # broken JSON, permissions...
        warns.append(f"{path} cannot be read ({type(e).__name__}: {e}), built-in model list is used")
        return None
    if not isinstance(data, dict) or not isinstance(data.get("models"), dict):
        warns.append(f"{path}: expected an object with a \"models\" object, built-in model list is used")
        return None
    return data


def build_catalog(
    *,
    json_path: str,
    models_dir: str,
    offer_ids: Optional[List[str]],
    default_env: str,
    global_threshold: float,
    default_path: str = "",
) -> Catalog:
    warns: List[str] = []
    cat = Catalog(warnings=warns)
    data = _read_json(json_path, warns)

    raw_models: Dict[str, Any] = dict(data["models"]) if data else {}
    if not raw_models:
        if data:
            warns.append(f"{json_path}: no models described, built-in model list is used")
        raw_models = {BUILTIN_DEFAULT_ID: {"title": "TitaNet small (English)", "file": BUILTIN_DEFAULT_FILE}}

    # 1. entries of the JSON file
    described: Dict[str, ModelSpec] = {}
    for mid, ent in raw_models.items():
        if not isinstance(mid, str) or not _ID_RE.match(mid):
            warns.append(f"model id {mid!r} is not allowed (letters, digits, _ . + -), skipped")
            continue
        if not isinstance(ent, dict):
            warns.append(f"model {mid}: the entry must be an object, defaults are used")
            ent = {}
        fname = ent.get("file") or f"{mid}.onnx"
        if not isinstance(fname, str) or not fname.strip() or "/" in fname or "\\" in fname or fname.startswith("."):
            warns.append(f"model {mid}: \"file\" must be a plain file name inside {models_dir}, skipped")
            continue
        described[mid] = ModelSpec(
            id=mid,
            title=str(ent.get("title") or mid),
            path=os.path.join(models_dir, fname.strip()),
            threshold=_num(ent.get("threshold"), global_threshold, f"model {mid}: threshold", warns) or global_threshold,
            min_speaker_ratio=_num(ent.get("min_speaker_ratio"), None, f"model {mid}: min_speaker_ratio", warns, lo=-0.0001, hi=1.0),
            note=str(ent.get("note") or ""),
        )

    # 2. which ones to offer, in which order
    order: List[str]
    if offer_ids:
        order = []
        for mid in offer_ids:
            if mid in order:
                continue
            if mid not in described:
                if not _ID_RE.match(mid):
                    warns.append(f"YTCMS_DIARIZE_MODELS: id {mid!r} is not allowed, skipped")
                    continue
                fname = mid if mid.lower().endswith(".onnx") else f"{mid}.onnx"
                warns.append(f"YTCMS_DIARIZE_MODELS: {mid} has no entry in {os.path.basename(json_path)}; "
                             f"file {fname} and the global threshold {global_threshold} are used - add the entry with its own parameters")
                described[mid] = ModelSpec(id=mid, title=mid, path=os.path.join(models_dir, fname), threshold=global_threshold)
            order.append(mid)
        for mid in described:        # described but not offered: kept for reference, marked unavailable below
            if mid not in order:
                described[mid].note = (described[mid].note + " (not in YTCMS_DIARIZE_MODELS)").strip()
        offered = set(order)
    else:
        order = list(described.keys())
        offered = set(order)

    for mid in order:
        m = described[mid]
        m.available = mid in offered and os.path.isfile(m.path)
        if mid in offered and not m.available:
            warns.append(f"model {mid}: file {m.path} not found - the model is not offered (run install/get_diarization_models.sh)")
        cat.models[mid] = m

    # 3. default
    wanted = (default_env or "").strip()
    default_id = ""
    if wanted:
        if wanted in cat.models:
            default_id = wanted
        else:
            # legacy: YTCMS_DIARIZE_EMB_MODEL is a path to a file (possibly outside the models directory)
            base = os.path.basename(wanted.replace("\\", "/"))
            given = default_path if (default_path and os.path.isfile(default_path)) else ""
            for m in cat.models.values():
                if os.path.basename(m.path) == base:
                    if given:
                        m.path, m.available = given, True      # the file the administrator pointed to wins
                    default_id = m.id
                    break
            if not default_id and given:
                stem = re.sub(r"\.onnx$", "", base, flags=re.I)
                if _ID_RE.match(stem):
                    warns.append(f"YTCMS_DIARIZE_EMB_MODEL={wanted}: not in the catalog, used as {stem} with the global threshold {global_threshold}")
                    cat.models[stem] = ModelSpec(id=stem, title=stem, path=given, threshold=global_threshold, available=True)
                    default_id = stem
            if not default_id:
                warns.append(f"YTCMS_DIARIZE_EMB_MODEL={wanted}: unknown model, using the default of the catalog")
    if not default_id and data and isinstance(data.get("default"), str) and data["default"] in cat.models:
        default_id = data["default"]
    if not default_id or not cat.models[default_id].available:
        if default_id:
            warns.append(f"default model {default_id} is not available")
        first = cat.available()
        default_id = first[0].id if first else (default_id or next(iter(cat.models), ""))
    cat.default_id = default_id
    return cat


# --- process-wide cache; rebuilt when the JSON changes or the service is restarted ----------------
_lock = threading.Lock()
_cache: Dict[str, Any] = {"key": None, "cat": None}


def get_catalog(settings) -> Catalog:
    try:
        mtime = os.path.getmtime(settings.diarize_models_file)
    except OSError:
        mtime = None
    key = (settings.diarize_models_file, mtime, settings.diarize_models_dir,
           tuple(settings.diarize_models_list or ()), settings.diarize_emb_model_raw, settings.diarize_threshold)
    with _lock:
        if _cache["key"] != key:
            cat = build_catalog(
                json_path=settings.diarize_models_file,
                models_dir=settings.diarize_models_dir,
                offer_ids=list(settings.diarize_models_list or []),
                default_env=settings.diarize_emb_model_raw,
                global_threshold=settings.diarize_threshold,
                default_path=settings.diarize_emb_model,
            )
            for w in cat.warnings:
                logger.warning(f"diarization models: {w}")
            logger.info("diarization models offered: %s (default: %s)",
                        ", ".join(m.id for m in cat.available()) or "none", cat.default_id or "-")
            _cache["key"], _cache["cat"] = key, cat
        return _cache["cat"]
