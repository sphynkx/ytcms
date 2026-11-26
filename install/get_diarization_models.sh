#!/bin/sh
# Download models for speaker diarization into <service dir>/models/diarization/
# (models/ is git-ignored). Needs: curl, tar with bzip2 support.
#
# Usage: install/get_diarization_models.sh [embedding-model-file]
#
# Embedding models (all from sherpa-onnx "speaker-recongition-models" release; the typo is theirs):
#   nemo_en_titanet_small.onnx                                    (default; small and fast)
#   3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx
#   3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx
#   wespeaker_en_voxceleb_resnet34.onnx                           (needs a much lower threshold)
# The clustering threshold depends on the model - calibrate with install/diarize_probe.py.
set -eu

DIR="$(cd "$(dirname "$0")/.." && pwd)/models/diarization"
EMB="${1:-nemo_en_titanet_small.onnx}"
BASE="https://github.com/k2-fsa/sherpa-onnx/releases/download"

mkdir -p "$DIR"
cd "$DIR"

if [ ! -f sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx ]; then
    echo "Downloading segmentation model..."
    curl -fL -o seg.tar.bz2 "$BASE/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
    tar xf seg.tar.bz2
    rm -f seg.tar.bz2
fi

if [ ! -f "$EMB" ]; then
    echo "Downloading embedding model $EMB ..."
    curl -fL -o "$EMB" "$BASE/speaker-recongition-models/$EMB"
fi

echo "Done. Files in $DIR:"
ls -la "$DIR"
echo
echo "Set in .env:  YTCMS_DIARIZE_ENABLED=true   YTCMS_DIARIZE_EMB_MODEL=models/diarization/$EMB"
