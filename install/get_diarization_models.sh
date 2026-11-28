#!/bin/sh
# Download models for speaker diarization into <service dir>/models/diarization/
# (models/ is git-ignored). Needs: curl, tar with bzip2 support.
#
# Usage:
#   install/get_diarization_models.sh                 segmentation model + the standard set of embedding models
#   install/get_diarization_models.sh --list          show the standard set
#   install/get_diarization_models.sh FILE.onnx ...   segmentation model + the listed embedding models only
#                                                     (any file of the sherpa-onnx "speaker-recongition-models"
#                                                     release; the typo in the name is theirs)
#
# The standard set matches config/diarization.json (the models and their clustering thresholds).
# A model that is downloaded but not described in that file gets the global threshold - add its entry
# (see README, "Diarization models"). Files that are already present are not downloaded again.
set -u

DIR="$(cd "$(dirname "$0")/.." && pwd)/models/diarization"
BASE="https://github.com/k2-fsa/sherpa-onnx/releases/download"

STANDARD="nemo_en_titanet_small.onnx
nemo_en_titanet_large.onnx
3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx
wespeaker_en_voxceleb_CAM++_LM.onnx"

if [ "${1:-}" = "--list" ]; then
    echo "$STANDARD"
    exit 0
fi

if [ "$#" -gt 0 ]; then
    MODELS="$*"
else
    MODELS="$STANDARD"
fi

mkdir -p "$DIR"
cd "$DIR" || exit 1
FAIL=0

if [ ! -f sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx ]; then
    echo "Downloading segmentation model..."
    if curl -fL -o seg.tar.bz2 "$BASE/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2" \
        && tar xf seg.tar.bz2; then
        :
    else
        echo "FAILED: segmentation model" >&2
        FAIL=1
    fi
    rm -f seg.tar.bz2
fi

for EMB in $MODELS; do
    if [ -f "$EMB" ]; then
        echo "Already present: $EMB"
        continue
    fi
    echo "Downloading embedding model $EMB ..."
    # download to a temporary name: a broken download must never look like a model
    if curl -fL -o "$EMB.part" "$BASE/speaker-recongition-models/$EMB"; then
        mv "$EMB.part" "$EMB"
    else
        rm -f "$EMB.part"
        echo "FAILED: $EMB" >&2
        FAIL=1
    fi
done

echo
echo "Files in $DIR:"
ls -la "$DIR"
echo
echo "Models are described in config/diarization.json; the default one is set there"
echo "(or by YTCMS_DIARIZE_EMB_MODEL in .env). Restart ytcms to pick up new files."
exit $FAIL
