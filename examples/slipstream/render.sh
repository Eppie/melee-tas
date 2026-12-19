#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
mode=${1:-preview}
[[ "$mode" == preview || "$mode" == full ]] || { echo 'Choose preview or full' >&2; exit 2; }
: "${TAS_ISO:?Set TAS_ISO to an absolute path}"
: "${TAS_ISHIIRUKA:?Set TAS_ISHIIRUKA to the built playback source tree}"
export view="$root/viewer" TAS_CAMERA="$root/.local/film/play-60"
export TAS_DOLPHIN="$TAS_ISHIIRUKA/build/Binaries/dolphin-emu-nogui"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="$root/.venv/bin/python"
cam="$root/examples/slipstream/camera"
mkdir -p "$root/output"
work=$(mktemp -d "$root/output/slipstream.XXXXXXXX")
export game="$work/Slipstream.slp"
echo "Rendering in $work"
"$root/tas" demo --verify --out "$game"
cd "$work"
CINEMA=trace CINEMA_LOCK=1 BONES_LOG="$work/match.bones" "$py" "$view/capture.py" "$game" "$work/ref" -123 545 0 0 0
"$py" "$cam/audio.py"
"$py" "$cam/score.py" ref/game.wav
if [[ "$mode" == preview ]]; then
    "$py" "$cam/director.py" draft
    "$py" "$view/compare_native.py" "$game" draft
    ffmpeg -v error -nostdin -framerate 60000/1001 -start_number 4 \
        -i 'draft/User/Dump/Frames/framedump_%d.png' -frames:v 1055 \
        -vf 'crop=iw:ih*0.75,scale=854:480,setsar=1,format=yuv420p' -c:v libx264 -crf 17 picture.mp4
    ffmpeg -v error -nostdin -i picture.mp4 -i master.wav -c:v copy -c:a aac -movflags +faststart Slipstream.mp4
else
    "$py" "$cam/light.py" 0 11
    "$py" "$cam/verify_camera.py"
    "$py" "$view/compare_native.py" "$game" lens00
    bash "$cam/encode.sh"
fi
echo "$work/Slipstream.mp4"
