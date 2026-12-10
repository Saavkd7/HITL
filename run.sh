#!/bin/bash
# Calibrate once on a few frames (GUI), then label the whole input automatically.
# Usage:  ./run.sh <video.mp4 | folder_of_images> [output_dir]
# Env:    IMAGE (default hitl:latest)
set -euo pipefail
[ $# -ge 1 ] || { echo "Usage: $0 <video.mp4 | image_folder> [output_dir]"; exit 1; }
IN="$(readlink -f "$1")"; OUT="$(readlink -f "${2:-./hitl_output}")"; IMAGE="${IMAGE:-hitl:latest}"
REPO="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT"
xhost +local:docker > /dev/null 2>&1 || echo "warning: xhost not available, the calibration window may not open"
docker run -it --rm --gpus all --ipc=host --shm-size=2gb \
    -e DISPLAY="${DISPLAY:-:0}" -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
    -v "$REPO/hitl:/app/hitl:ro" \
    -v "$(dirname "$IN"):/app/input:ro" \
    -v "$OUT:/app/workspace" \
    "$IMAGE" "/app/input/$(basename "$IN")"
