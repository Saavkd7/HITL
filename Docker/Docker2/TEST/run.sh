#!/bin/bash
# Usage: ./run.sh video.mp4     <-- (For a single video)
# Usage: ./run.sh my_photos/    <-- (For a folder of images)

# Check if an argument was provided
if [ -z "$1" ]; then
    echo "❌ ERROR: You must provide the path to a video file or an image folder."
    exit 1
fi

# 1. Get the absolute path of the provided input
TARGET_PATH=$(readlink -f "$1")

# 2. Get the final filename or folder name
TARGET_NAME=$(basename "$TARGET_PATH")

# 3. Get the "parent" directory to mount it entirely into Docker
# This ensures Docker has access whether it's a single file or a full folder
PARENT_DIR=$(dirname "$TARGET_PATH")

# Permissions for X11 (Graphical Interface / GUI Support)
xhost +local:docker > /dev/null

echo "🚀 Starting Docker. Mounting: $PARENT_DIR"

# Container Execution
docker run -it --rm \
    --gpus all \
    --net=host \
    --ipc=host \
    --shm-size=2gb \
    --env="DISPLAY=$DISPLAY" \
    --env="QT_X11_NO_MITSHM=1" \
    --volume="/tmp/.X11-unix:/tmp/.X11-unix:rw" \
    --volume="$(pwd):/app/workspace" \
    --volume="$PARENT_DIR:/app/external_data:ro" \
    g-sam2-dev python /app/workspace/Framework.py "/app/external_data/$TARGET_NAME"
