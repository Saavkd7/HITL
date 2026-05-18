#!/bin/bash
# Uso: ./run.sh video.mp4   <-- (Para un video)
# Uso: ./run.sh mis_fotos/  <-- (Para una carpeta de imágenes)

if [ -z "$1" ]; then
    echo "❌ ERROR: Debes proveer la ruta del video o la carpeta de imágenes."
    exit 1
fi

# 1. Obtenemos la ruta absoluta de lo que pasaste por consola
TARGET_PATH=$(readlink -f "$1")

# 2. Obtenemos el nombre del archivo/carpeta final
TARGET_NAME=$(basename "$TARGET_PATH")

# 3. Obtenemos la ruta "padre" para montarla entera en Docker
# Así Docker tiene acceso sea un archivo suelto o una carpeta
PARENT_DIR=$(dirname "$TARGET_PATH")

# Permisos para X11 (Interfaz gráfica)
xhost +local:docker > /dev/null

echo "🚀 Iniciando Docker. Montando: $PARENT_DIR"

# Ejecución del contenedor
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
    grounding-sam2-dev-v2 python /app/workspace/Framework.py "/app/external_data/$TARGET_NAME"
