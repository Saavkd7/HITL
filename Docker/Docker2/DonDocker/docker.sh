#!/bin/bash
# install.sh
echo "🚀 Iniciando construcción de la imagen Grounded-SAM2..."
docker build -t grounding-sam2-dev-v2 .
