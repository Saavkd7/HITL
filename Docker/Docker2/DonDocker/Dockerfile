FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-devel

# 1. Configuración de Entorno (Fijamos CUDA 12.1)
ENV AM_I_DOCKER=True
ENV CUDA_HOME=/usr/local/cuda-12.1/
ENV PATH=/usr/local/cuda-12.1/bin:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:${LD_LIBRARY_PATH}
ENV TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0"
ENV CC=gcc-10
ENV CXX=g++-10

# 2. Dependencias de Sistema
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget ffmpeg git ninja-build gcc-10 g++-10 \
    libsm6 libxext6 libxrender-dev libgl1-mesa-glx libglib2.0-0 \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 3. Instalación de librerías base
RUN pip install --no-cache-dir \
    "numpy<2" "transformers==4.38.2" opencv-python \
    supervision pycocotools addict yapf timm

# 4. INSTALACIÓN DE SAM 2 (PROHIBIDO ACTUALIZAR TORCH)
# Usamos --no-deps para que no instale Torch 2.6/CUDA 13
RUN git clone https://github.com/facebookresearch/segment-anything-2.git \
    && cd segment-anything-2 \
    && pip install --no-deps -e .

# 2. Instalación de librerías base (Añadimos las que SAM 2 necesita para correr)
RUN pip install --no-cache-dir \
    "numpy<2" "transformers==4.38.2" opencv-python \
    supervision pycocotools addict yapf timm \
    hydra-core omegaconf iopath \
    hdbscan
    
# 5. INSTALACIÓN DE GROUNDING DINO
# Eliminamos el -r requirements.txt para que no intente actualizar nada
RUN git clone https://github.com/IDEA-Research/GroundingDINO.git \
    && cd GroundingDINO \
    && python setup.py build_ext --inplace \
    && pip install -e .

# 6. Preparación de tu Aplicación y Pesos
RUN mkdir -p /app/workspace /app/gdino_checkpoints /app/segment-anything-2/checkpoints
COPY groundingdino_swinb_cogcoor.pth /app/gdino_checkpoints/
COPY sam2.1_hiera_large.pt /app/segment-anything-2/checkpoints/

ENV DISPLAY=:0
ENV QT_X11_NO_MITSHM=1

WORKDIR /app/workspace
CMD ["python", "-u", "Framework.py"]
