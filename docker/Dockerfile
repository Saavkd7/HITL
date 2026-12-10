# HITL auto-labeler: GroundingDINO Swin-B + SAM 2.1 Hiera-L, PyTorch 2.3.1 / CUDA 12.1.
# Build from the repo root:  docker build -f docker/Dockerfile -t hitl:latest .
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-devel

ENV AM_I_DOCKER=True \
    CUDA_HOME=/usr/local/cuda-12.1/ \
    PATH=/usr/local/cuda-12.1/bin:${PATH} \
    LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:${LD_LIBRARY_PATH} \
    TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0" \
    CC=gcc-10 CXX=g++-10 \
    QT_X11_NO_MITSHM=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        wget ffmpeg git ninja-build gcc-10 g++-10 \
        libsm6 libxext6 libxrender-dev libgl1-mesa-glx libglib2.0-0 \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python deps. Torch is NOT upgraded: SAM 2 and GroundingDINO are installed with the base image's torch.
RUN pip install --no-cache-dir \
        "numpy<2" "transformers==4.38.2" opencv-python \
        supervision pycocotools addict yapf timm hydra-core omegaconf iopath

# SAM 2 and GroundingDINO, pinned to the commits the experiments were run with.
ARG SAM2_COMMIT=2b90b9f5ceec907a1c18123530e92e794ad901a4
ARG GDINO_COMMIT=856dde20aee659246248e20734ef9ba5214f5e44
RUN git clone https://github.com/facebookresearch/segment-anything-2.git \
    && cd segment-anything-2 && git checkout ${SAM2_COMMIT} \
    && pip install --no-deps -e .
RUN git clone https://github.com/IDEA-Research/GroundingDINO.git \
    && cd GroundingDINO && git checkout ${GDINO_COMMIT} \
    && python setup.py build_ext --inplace && pip install -e .

# Official weights, downloaded from their authors (not redistributed by this repo).
RUN mkdir -p /app/gdino_checkpoints /app/segment-anything-2/checkpoints \
    && wget -q -O /app/gdino_checkpoints/groundingdino_swinb_cogcoor.pth \
        https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha2/groundingdino_swinb_cogcoor.pth \
    && wget -q -O /app/segment-anything-2/checkpoints/sam2.1_hiera_large.pt \
        https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt

COPY hitl/ /app/hitl/
WORKDIR /app/workspace
ENTRYPOINT ["python", "-u", "/app/hitl/framework.py"]
