# Multi-stage Dockerfile for Voice Identification
# Stage 1: Download ECAPA-TDNN model weights
FROM python:3.12-slim AS model-downloader

WORKDIR /app

# Install dependencies for model download
RUN pip install --no-cache-dir huggingface_hub==0.25.0

# Download ECAPA-TDNN model from SpeechBrain
RUN python -c "\
from huggingface_hub import snapshot_download; \
snapshot_download(\
    repo_id='speechbrain/spkrec-ecapa-voxceleb',\
    local_dir='pretrained_models/spkrec-ecapa-voxceleb',\
    local_dir_use_symlinks=False\
)"

# Stage 2: Install ONLY speechbrain (and its problematic dependencies) in regular Python image
# This is the only package that needs compilation - everything else has wheels
FROM --platform=linux/amd64 python:3.11-slim AS speechbrain-builder

WORKDIR /app

# Update pip
RUN pip install --upgrade pip

# Install system dependencies for compilation
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    make \
    cmake \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Install only speechbrain (this will compile soxr/sentencepiece if needed)
# Try normal install, fallback to --no-deps if optional deps fail
RUN pip install --no-cache-dir "numpy<2.0.0" && \
    pip install --no-cache-dir "speechbrain==0.5.16" hyperpyyaml

# Stage 3: AWS Lambda runtime environment
FROM --platform=linux/amd64 public.ecr.aws/lambda/python:3.11

# Update pip
RUN pip install --upgrade pip

# Install build tools and minimal tools needed for FFmpeg download
RUN yum install -y \
    tar \
    xz \
    gcc \
    gcc-c++ \
    make \
    cmake \
    libsndfile \
    pkgconfig \
    && yum clean all

# Install FFmpeg for audio/video processing
RUN cd /tmp && \
    curl -L --retry 5 --retry-delay 10 --connect-timeout 60 https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz -o ffmpeg.tar.xz && \
    tar -xf ffmpeg.tar.xz && \
    cp ffmpeg-*-amd64-static/ffmpeg /usr/local/bin/ && \
    cp ffmpeg-*-amd64-static/ffprobe /usr/local/bin/ && \
    chmod +x /usr/local/bin/ffmpeg /usr/local/bin/ffprobe && \
    rm -rf /tmp/ffmpeg*

# Install ALL packages directly in Lambda image (they have pre-built wheels for amd64)
# This is much faster than copying from another stage
RUN pip install --no-cache-dir \
    "numpy<2.0.0" \
    "torch>=2.2.0" \
    "torchaudio>=2.2.0" \
    "soxr<1.0.0" \
    librosa \
    soundfile \
    scipy \
    scikit-learn \
    tqdm \
    python-dotenv \
    "huggingface_hub==0.25.0" \
    "pinecone==8.0.0" \
    "ruamel.yaml" \
    boto3

# Copy ONLY speechbrain from builder stage (the only package that needed compilation)
# Create site-packages directory first
RUN mkdir -p /var/lang/lib/python3.11/site-packages

# Copy speechbrain packages to temp location first
COPY --from=speechbrain-builder /usr/local/lib/python3.11/site-packages/ /tmp/speechbrain-packages/

# Copy speechbrain and hyperpyyaml (if exists) to site-packages
RUN cp -r /tmp/speechbrain-packages/speechbrain* /var/lang/lib/python3.11/site-packages/ 2>/dev/null && \
    (cp -r /tmp/speechbrain-packages/hyperpyyaml* /var/lang/lib/python3.11/site-packages/ 2>/dev/null || true) && \
    rm -rf /tmp/speechbrain-packages

# Copy downloaded model files from stage 1
COPY --from=model-downloader /app/pretrained_models ${LAMBDA_TASK_ROOT}/pretrained_models

# Copy application code
COPY lambda/handler.py ${LAMBDA_TASK_ROOT}/
COPY lambda/torchaudio_patch.py ${LAMBDA_TASK_ROOT}/
COPY src/ ${LAMBDA_TASK_ROOT}/src/

# Set environment variables
ENV PYTHONPATH=/var/lang/lib/python3.11/site-packages:${LAMBDA_TASK_ROOT}
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Set the CMD to your handler
CMD ["handler.handler"]
