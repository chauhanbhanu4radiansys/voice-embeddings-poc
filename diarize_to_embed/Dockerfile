# Multi-stage Dockerfile for Voice Embeddings POC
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

# Stage 2: Runtime environment
FROM python:3.12-slim AS runtime

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy downloaded model files from stage 1
COPY --from=model-downloader /app/pretrained_models ./pretrained_models

# Copy application code
COPY flow_foss_overlap_detection.py .
COPY flow2.py .
COPY torchaudio_patch.py .

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Default command (can be overridden)
CMD ["python", "--help"]
