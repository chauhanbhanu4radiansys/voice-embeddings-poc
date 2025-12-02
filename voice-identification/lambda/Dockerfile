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

# Stage 2: AWS Lambda runtime environment
FROM --platform=linux/amd64 public.ecr.aws/lambda/python:3.11

# Update pip first to avoid compatibility issues
RUN pip install --upgrade pip

# Install minimal tools needed for FFmpeg download
# Lambda base image has curl, but needs tar and xz for .tar.xz extraction
RUN yum install -y tar xz && yum clean all

# Install FFmpeg for audio/video processing (required for librosa/soundfile)
# Using static binary to avoid compilation dependencies
RUN cd /tmp && \
    curl -L https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz -o ffmpeg.tar.xz && \
    tar -xf ffmpeg.tar.xz && \
    cp ffmpeg-*-amd64-static/ffmpeg /usr/local/bin/ && \
    cp ffmpeg-*-amd64-static/ffprobe /usr/local/bin/ && \
    chmod +x /usr/local/bin/ffmpeg /usr/local/bin/ffprobe && \
    rm -rf /tmp/ffmpeg*

# Copy requirements first to leverage Docker cache
COPY lambda/requirements.txt ${LAMBDA_TASK_ROOT}/

# Install Python dependencies
# Install numpy first (with pinned version) to ensure pre-built wheel is used
RUN pip install --no-cache-dir "numpy<2.0.0"

# Install other dependencies (torch, torchaudio, etc. come as pre-built wheels)
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt

# Copy downloaded model files from stage 1
COPY --from=model-downloader /app/pretrained_models ${LAMBDA_TASK_ROOT}/pretrained_models

# Copy application code (build context should be voice-identification directory)
COPY lambda/handler.py ${LAMBDA_TASK_ROOT}/
COPY lambda/torchaudio_patch.py ${LAMBDA_TASK_ROOT}/
COPY src/ ${LAMBDA_TASK_ROOT}/src/

# Set environment variables
ENV PYTHONPATH=${LAMBDA_TASK_ROOT}
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Set the CMD to your handler
# The handler function is in handler.py at the root of LAMBDA_TASK_ROOT
CMD ["handler.handler"]
