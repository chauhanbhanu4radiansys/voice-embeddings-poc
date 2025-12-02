# ============================================================================
# Stage 1: Download Model Files
# ============================================================================
FROM python:3.12-slim AS model-downloader

# Install huggingface_hub for downloading model files
RUN pip install --no-cache-dir huggingface_hub

# Create directory for model files
WORKDIR /models

# Copy download script
COPY download_model.py .

# Run download script to fetch all required model files
RUN python download_model.py

# Verify required files were downloaded
RUN ls -lh pretrained_models/spkrec-ecapa-voxceleb/ && \
    echo "Model files verification:" && \
    test -f pretrained_models/spkrec-ecapa-voxceleb/hyperparams.yaml && \
    test -f pretrained_models/spkrec-ecapa-voxceleb/embedding_model.ckpt && \
    test -f pretrained_models/spkrec-ecapa-voxceleb/mean_var_norm_emb.ckpt && \
    test -f pretrained_models/spkrec-ecapa-voxceleb/classifier.ckpt && \
    (test -f pretrained_models/spkrec-ecapa-voxceleb/label_encoder.txt || \
     test -f pretrained_models/spkrec-ecapa-voxceleb/label_encoder.ckpt) && \
    echo "All required model files present ✓"

# ============================================================================
# Stage 2: Runtime Image
# ============================================================================
FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Install system dependencies
# - ffmpeg: for audio conversion (.mov files)
# - build-essential: for compiling some Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better layer caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy model files from downloader stage
COPY --from=model-downloader /models/pretrained_models ./pretrained_models

# Copy application code
COPY flow*.py ./
COPY README.md ./

# Create directory for temporary files (if needed)
RUN mkdir -p /tmp

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Default command (can be overridden)
CMD ["python", "flow1.py", "--help"]


