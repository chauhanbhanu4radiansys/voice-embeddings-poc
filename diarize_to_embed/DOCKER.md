# Docker Build and Usage Guide

This guide explains how to build and use the Docker image for speaker diarization.

## Building the Docker Image

### Basic Build
```bash
docker build -t voice-speaker-diarization:latest .
```

### Build with Cache (Faster)
```bash
docker build --cache-from voice-speaker-diarization:latest -t voice-speaker-diarization:latest .
```

## Multi-Stage Build Explanation

The Dockerfile uses a multi-stage build:

1. **Stage 1 (model-downloader)**:
   - Downloads model files from HuggingFace
   - Verifies all files are present
   - ~100-200MB download

2. **Stage 2 (runtime)**:
   - Installs Python dependencies
   - Copies model files from Stage 1
   - Copies application code
   - Final image size optimized

## Running the Container

### Flow 1: Diarize and Store Embeddings
```bash
docker run --rm \
  -v $(pwd)/audio:/app/audio_input:ro \
  -v $(pwd)/.env:/app/.env:ro \
  voice-speaker-diarization:latest \
  python flow1.py /app/audio_input/your_audio.wav
```

### Flow 2: Query Similar Speakers
```bash
docker run --rm \
  -v $(pwd)/audio:/app/audio_input:ro \
  -v $(pwd)/.env:/app/.env:ro \
  voice-speaker-diarization:latest \
  python flow2.py /app/audio_input/snippet.wav --top_k 10
```

### Using Docker Compose
```bash
# Build and run
docker-compose build
docker-compose run --rm voice-diarization python flow1.py /app/audio_input/audio.wav
```

## Environment Variables

The container needs access to your `.env` file with:
```
PINECONE_API_KEY=your_pinecone_api_key_here
```

Mount it as a volume:
```bash
-v $(pwd)/.env:/app/.env:ro
```

## Volume Mounts

- **Audio Input**: Mount directory containing audio files
- **Output**: Mount directory for outputs (if needed)
- **.env**: Mount environment file for API keys

## Image Size

- **Stage 1 (model-downloader)**: ~500MB (temporary, not in final image)
- **Stage 2 (runtime)**: ~2-3GB (includes Python, dependencies, models)

## Troubleshooting

### Model Files Not Found
If you see errors about missing model files:
```bash
# Check if model files are in the image
docker run --rm voice-speaker-diarization:latest ls -lh /app/pretrained_models/spkrec-ecapa-voxceleb/
```

### FFmpeg Not Found
The image includes ffmpeg for .mov conversion. If you see errors:
```bash
# Verify ffmpeg is installed
docker run --rm voice-speaker-diarization:latest ffmpeg -version
```

### Permission Issues
If you have permission issues with mounted volumes:
```bash
# Run with user permissions
docker run --rm -u $(id -u):$(id -g) ...
```

## Development

### Interactive Shell
```bash
docker run --rm -it \
  -v $(pwd):/app \
  -v $(pwd)/.env:/app/.env:ro \
  voice-speaker-diarization:latest \
  /bin/bash
```

### Rebuild After Code Changes
```bash
# Rebuild only runtime stage (faster)
docker build --target runtime -t voice-speaker-diarization:latest .
```

## Production Deployment

### For AWS Lambda
1. Build the image
2. Extract model files and code
3. Package according to Lambda requirements
4. Use Lambda container image or zip deployment

### For ECS/Fargate
1. Build and push to ECR
2. Use task definition with environment variables
3. Mount S3 volumes for audio files (if needed)

## Optimizations

### Reduce Image Size
- Use `python:3.9-slim` (already used)
- Remove build tools after installation (already done)
- Use multi-stage build (already implemented)

### Speed Up Builds
- Use BuildKit: `DOCKER_BUILDKIT=1 docker build ...`
- Leverage layer caching
- Pre-download models in CI/CD


