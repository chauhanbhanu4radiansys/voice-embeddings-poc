# Docker Usage Guide

This guide explains how to build and run the voice embeddings application using Docker.

## Prerequisites

- Docker installed and running
- Docker Compose (optional, for easier management)

## Building the Docker Image

### Basic Build

```bash
cd diarize_to_embed
docker build -t voice-embeddings:latest .
```

### Build with Cache

```bash
docker build --cache-from voice-embeddings:latest -t voice-embeddings:latest .
```

## Running the Container

### Flow 1: Create Embeddings (flow_foss_overlap_detection.py)

```bash
# Mount audio file and .env file
docker run --rm \
  -v /path/to/audio:/data \
  -v /path/to/.env:/app/.env \
  voice-embeddings:latest \
  python flow_foss_overlap_detection.py /data/audio.mp4
```

### Flow 2: Query Similar Speakers (flow2.py)

```bash
# Mount audio snippet and .env file
docker run --rm \
  -v /path/to/snippet:/data \
  -v /path/to/.env:/app/.env \
  voice-embeddings:latest \
  python flow2.py /data/snippet.wav --top_k 10
```

## Environment Variables

The container needs access to your `.env` file containing the Pinecone API key:

```bash
PINECONE_API_KEY=your_pinecone_api_key_here
```

**Important**: Mount the `.env` file as a volume when running the container.

## Volume Mounts

- **Audio files**: Mount the directory containing your audio/video files
- **.env file**: Mount your `.env` file to `/app/.env` in the container

## Examples

### Process a video file

```bash
docker run --rm \
  -v $(pwd):/data \
  -v $(pwd)/../.env:/app/.env \
  voice-embeddings:latest \
  python flow_foss_overlap_detection.py /data/round_table.mp4
```

### Query with a snippet

```bash
docker run --rm \
  -v $(pwd):/data \
  -v $(pwd)/../.env:/app/.env \
  voice-embeddings:latest \
  python flow2.py /data/snippet.wav --top_k 5
```

### With custom parameters

```bash
docker run --rm \
  -v $(pwd):/data \
  -v $(pwd)/../.env:/app/.env \
  voice-embeddings:latest \
  python flow_foss_overlap_detection.py /data/audio.mp4 \
    --n_speakers 3 \
    --min_segment_duration 3.0 \
    --max_segment_duration 5.0
```

## Docker Compose (Optional)

Create a `docker-compose.yml` file:

```yaml
version: '3.8'

services:
  voice-embeddings:
    build: .
    image: voice-embeddings:latest
    volumes:
      - ./:/data
      - ../.env:/app/.env
    command: python flow_foss_overlap_detection.py /data/audio.mp4
```

Then run:

```bash
docker-compose run --rm voice-embeddings python flow_foss_overlap_detection.py /data/audio.mp4
```

## Image Size

The Docker image includes:
- Python 3.12
- All Python dependencies (~2-3 GB)
- ECAPA-TDNN model files (~500 MB)
- ffmpeg for video conversion

Total image size: ~3-4 GB

## Troubleshooting

### Model download fails

If the model download fails during build, check:
- Internet connection
- HuggingFace Hub access
- Try rebuilding: `docker build --no-cache -t voice-embeddings:latest .`

### ffmpeg not found

The Dockerfile installs ffmpeg automatically. If you see errors, ensure the build completed successfully.

### Permission errors

If you encounter permission errors with mounted volumes:
```bash
# On Linux/Mac, ensure Docker has access to the mounted directory
chmod -R 755 /path/to/directory
```

### Environment variables not loading

Ensure the `.env` file is mounted correctly:
```bash
-v /absolute/path/to/.env:/app/.env
```

## Multi-stage Build Benefits

The Dockerfile uses a multi-stage build:
1. **Stage 1 (model-downloader)**: Downloads model weights from HuggingFace
2. **Stage 2 (runtime)**: Creates final image with dependencies and models

This approach:
- Separates build-time and runtime dependencies
- Keeps final image smaller
- Ensures models are downloaded during build (not runtime)

## Production Considerations

For production use:
1. Use specific version tags instead of `latest`
2. Set up proper secret management for API keys
3. Consider using Docker secrets or environment variables instead of mounting `.env`
4. Add health checks if running as a service
5. Consider using a smaller base image (e.g., `python:3.12-alpine`) if size is critical

