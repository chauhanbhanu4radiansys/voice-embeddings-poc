# Testing Voice Identification Docker Container

This guide explains how to test the Voice Identification Docker container from the root of the repository.

## Quick Start

### Option 1: Python Script (Recommended)

```bash
# From repo root
python test_voice_identification_docker.py
```

### Option 2: Bash Script

```bash
# From repo root
./test_voice_identification_docker.sh
```

## Prerequisites

1. **Docker installed and running**
   ```bash
   docker info  # Should work without errors
   ```

2. **PINECONE_API_KEY set**
   ```bash
   export PINECONE_API_KEY=your_key
   ```
   Or add to `.env` file in repo root:
   ```
   PINECONE_API_KEY=your_key
   ```

3. **Test files in Downloads directory**
   - `/Users/bhanuchauhan/Downloads/round_table.mp4` (for Flow 1)
   - `/Users/bhanuchauhan/Downloads/billie.mp4` (for Flow 2)

## What the Test Scripts Do

1. **Build Docker Image**
   - Builds `voice-identification:latest` from `voice-identification/lambda/Dockerfile`
   - Downloads ECAPA-TDNN model weights
   - Installs all dependencies

2. **Test Flow 1: Create Embeddings**
   - Processes `round_table.mp4` from Downloads
   - Creates speaker embeddings
   - Stores in Pinecone
   - Returns `success: True` if successful

3. **Test Flow 2: Query Speakers**
   - Queries with `billie.mp4` from Downloads
   - Finds similar speakers in Pinecone
   - Saves results to `/tmp/voice-identification-test/query_results.json`

## Customizing Test Files

Edit the test scripts to change file paths:

**Python script (`test_voice_identification_docker.py`):**
```python
TEST_AUDIO_FILE = DOWNLOADS_DIR / "your_audio.mp4"
TEST_QUERY_FILE = DOWNLOADS_DIR / "your_query.mp4"
```

**Bash script (`test_voice_identification_docker.sh`):**
```bash
TEST_AUDIO_FILE="$DOWNLOADS_DIR/your_audio.mp4"
TEST_QUERY_FILE="$DOWNLOADS_DIR/your_query.mp4"
```

## Manual Docker Commands

If you prefer to run manually:

### Build Image

```bash
cd voice-identification
docker build -f lambda/Dockerfile -t voice-identification:latest .
```

### Run Flow 1: Create Embeddings

```bash
docker run --rm \
  -e RUNTIME_ENVIRONMENT=local \
  -e PINECONE_API_KEY=your_key \
  -v $HOME/Downloads:/data \
  voice-identification:latest \
  python -c "
import json
import sys
sys.path.insert(0, '/app')
from handler import handler

event = {
    'id': 'test-001',
    'bucket': 'test',
    'tenant': 'vfxai',
    'snsTopicArn': 'arn:aws:sns:...',
    'flowType': 'create',
    'inFilePath': '/data/round_table.mp4',
    'pineconeIndexName': 'speakers'
}
handler(event, None)
"
```

### Run Flow 2: Query Speakers

```bash
docker run --rm \
  -e RUNTIME_ENVIRONMENT=local \
  -e PINECONE_API_KEY=your_key \
  -v $HOME/Downloads:/data \
  -v /tmp/output:/tmp/output \
  voice-identification:latest \
  python -c "
import json
import sys
sys.path.insert(0, '/app')
from handler import handler

event = {
    'id': 'query-001',
    'bucket': 'test',
    'tenant': 'vfxai',
    'snsTopicArn': 'arn:aws:sns:...',
    'flowType': 'query',
    'inFilePath': '/data/billie.mp4',
    'outFilePath': '/tmp/output/results.json',
    'topK': 10
}
handler(event, None)
"
```

## Output Locations

- **Flow 1**: No file output (embeddings stored in Pinecone)
- **Flow 2**: Results saved to `/tmp/voice-identification-test/query_results.json`

## Troubleshooting

### Docker build fails
- Check internet connection (needs to download models)
- Ensure Docker has enough disk space (~4-5 GB)

### PINECONE_API_KEY not found
- Set environment variable: `export PINECONE_API_KEY=your_key`
- Or create `.env` file in repo root

### Test files not found
- Update file paths in test scripts
- Or copy your test files to `~/Downloads/`

### Container can't access files
- Ensure files exist at specified paths
- Check volume mount paths are correct
- Verify `RUNTIME_ENVIRONMENT=local` is set

