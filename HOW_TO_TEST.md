# How to Test Voice Identification Docker Container

## Quick Start

```bash
# From voice-identification directory
cd voice-identification
python test_docker.py
```

That's it! The script will:
1. Build the Docker image
2. Test Flow 1 (Create embeddings)
3. Test Flow 2 (Query speakers)

## Prerequisites

### 1. Set PINECONE_API_KEY

**Option A: Environment variable**
```bash
export PINECONE_API_KEY=your_key_here
```

**Option B: .env file (in repo root)**
```bash
echo "PINECONE_API_KEY=your_key_here" >> .env
```

### 2. Prepare Test Files

Place your test files in `~/Downloads/` directory:

- **Flow 1 (Create embeddings)**: `~/Downloads/round_table.mp4`
- **Flow 2 (Query speakers)**: `~/Downloads/billie.mp4`

**OR** update the file paths in `test_docker.py`:

```python
# Line 32-33
TEST_AUDIO_FILE = Path("/path/to/your/audio.mp4")  # For Flow 1
TEST_QUERY_FILE = Path("/path/to/your/query.mp4")  # For Flow 2
```

### 3. Ensure Docker is Running

```bash
docker info  # Should work without errors
```

## What Each Flow Does

### Flow 1: Create Embeddings
- Takes an audio/video file (`round_table.mp4`)
- Detects speakers and creates embeddings
- Stores embeddings in Pinecone index "speakers"
- Returns `{"success": true}` if successful

### Flow 2: Query Speakers
- Takes an audio/video file (`billie.mp4`)
- Creates an embedding for the query audio
- Searches Pinecone for top 10 similar speakers
- Saves results to `/tmp/voice-identification-test/query_results.json`

## Expected Output

```
==============================================================
              Voice Identification Docker Test
==============================================================

✓ PINECONE_API_KEY found
✓ Docker is running

[1/3] Building Docker image...
   Image: voice-identification:latest
   Dockerfile: .../voice-identification/lambda/Dockerfile

✓ Image built successfully

[2/3] Testing Flow 1: Create Embeddings
   Input file: /Users/.../Downloads/round_table.mp4
   Running container...

✅ Flow 1 completed successfully!
Result: {'success': True}
✓ Flow 1 test passed

[3/3] Testing Flow 2: Query Similar Speakers
   Query file: /Users/.../Downloads/billie.mp4
   Running container...

✅ Flow 2 completed successfully!
✓ Flow 2 test passed

Query Results:
{
  "matches": [
    {
      "id": "...",
      "score": 0.85,
      "metadata": {...}
    },
    ...
  ]
}

==============================================================
                        Test Summary
==============================================================
Flow 1 (Create Embeddings): ✓ PASSED
Flow 2 (Query Speakers):    ✓ PASSED

Output files: /tmp/voice-identification-test
```

## Troubleshooting

### "PINECONE_API_KEY not found"
- Set the environment variable or add to `.env` file (see Prerequisites)

### "Test file not found"
- Check file paths exist
- Update `TEST_AUDIO_FILE` and `TEST_QUERY_FILE` in the script

### "Docker is not running"
- Start Docker Desktop
- Wait for it to fully start, then try again

### "Docker build failed"
- Check internet connection (needs to download models)
- Ensure Docker has enough disk space (~4-5 GB)

### Container can't access files
- Ensure files exist at the specified paths
- Check that `RUNTIME_ENVIRONMENT=local` is set (script handles this)

## Manual Testing (Alternative)

If you prefer to run manually:

### Build Image
```bash
cd voice-identification
docker build -f lambda/Dockerfile -t voice-identification:latest .
```

**Note:** The build context must be the `voice-identification` directory (not repo root) so that `requirements.txt` and other files are found correctly.

### Run Flow 1
```bash
docker run --rm \
  -e RUNTIME_ENVIRONMENT=local \
  -e PINECONE_API_KEY=your_key \
  -v $HOME/Downloads:/data \
  voice-identification:latest \
  python -c "import sys; sys.path.insert(0, '/app'); import torchaudio_patch; from handler import handler; handler({'id': 'test', 'bucket': 'test', 'tenant': 'vfxai', 'snsTopicArn': 'arn:aws:sns:...', 'flowType': 'create', 'inFilePath': '/data/round_table.mp4', 'pineconeIndexName': 'speakers', 'nSpeakers': 0, 'minSegmentDuration': 3.0, 'maxSegmentDuration': 5.0}, None)"
```

### Run Flow 2
```bash
docker run --rm \
  -e RUNTIME_ENVIRONMENT=local \
  -e PINECONE_API_KEY=your_key \
  -v $HOME/Downloads:/data \
  -v /tmp/output:/tmp/output \
  voice-identification:latest \
  python -c "import sys; sys.path.insert(0, '/app'); import torchaudio_patch; from handler import handler; handler({'id': 'test', 'bucket': 'test', 'tenant': 'vfxai', 'snsTopicArn': 'arn:aws:sns:...', 'flowType': 'query', 'inFilePath': '/data/billie.mp4', 'outFilePath': '/tmp/output/results.json', 'pineconeIndexName': 'speakers', 'topK': 10}, None)"
```

