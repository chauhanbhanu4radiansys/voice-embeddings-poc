# Voice Identification Service

Speaker diarization and embedding-based speaker recognition service using ECAPA-TDNN model and Pinecone.

## File Structure

```
voice-identification/
├── lambda/
│   ├── Dockerfile          # Container build instructions
│   ├── handler.py          # Entry point for the service
│   ├── local.py            # Local testing script
│   ├── requirements.txt    # Python dependencies
│   └── torchaudio_patch.py # Compatibility patch for SpeechBrain
├── src/
│   ├── service.py          # Core business logic
│   ├── helper.py           # File I/O, validation, notifications
│   └── notify.py           # SNS notification utilities
└── README.md               # This file
```

## How It Works

### Handler Entry Point (`handler.py`)

The handler receives job parameters and routes to the appropriate flow:

**Flow Types:**
- `flowType: "create"` - Create speaker embeddings from audio/video
- `flowType: "query"` - Query Pinecone for similar speakers

**Handler Flow:**
```
Event (JSON)
    ↓
[Validate Event] → Check required fields
    ↓
[Get File] → S3 download or local file path
    ↓
[Route by flowType]
    ├─→ create: process_voice_identification()
    └─→ query: query_speakers()
    ↓
[Notify] → SNS notification (success=True/False)
```

### Service Layer (`src/service.py`)

Contains core processing logic:

**`process_voice_identification()`** - Flow 1 (Create Embeddings):
1. Load audio/video file
2. VAD (Silero) - Detect speech segments
3. Overlap Detection (DSP) - Filter overlapped segments
4. Merge clean segments to 3-5 seconds
5. Extract embeddings (ECAPA-TDNN)
6. Cluster speakers (Spectral Clustering)
7. Quality filtering
8. Store in Pinecone
9. **Returns**: `True` if successful, `False` otherwise

**`query_speakers()`** - Flow 2 (Query):
1. Load audio snippet
2. Extract embedding (ECAPA-TDNN)
3. Query Pinecone for similar speakers
4. **Returns**: Dictionary with matches and metadata

### Helper Functions (`src/helper.py`)

- **`get_local_or_s3_file()`**: Handles S3 download or local file access
- **`save_local_or_s3_file()`**: Saves JSON results to S3 or local filesystem
- **`validate_event_data()`**: Validates required event fields
- **`notify()`**: Sends SNS notifications
- **`cleanup_tmp_directory()`**: Cleans up temporary files

## Local Testing (`local.py`)

### Setup

1. Set environment variables:
```bash
export PINECONE_API_KEY=your_pinecone_api_key
export RUNTIME_ENVIRONMENT=local  # Use local files instead of S3
```

2. Install dependencies:
```bash
cd lambda
pip install -r requirements.txt
```

3. Update test events in `local.py` with your file paths

### Running Tests

```bash
cd lambda
python local.py
```

**Test Functions:**
- `test_create_embeddings_local()` - Create embeddings with local file
- `test_create_embeddings_s3()` - Create embeddings with S3 file
- `test_query_speakers_local()` - Query with local file
- `test_query_speakers_s3()` - Query with S3 file

### Local Mode Behavior

When `RUNTIME_ENVIRONMENT=local`:
- **Input files**: Read from local filesystem (no S3 download)
- **Output files**: Save to local filesystem (no S3 upload)
- **Pinecone**: Still uses Pinecone API (requires PINECONE_API_KEY)

## Docker Usage

### Build Image

```bash
cd voice-identification
docker build -f lambda/Dockerfile -t voice-identification:latest .
```

### Run with Local Files

```bash
# Set local mode
export RUNTIME_ENVIRONMENT=local

# Run Flow 1: Create embeddings
docker run --rm \
  -e RUNTIME_ENVIRONMENT=local \
  -e PINECONE_API_KEY=your_key \
  -v /Users/bhanuchauhan/Downloads:/data \
  voice-identification:latest \
  python handler.py

# Or use local.py for testing
docker run --rm \
  -e RUNTIME_ENVIRONMENT=local \
  -e PINECONE_API_KEY=your_key \
  -v /Users/bhanuchauhan/Downloads:/data \
  voice-identification:latest \
  python local.py
```

### Event Format

**For Flow 1 (Create Embeddings):**
```json
{
  "id": "job-123",
  "bucket": "test-bucket",
  "tenant": "vfxai",
  "snsTopicArn": "arn:aws:sns:...",
  "flowType": "create",
  "inFilePath": "/data/round_table.mp4",
  "pineconeIndexName": "speakers",
  "nSpeakers": 0,
  "minSegmentDuration": 3.0,
  "maxSegmentDuration": 5.0
}
```

**For Flow 2 (Query):**
```json
{
  "id": "query-123",
  "bucket": "test-bucket",
  "tenant": "vfxai",
  "snsTopicArn": "arn:aws:sns:...",
  "flowType": "query",
  "inFilePath": "/data/billie.mp4",
  "outFilePath": "/data/query_results.json",
  "pineconeIndexName": "speakers",
  "topK": 10
}
```

## Event Parameters

### Required Fields (Both Flows)
- `id`: Unique job identifier
- `bucket`: S3 bucket name (used for S3 mode, ignored in local mode)
- `tenant`: Tenant ID
- `snsTopicArn`: SNS topic ARN for notifications
- `flowType`: `"create"` or `"query"`
- `inFilePath`: Input file path (S3 key or local path)

### Optional Fields (Create Flow)
- `pineconeIndexName`: Pinecone index name (default: `"speakers"`)
- `nSpeakers`: Number of speakers (default: `0` = auto-detect)
- `minSegmentDuration`: Minimum segment duration in seconds (default: `3.0`)
- `maxSegmentDuration`: Maximum segment duration in seconds (default: `5.0`)

### Optional Fields (Query Flow)
- `pineconeIndexName`: Pinecone index name (default: `"speakers"`)
- `topK`: Number of top results (default: `10`)
- `outFilePath`: Output file path for results JSON (optional)

## Response Format

### Create Flow (Embedding Generation)
- **Success**: `success: True` (bool) - No metadata returned
- **Failure**: `success: False` (bool) - Error message in data

### Query Flow (Similarity Search)
- **Success**: Returns dictionary with:
  ```json
  {
    "success": true,
    "matches": [
      {
        "id": "vector-id",
        "score": 0.9234,
        "metadata": {
          "speakerTag": 0,
          "audioFile": "round_table.mp4",
          "startTime": 45.2,
          "endTime": 48.7,
          ...
        }
      }
    ]
  }
  ```

## Environment Variables

- `PINECONE_API_KEY`: Required - Pinecone API key
- `RUNTIME_ENVIRONMENT`: Set to `"local"` for local file mode
- `AWS_ACCESS_KEY_ID`: Required for S3 access (if not using local mode)
- `AWS_SECRET_ACCESS_KEY`: Required for S3 access (if not using local mode)
- `AWS_REGION`: AWS region (default: us-east-1)

## Notes

- **Local Mode**: When `RUNTIME_ENVIRONMENT=local`, files are read/written from local filesystem
- **S3 Mode**: When not in local mode, files are downloaded from/uploaded to S3
- **Pinecone**: Always uses Pinecone API (requires PINECONE_API_KEY)
- **Success/Failure**: Create flow returns simple `success: True/False` (bool), no metadata
- **Query Results**: Query flow returns full results with matches and metadata

