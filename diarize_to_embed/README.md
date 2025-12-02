# Diarize to Embed

This directory contains flows for speaker diarization and embedding-based speaker recognition using ECAPA-TDNN model and Pinecone. The pipeline uses FOSS (Free and Open Source Software) DSP-based overlap detection to filter out overlapping speakers before creating embeddings.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

Or using conda:
```bash
conda run -n voice-embeds pip install -r requirements.txt
```

2. Set up environment variables:
Create a `.env` file in the project root with:
```
PINECONE_API_KEY=your_pinecone_api_key_here
```

3. Install system dependencies:
- **ffmpeg**: Required for converting `.mp4`/`.mov` files
  - macOS: `brew install ffmpeg`
  - Linux: `apt-get install ffmpeg` or `yum install ffmpeg`

## Flow Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         FLOW ARCHITECTURE                        │
└─────────────────────────────────────────────────────────────────┘

Audio File (mp3/wav/mp4/mov)
    │
    ├─→ flow_foss_overlap_detection.py ──────────────────────────┐
    │   │                                                         │
    │   ├─→ Load Audio (convert .mp4/.mov if needed)            │
    │   ├─→ VAD (Silero) → Detect Speech Segments                │
    │   ├─→ Overlap Detection (DSP) → Filter Overlapped Segments │
    │   ├─→ Merge Clean Segments → 3-5 seconds optimal          │
    │   ├─→ Extract Embeddings (ECAPA-TDNN)                      │
    │   ├─→ Cluster Speakers (Spectral Clustering)               │
    │   ├─→ Quality Filtering → Keep distinct segments           │
    │   └─→ Store Individual Segments in Pinecone               │
    │                                                             │
    │                                                             │
Audio Snippet (for query)                                        │
    │                                                             │
    └─→ flow2.py ────────────────────────────────────────────────┘
        │
        ├─→ Load Audio Snippet
        ├─→ Extract Embedding (ECAPA-TDNN)
        └─→ Query Pinecone → Get Top K Similar Speakers
            │
            └─→ Return: Similarity Scores + Metadata (speakerTag, timestamps)
```

## Flow Files

### Flow 1: FOSS Overlap Detection (`flow_foss_overlap_detection.py`)

**Purpose**: Diarize speakers from an audio/video file, detect and filter overlapping segments using DSP, and store clean individual segment embeddings in Pinecone.

**Flow Diagram**:
```
Audio/Video File
    ↓
[Load Audio] → Convert .mp4/.mov if needed → 16kHz mono
    ↓
[VAD Detection] → Silero VAD → Speech Segments
    ↓
[Overlap Detection] → DSP Analysis (spectral flatness + harmonicity + energy)
    ├─→ Clean Segments (single speaker) ✓
    └─→ Overlapped Segments (filtered out) ✗
    ↓
[Merge Clean Segments] → Combine consecutive → 3-5 seconds each
    ↓
[Extract Embeddings] → ECAPA-TDNN → 192-dim embeddings
    ↓
[Clustering] → Spectral Clustering → Speaker Labels
    ↓
[Quality Filtering] → Score segments → Keep top 75% distinct
    ↓
[Store in Pinecone] → Index: "speakers" → Individual segment embeddings
                     Metadata: {speakerTag, startTime, endTime, duration, method}
```

**Usage**:
```bash
python flow_foss_overlap_detection.py <full_path_to_audio_file> [options]
```

**Arguments**:
- `audio_path` (required): Full path to the input audio/video file
  - Supported formats: `.mp3`, `.wav`, `.flac`, `.mp4`, `.mov`
- `--n_speakers` (optional): Number of speakers to find (default: 0 = auto-detect using Silhouette Score)
- `--min_segment_duration` (optional): Minimum segment duration in seconds (default: 3.0)
- `--max_segment_duration` (optional): Maximum segment duration in seconds (default: 5.0)

**Features**:
- ✅ **FOSS Overlap Detection**: Uses DSP (spectral flatness + harmonicity + energy) - no ML models required
- ✅ **Fast Processing**: No source separation (no Demucs/Spleeter) - processes in minutes, not hours
- ✅ **Individual Segment Storage**: Stores each clean segment separately (not mean embeddings)
- ✅ **Quality Filtering**: Keeps most distinct segments per speaker
- ✅ **Auto Speaker Detection**: Uses Silhouette Score for optimal speaker count
- ✅ **Video Support**: Handles `.mp4` and `.mov` files automatically
- ✅ **UUID Vector IDs**: Each segment gets a unique UUID v4 identifier

**Example**:
```bash
# Basic usage (auto-detect speakers)
python flow_foss_overlap_detection.py /path/to/audio.wav

# With custom parameters
python flow_foss_overlap_detection.py /path/to/audio.mp4 \
    --n_speakers 3 \
    --min_segment_duration 3.0 \
    --max_segment_duration 5.0

# Using conda environment
conda run -n voice-embeds python flow_foss_overlap_detection.py /path/to/video.mp4
```

**Output**:
- Stores individual segment embeddings in Pinecone index "speakers"
- Each vector includes metadata:
  - `speakerTag`: Speaker ID (0, 1, 2, ...)
  - `audioFile`: Original filename
  - `startTime`: Start time in seconds
  - `endTime`: End time in seconds
  - `duration`: Duration in seconds
  - `segmentIndex`: Segment number for this speaker
  - `method`: "foss_overlap_detection"
  - `overlapFiltered`: True

---

### Flow 2: Query Similar Speakers (`flow2.py`)

**Purpose**: Extract embedding from an audio snippet and query Pinecone to find top K similar speakers.

**Flow Diagram**:
```
Audio Snippet
    ↓
[Load Audio] → Convert .mp4/.mov if needed → Pad if < 0.5s
    ↓
[Extract Embedding] → ECAPA-TDNN → 192-dim vector
    ↓
[Query Pinecone] → Index: "speakers" → Cosine Similarity
    ↓
[Top K Results] → Similarity Scores + Metadata
    ↓
[Display Results] → speakerTag, scores, timestamps, audioFile
```

**Usage**:
```bash
python flow2.py <full_path_to_audio_snippet> [--top_k N]
```

**Arguments**:
- `audio_path` (required): Full path to the input audio/video snippet (short clip, few seconds)
  - Supported formats: `.mp3`, `.wav`, `.flac`, `.mp4`, `.mov`
- `--top_k` (optional): Number of top results to return (default: 10)

**Example**:
```bash
# Get top 10 matches
python flow2.py /path/to/snippet.wav

# Get top 5 matches
python flow2.py /path/to/snippet.wav --top_k 5

# Query with video snippet
conda run -n voice-embeds python flow2.py /path/to/snippet.mp4 --top_k 10
```

**Output**:
```
Top 10 Similar Speakers:
============================================================

1. Vector ID: abc123-def456-...
   Similarity Score: 0.9234
   Speaker Tag: 0
   audioFile: round_table.mp4
   startTime: 45.2
   endTime: 48.7
   duration: 3.5
   segmentIndex: 5
   method: foss_overlap_detection
   overlapFiltered: True

2. Vector ID: def456-ghi789-...
   Similarity Score: 0.8912
   Speaker Tag: 0
   ...
```

---

## Complete Workflow Example

### Step 1: Store Speaker Embeddings

```bash
# Process full audio/video file and store embeddings
python flow_foss_overlap_detection.py /path/to/full_audio.mp4
```

**What happens**:
1. Loads audio/video file
2. Detects speech segments (VAD)
3. Filters out overlapped segments using DSP
4. Merges clean segments to 3-5 seconds
5. Extracts embeddings (ECAPA-TDNN)
6. Clusters speakers (Spectral Clustering)
7. Filters for quality
8. Stores individual segment embeddings in Pinecone

**Output**: Clean segment embeddings stored in Pinecone index "speakers"

### Step 2: Query for Similar Speakers

```bash
# Query with a snippet to find similar speakers
python flow2.py /path/to/snippet.wav --top_k 10
```

**What happens**:
1. Loads audio snippet
2. Extracts embedding (ECAPA-TDNN)
3. Queries Pinecone for similar embeddings
4. Returns top K matches with similarity scores

**Output**: Top 10 most similar speaker segments with similarity scores and metadata

---

## Technical Details

### Model Information
- **ECAPA-TDNN**: Speaker recognition model from SpeechBrain
- **Embedding Dimension**: 192
- **Model Location**: `pretrained_models/spkrec-ecapa-voxceleb` (auto-downloaded on first use)
- **License**: MIT (SpeechBrain)

### Overlap Detection (DSP-based)

The overlap detection uses three DSP features:

1. **Spectral Flatness**: Measures how "noisy" vs "tonal" the audio is
   - High flatness (>0.25) = noisy/overlapped speech
   - Low flatness = clean single speaker

2. **Harmonicity**: Measures how harmonic the audio is
   - Single voices are more harmonic
   - Multiple speakers interfere = lower harmonicity std (<0.01)

3. **Energy**: Measures audio energy level
   - Multiple speakers = higher energy (>0.01)

**Formula**: `is_overlapped = (flatness > 0.25) AND (hnr_std < 0.01) AND (energy > 0.01)`

This is **100% FOSS** - no ML models required, just signal processing.

### Pinecone Index
- **Index Name**: "speakers"
- **Dimension**: 192 (ECAPA-TDNN embedding size)
- **Metric**: Cosine Similarity
- **Metadata Fields**:
  - `speakerTag`: Speaker ID (integer)
  - `audioFile`: Original filename (string)
  - `startTime`: Segment start time in seconds (float)
  - `endTime`: Segment end time in seconds (float)
  - `duration`: Segment duration in seconds (float)
  - `segmentIndex`: Segment number for this speaker (integer)
  - `method`: Processing method used (string)
  - `overlapFiltered`: Whether overlap detection was applied (boolean)

### Quality Filtering
- Segments are scored based on distinctness (cosine similarity to other segments)
- Top 75% most distinct segments are kept for each speaker
- Lower similarity to other segments = more distinct = higher quality

### Segment Requirements
- **flow_foss_overlap_detection.py**: 
  - Minimum: 3 seconds (configurable)
  - Maximum: 5 seconds (configurable)
  - Merges consecutive clean VAD segments to reach optimal length
- **flow2.py**: 
  - Minimum: 0.5 seconds (pads automatically if shorter)
  - No maximum (processes entire snippet)

---

## Advantages of FOSS Overlap Detection

### vs Source Separation (Demucs/Spleeter):

| Feature | FOSS Overlap Detection | Source Separation |
|---------|----------------------|-------------------|
| **Speed** | Fast (5-10 min for 15-min audio) | Slow (30-60 min for 15-min audio) |
| **Dependencies** | Standard libraries only | Requires Demucs/Spleeter |
| **Memory** | Low | High (GPU recommended) |
| **Accuracy** | Good (filters overlaps) | Better (separates sources) |
| **Reliability** | Stable | Can hang on long files |
| **CPU Only** | ✅ Works | ❌ Needs GPU for speed |

### Why Use FOSS Overlap Detection?

1. **Fast**: Processes audio in minutes, not hours
2. **Stable**: No tensor shape issues or memory problems
3. **No GPU Required**: Works on CPU efficiently
4. **Simple**: Standard DSP, no complex ML models
5. **Good Enough**: Filters most overlapping segments effectively

---

## Notes

- Both flows use the ECAPA-TDNN model from SpeechBrain, which produces 192-dimensional embeddings
- Models are automatically downloaded to `pretrained_models/spkrec-ecapa-voxceleb` on first use
- Pinecone index "speakers" is created automatically if it doesn't exist
- Flow 1 stores **individual segment embeddings** (not mean embeddings) for better granularity
- Flow 2 can handle short audio snippets (will pad if too short)
- All flows support multiple audio formats (mp3, wav, mp4, mov, flac, etc.)
- `.mp4` and `.mov` files are automatically converted to WAV format for processing
- Overlap detection uses pure DSP - no ML models, 100% FOSS

---

## Troubleshooting

### No embeddings written to Pinecone
- Check if VAD segments are being detected (should see "VAD detected X speech segments")
- Verify overlap detection is working (should see "Clean segments" and "Overlapped segments" counts)
- Check if segments meet minimum length requirements after merging
- Verify Pinecone API key is set in `.env` file
- Ensure Pinecone index exists or can be created

### All segments filtered as overlapped
- Audio may have heavy overlapping speakers throughout
- Try adjusting overlap detection thresholds in `is_overlapped()` function
- Check audio quality (noise, echo, etc.)

### Low similarity scores in Flow 2
- Ensure the snippet contains clear speech from one speaker
- Verify embeddings were stored correctly in Flow 1
- Check that the same ECAPA-TDNN model is used in both flows
- Try longer snippets (3-5 seconds work best)

### Audio format issues
- `.mp4` and `.mov` files are automatically converted using ffmpeg
- Ensure `ffmpeg` is installed: `brew install ffmpeg` (macOS) or `apt-get install ffmpeg` (Linux)
- Other formats (mp3, wav, flac) are handled by librosa
- Check file is not corrupted

### Model download issues
- First run downloads models from HuggingFace (requires internet)
- Models are cached in `pretrained_models/` directory
- Check internet connection and HuggingFace access

---

## File Structure

```
diarize_to_embed/
├── flow_foss_overlap_detection.py  # Main flow: Create embeddings with overlap detection
├── flow2.py                        # Query flow: Find similar speakers
├── requirements.txt                # Python dependencies
├── README.md                      # This file
└── pretrained_models/             # Auto-downloaded models
    └── spkrec-ecapa-voxceleb/     # ECAPA-TDNN model files
```
