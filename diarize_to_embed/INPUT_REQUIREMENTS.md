# Input Requirements for Flow Files

## Overview

This document explains what inputs each flow file needs to function properly.

---

## `flow_foss_overlap_detection.py` - Create Embeddings

**Purpose**: Diarize speakers, detect overlapping segments, and store clean segment embeddings in Pinecone.

### Required Inputs:

#### 1. **Command Line Arguments**

```bash
python flow_foss_overlap_detection.py <audio_path> [options]
```

**Required:**
- `audio_path` (positional argument): Full path to the input audio/video file
  - Supported formats: `.mp3`, `.wav`, `.flac`, `.mp4`, `.mov`
  - Example: `/Users/bhanuchauhan/Downloads/audio.mp3`

**Optional:**
- `--n_speakers` (int, default: 0): Number of speakers to find
  - `0` = auto-detect using Silhouette Score
  - Example: `--n_speakers 3` to force 3 speakers
- `--min_segment_duration` (float, default: 3.0): Minimum segment duration in seconds
  - Segments shorter than this won't be used for embeddings
  - Example: `--min_segment_duration 2.5`
- `--max_segment_duration` (float, default: 5.0): Maximum segment duration in seconds
  - Prevents segments from getting too long (avoids mixing speakers)
  - Example: `--max_segment_duration 6.0`

#### 2. **Environment Variables**

**Required:**
- `PINECONE_API_KEY`: Your Pinecone API key
  - Set in `.env` file in project root:
    ```
    PINECONE_API_KEY=your_api_key_here
    ```

#### 3. **System Dependencies**

**Required:**
- `ffmpeg`: For converting `.mp4`/`.mov` files to WAV
  - Install: `brew install ffmpeg` (macOS) or `apt-get install ffmpeg` (Linux)

**Python Dependencies** (from `requirements.txt`):
- `torch`, `torchaudio`
- `librosa`
- `speechbrain`
- `pinecone`
- `scikit-learn`
- `scipy`
- `python-dotenv`
- `tqdm`
- `numpy`
- `soundfile`

#### 4. **Model Files** (Auto-downloaded)

- **Silero VAD**: Auto-downloaded from `snakers4/silero-vad` (first run)
- **ECAPA-TDNN**: Auto-downloaded from `speechbrain/spkrec-ecapa-voxceleb` (first run)
  - Saved to: `pretrained_models/spkrec-ecapa-voxceleb/`

### Example Usage:

```bash
# Basic usage (auto-detect speakers)
conda run -n voice-embeds python flow_foss_overlap_detection.py /path/to/audio.mp4

# With custom parameters
conda run -n voice-embeds python flow_foss_overlap_detection.py /path/to/audio.mp4 \
    --n_speakers 3 \
    --min_segment_duration 3.0 \
    --max_segment_duration 5.0

# Process video file
conda run -n voice-embeds python flow_foss_overlap_detection.py /Users/bhanuchauhan/Downloads/round_table.mp4
```

### What It Does:

1. **Loads audio** (converts video if needed)
2. **Runs VAD** (Silero) to detect speech segments
3. **Detects overlaps** using DSP (spectral flatness + harmonicity + energy)
4. **Filters out** overlapped segments
5. **Merges clean segments** to 3-5 seconds
6. **Extracts embeddings** (ECAPA-TDNN) from clean segments only
7. **Clusters speakers** (Spectral Clustering)
8. **Stores embeddings** in Pinecone index "speakers"

### Output:

- **Pinecone Index**: `speakers`
- **Vectors**: Individual segment embeddings with metadata:
  - `speakerTag`: Speaker ID (0, 1, 2, ...)
  - `audioFile`: Original filename
  - `startTime`: Start time in seconds
  - `endTime`: End time in seconds
  - `duration`: Duration in seconds
  - `segmentIndex`: Segment number for this speaker
  - `method`: "foss_overlap_detection"
  - `overlapFiltered`: True

---

## `flow2.py` - Query/Retrieve Results

**Purpose**: Take an audio snippet, extract its embedding, and query Pinecone to find similar speakers.

### Required Inputs:

#### 1. **Command Line Arguments**

```bash
python flow2.py <audio_path> [options]
```

**Required:**
- `audio_path` (positional argument): Full path to the input audio/video snippet
  - Supported formats: `.mp3`, `.wav`, `.flac`, `.mp4`, `.mov`
  - This should be a **short snippet** (few seconds) of audio to query
  - Example: `/Users/bhanuchauhan/Downloads/snippet.wav`

**Optional:**
- `--top_k` (int, default: 10): Number of top similar results to return
  - Example: `--top_k 5` to get top 5 matches

#### 2. **Environment Variables**

**Required:**
- `PINECONE_API_KEY`: Your Pinecone API key
  - Set in `.env` file in project root:
    ```
    PINECONE_API_KEY=your_api_key_here
    ```

#### 3. **System Dependencies**

**Required:**
- `ffmpeg`: For converting `.mp4`/`.mov` files to WAV
  - Install: `brew install ffmpeg` (macOS) or `apt-get install ffmpeg` (Linux)

**Python Dependencies** (from `requirements.txt`):
- `torch`, `torchaudio`
- `librosa`
- `speechbrain`
- `pinecone`
- `python-dotenv`
- `numpy`
- `soundfile`

#### 4. **Model Files** (Auto-downloaded)

- **ECAPA-TDNN**: Auto-downloaded from `speechbrain/spkrec-ecapa-voxceleb` (first run)
  - Saved to: `pretrained_models/spkrec-ecapa-voxceleb/`

#### 5. **Pinecone Index** (Must Exist)

**Required:**
- Pinecone index named `"speakers"` must already exist
- Must contain embeddings created by `flow_foss_overlap_detection.py` (or other flow files)
- Index dimension must match ECAPA-TDNN embedding dimension (192)

### Example Usage:

```bash
# Basic usage (get top 10 matches)
conda run -n voice-embeds python flow2.py /path/to/snippet.wav

# Get top 5 matches
conda run -n voice-embeds python flow2.py /path/to/snippet.wav --top_k 5

# Query with video snippet
conda run -n voice-embeds python flow2.py /Users/bhanuchauhan/Downloads/snippet.mp4 --top_k 10
```

### What It Does:

1. **Loads audio snippet** (converts video if needed)
2. **Pads if too short** (minimum 0.5 seconds)
3. **Extracts embedding** (ECAPA-TDNN)
4. **Queries Pinecone** index "speakers" for similar embeddings
5. **Returns top K results** with similarity scores and metadata

### Output:

**Console Output:**
```
Top 10 Similar Speakers:
============================================================

1. Vector ID: abc123...
   Similarity Score: 0.9234
   Speaker Tag: 0
   audioFile: round_table.mp4
   startTime: 45.2
   endTime: 48.7
   duration: 3.5
   ...

2. Vector ID: def456...
   Similarity Score: 0.8912
   Speaker Tag: 1
   ...
```

**Returns:**
- List of similar speaker segments
- Each with:
  - Vector ID
  - Similarity score (0-1, higher = more similar)
  - Speaker tag
  - Timestamps (startTime, endTime)
  - Other metadata

---

## Complete Workflow Example

### Step 1: Create Embeddings (Store in Pinecone)

```bash
# Process full audio/video file
conda run -n voice-embeds python flow_foss_overlap_detection.py \
    /Users/bhanuchauhan/Downloads/round_table.mp4 \
    --n_speakers 0 \
    --min_segment_duration 3.0 \
    --max_segment_duration 5.0
```

**What happens:**
- Processes entire video
- Detects speakers
- Filters overlapped segments
- Stores clean segment embeddings in Pinecone

### Step 2: Query Similar Speakers

```bash
# Query with a short audio snippet
conda run -n voice-embeds python flow2.py \
    /Users/bhanuchauhan/Downloads/snippet.wav \
    --top_k 10
```

**What happens:**
- Takes short snippet (few seconds)
- Extracts embedding
- Finds top 10 most similar segments from Pinecone
- Shows results with similarity scores

---

## Key Differences

| Aspect | `flow_foss_overlap_detection.py` | `flow2.py` |
|--------|----------------------------------|------------|
| **Purpose** | Create & store embeddings | Query & retrieve results |
| **Input** | Full audio/video file | Short audio snippet |
| **Output** | Stores in Pinecone | Reads from Pinecone |
| **Pinecone** | Creates/updates index | Queries existing index |
| **Processing** | VAD + Overlap detection + Clustering | Simple embedding extraction |
| **Time** | 5-10 minutes (for 15-min audio) | < 1 minute |

---

## Troubleshooting

### `flow_foss_overlap_detection.py` Issues:

**Error: "No speech detected"**
- Audio file may be silent or too quiet
- Check audio file has actual speech

**Error: "No clean segments found"**
- All segments detected as overlapped
- Try adjusting overlap detection thresholds in code
- Or use `flow_segment_embeddings.py` (no overlap filtering)

**Error: "Pinecone API key not found"**
- Create `.env` file with `PINECONE_API_KEY=your_key`

### `flow2.py` Issues:

**Error: "Index 'speakers' not found"**
- Run `flow_foss_overlap_detection.py` first to create embeddings
- Or ensure index exists in your Pinecone account

**Error: "No matches found"**
- Index may be empty
- Run `flow_foss_overlap_detection.py` to populate index
- Check audio snippet quality (should have clear speech)

**Error: "Audio is too short"**
- Snippet should be at least 0.5 seconds
- Script will pad automatically, but longer snippets work better

---

## Summary

### To Create Embeddings:
```bash
flow_foss_overlap_detection.py <full_audio_file> [--n_speakers N] [--min_segment_duration X] [--max_segment_duration Y]
```

### To Query Results:
```bash
flow2.py <audio_snippet> [--top_k N]
```

Both require:
- `.env` file with `PINECONE_API_KEY`
- `ffmpeg` installed
- Python dependencies from `requirements.txt`
- Models auto-download on first run

