# Diarize to Embed

This directory contains multiple flows for speaker diarization and embedding-based speaker recognition using ECAPA-TDNN model and Pinecone.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set up environment variables:
Create a `.env` file in the project root with:
```
PINECONE_API_KEY=your_pinecone_api_key_here
```

## Flow Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         FLOW ARCHITECTURE                        │
└─────────────────────────────────────────────────────────────────┘

Audio File (mp3/wav/mov)
    │
    ├─→ flow1.py ────────────────────────────────────────────────┐
    │   │                                                         │
    │   ├─→ Load Audio (convert .mov if needed)                  │
    │   ├─→ VAD (Silero) → Detect Speech Segments                │
    │   ├─→ Merge Segments → Ensure 8s minimum                   │
    │   ├─→ Extract Embeddings (ECAPA-TDNN)                     │
    │   ├─→ Cluster Speakers (Spectral Clustering)               │
    │   ├─→ Quality Filtering → Keep distinct segments           │
    │   ├─→ Compute Mean Embeddings per Speaker                 │
    │   └─→ Store in Pinecone (index: "speakers")               │
    │                                                             │
    ├─→ flow1_silhouette.py ────────────────────────────────────┤
    │   │                                                         │
    │   ├─→ [Same as flow1.py]                                  │
    │   └─→ Uses Silhouette Score for speaker estimation        │
    │                                                             │
    ├─→ flow3_no_limit.py ─────────────────────────────────────┤
    │   │                                                         │
    │   ├─→ [Similar to flow1.py]                               │
    │   └─→ No 8-second minimum requirement                     │
    │                                                             │
    └─→ flow4_transcribe_ner.py ───────────────────────────────┤
        │                                                         │
        ├─→ [Same diarization as flow1.py]                     │
        ├─→ Transcribe Audio (Whisper)                           │
        ├─→ Extract Named Entities (spaCy)                       │
        └─→ Store embeddings + transcripts + NER in Pinecone    │
                                                                 │
                                                                 │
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

### Flow 1: Diarize and Store Embeddings (`flow1.py`)

**Purpose**: Diarize speakers from an audio file and store their embeddings in Pinecone with quality filtering.

**Flow Diagram**:
```
Audio File
    ↓
[Load Audio] → Convert .mov if needed
    ↓
[VAD Detection] → Silero VAD → Speech Segments
    ↓
[Merge Segments] → Combine consecutive segments → ≥8 seconds each
    ↓
[Extract Embeddings] → ECAPA-TDNN → 192-dim embeddings
    ↓
[Clustering] → Spectral Clustering → Speaker Labels
    ↓
[Quality Filtering] → Score segments → Keep top 75% distinct
    ↓
[Mean Embeddings] → Average per speaker
    ↓
[Store in Pinecone] → Index: "speakers" → Metadata: {speakerTag, startTime, endTime, segments}
```

**Usage**:
```bash
python flow1.py <full_path_to_audio_file> [--n_speakers N]
```

**Arguments**:
- `audio_path` (required): Full path to the input audio file (supports mp3, wav, mov, etc.)
- `--n_speakers` (optional): Number of speakers to find (default: 0 = auto-detect)

**Features**:
- ✅ Merges consecutive VAD segments to reach 8-second minimum
- ✅ Quality-based filtering (keeps most distinct segments)
- ✅ Auto-detects number of speakers using Eigengap Analysis
- ✅ Stores timestamps in metadata for verification
- ✅ Handles .mov files (converts to WAV automatically)

**Example**:
```bash
python flow1.py /path/to/audio.wav
python flow1.py /path/to/audio.mov --n_speakers 3
```

---

### Flow 1 Silhouette (`flow1_silhouette.py`)

**Purpose**: Same as flow1.py but uses Silhouette Score for optimal speaker count estimation.

**Flow Diagram**:
```
Audio File
    ↓
[Same as flow1.py]
    ↓
[Speaker Estimation] → Silhouette Score → Optimal K
    ↓
[Clustering] → Spectral Clustering with optimal K
    ↓
[Same as flow1.py]
```

**Usage**:
```bash
python flow1_silhouette.py <full_path_to_audio_file> [--n_speakers N]
```

**When to use**: When you want more accurate speaker count estimation using silhouette analysis.

---

### Flow 3: No Limit (`flow3_no_limit.py`)

**Purpose**: Diarization without the 8-second minimum segment requirement.

**Flow Diagram**:
```
Audio File
    ↓
[Same as flow1.py]
    ↓
[Extract Embeddings] → All VAD segments (no merging)
    ↓
[Clustering] → Spectral Clustering
    ↓
[Same as flow1.py]
```

**Usage**:
```bash
python flow3_no_limit.py <full_path_to_audio_file> [--n_speakers N]
```

**When to use**: When you have short audio clips or want to process all detected segments without merging.

---

### Flow 4: Transcribe + NER (`flow4_transcribe_ner.py`)

**Purpose**: Diarize speakers, transcribe audio, extract named entities, and store everything in Pinecone.

**Flow Diagram**:
```
Audio File
    ↓
[Diarization] → Same as flow1.py
    ↓
[Transcription] → Whisper → Text per speaker segment
    ↓
[NER Extraction] → spaCy → Named Entities (persons, orgs, locations)
    ↓
[Store in Pinecone] → Embeddings + Transcripts + NER + Metadata
```

**Usage**:
```bash
python flow4_transcribe_ner.py <full_path_to_audio_file> [--n_speakers N] [--model_size SIZE]
```

**Arguments**:
- `audio_path` (required): Full path to the input audio file
- `--n_speakers` (optional): Number of speakers to find (default: 0 = auto-detect)
- `--model_size` (optional): Whisper model size - tiny, base, small, medium, large (default: base)

**Example**:
```bash
python flow4_transcribe_ner.py /path/to/audio.wav
python flow4_transcribe_ner.py /path/to/audio.wav --model_size large
```

---

### Flow 2: Query Similar Speakers (`flow2.py`)

**Purpose**: Extract embedding from an audio snippet and query Pinecone to find top K similar speakers.

**Flow Diagram**:
```
Audio Snippet
    ↓
[Load Audio] → Pad if < 0.5s
    ↓
[Extract Embedding] → ECAPA-TDNN → 192-dim vector
    ↓
[Query Pinecone] → Index: "speakers" → Cosine Similarity
    ↓
[Top K Results] → Similarity Scores + Metadata
    ↓
[Display Results] → speakerTag, scores, timestamps
```

**Usage**:
```bash
python flow2.py <full_path_to_audio_file> [--top_k N]
```

**Arguments**:
- `audio_path` (required): Full path to the input audio file (snippet)
- `--top_k` (optional): Number of top results to return (default: 10)

**Example**:
```bash
python flow2.py /path/to/snippet.wav
python flow2.py /path/to/snippet.wav --top_k 5
```

**Output**:
```
Top 10 Similar Speakers:
============================================================

1. Vector ID: speaker_0_audio.wav
   Similarity Score: 0.9234
   Speaker Tag: 0
   startTime: 5.23
   endTime: 125.67
   segmentCount: 8
   segments: 5.23-18.45,25.12-42.89,...
```

---

## Complete Workflow Example

### Step 1: Store Speaker Embeddings
```bash
# Process full audio and store embeddings
python flow1.py /path/to/full_audio.wav
```

**Output**: Speaker embeddings stored in Pinecone index "speakers"

### Step 2: Query for Similar Speakers
```bash
# Query with a snippet to find similar speakers
python flow2.py /path/to/snippet.wav --top_k 10
```

**Output**: Top 10 most similar speakers with similarity scores and metadata

---

## Technical Details

### Model Information
- **ECAPA-TDNN**: Speaker recognition model from SpeechBrain
- **Embedding Dimension**: 192
- **Model Location**: `pretrained_models/spkrec-ecapa-voxceleb` (auto-downloaded)

### Pinecone Index
- **Index Name**: "speakers"
- **Dimension**: 192
- **Metric**: Cosine Similarity
- **Metadata Fields**:
  - `speakerTag`: Speaker ID (integer)
  - `startTime`: Earliest segment start time (float)
  - `endTime`: Latest segment end time (float)
  - `segmentCount`: Number of segments used (integer)
  - `segments`: Comma-separated timestamp ranges (string)

### Quality Filtering
- Segments are scored based on distinctness (cosine similarity to other segments)
- Top 75% most distinct segments are kept for each speaker
- Mean embedding computed from filtered segments

### Segment Requirements
- **flow1.py**: Minimum 8 seconds (merges consecutive VAD segments)
- **flow3_no_limit.py**: No minimum (processes all VAD segments)
- **flow2.py**: Minimum 0.5 seconds (pads if shorter)

---

## Notes

- Both flows use the ECAPA-TDNN model from SpeechBrain, which produces 192-dimensional embeddings
- The model is automatically downloaded to `pretrained_models/spkrec-ecapa-voxceleb` on first use
- Pinecone index "speakers" is created automatically if it doesn't exist
- Flow 1 stores mean embeddings per speaker (averaged across high-quality segments)
- Flow 2 can handle short audio snippets (will pad if too short)
- All flows support multiple audio formats (mp3, wav, mov, flac, etc.)
- .mov files are automatically converted to WAV format for processing

---

## Troubleshooting

### No embeddings written to Pinecone
- Check if VAD segments are being merged properly (should see "Created X merged segments")
- Verify Pinecone API key is set in `.env` file
- Check that segments meet minimum length requirements

### Low similarity scores in Flow 2
- Ensure the snippet contains clear speech from one speaker
- Verify embeddings were stored correctly in Flow 1
- Check that the same ECAPA-TDNN model is used in both flows

### Audio format issues
- .mov files are automatically converted
- Other formats (mp3, wav, flac) are handled by librosa
- Ensure ffmpeg is installed for .mov conversion
