# Diarize to Embed

This directory contains two flows for speaker diarization and embedding-based speaker recognition using ECAPA-TDNN model and Pinecone.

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

## Flow 1: Diarize and Store Embeddings

**Purpose**: Diarize speakers from an audio file and store their embeddings in Pinecone.

**Usage**:
```bash
python flow1.py <full_path_to_audio_file> [--n_speakers N]
```

**Arguments**:
- `audio_path` (required): Full path to the input audio file
- `--n_speakers` (optional): Number of speakers to find (default: 0 = auto-detect)

**What it does**:
1. Loads audio file
2. Runs VAD (Voice Activity Detection) using Silero VAD
3. Extracts embeddings for each speech segment using ECAPA-TDNN model
4. Clusters segments into speakers using Spectral Clustering
5. Computes mean embedding for each speaker
6. Stores embeddings in Pinecone index "speakers" with metadata `{speakerTag: speaker_id}`

**Example**:
```bash
python flow1.py /path/to/audio.wav
python flow1.py /path/to/audio.wav --n_speakers 3
```

## Flow 2: Query Similar Speakers

**Purpose**: Extract embedding from an audio snippet and query Pinecone to find top 10 similar speakers.

**Usage**:
```bash
python flow2.py <full_path_to_audio_file> [--top_k N]
```

**Arguments**:
- `audio_path` (required): Full path to the input audio file (snippet)
- `--top_k` (optional): Number of top results to return (default: 10)

**What it does**:
1. Loads audio snippet
2. Extracts embedding using ECAPA-TDNN model
3. Queries Pinecone index "speakers" for similar embeddings
4. Returns top K results with similarity scores and metadata

**Example**:
```bash
python flow2.py /path/to/snippet.wav
python flow2.py /path/to/snippet.wav --top_k 5
```

## Notes

- Both flows use the ECAPA-TDNN model from SpeechBrain, which produces 192-dimensional embeddings
- The model is automatically downloaded to `pretrained_models/spkrec-ecapa-voxceleb` on first use
- Pinecone index "speakers" is created automatically if it doesn't exist
- Flow 1 stores mean embeddings per speaker (averaged across all segments for that speaker)
- Flow 2 can handle short audio snippets (will pad if too short)



