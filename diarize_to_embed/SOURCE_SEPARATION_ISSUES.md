# Source Separation Issues and Analysis

## What We're Doing

### Goal
Improve speaker diarization accuracy by handling **overlapping speakers** in audio/video files. When multiple people talk simultaneously, their voices get mixed together, making it difficult to accurately identify "who spoke when."

### Approach: Source Separation Before Diarization

We're using **Demucs** (a deep learning model) to separate audio into different components:
- **Vocals** (human voices)
- **Drums**
- **Bass**
- **Other** (background music, noise, etc.)

The idea is:
1. **Separate** the audio → Extract clean vocals track
2. **Diarize** the vocals → Identify speakers from clean vocals (less overlap)
3. **Store embeddings** → Save speaker embeddings in Pinecone

```
Original Audio (mixed speakers + background)
    ↓
[Demucs Source Separation]
    ├─→ vocals.wav (clean voices, less overlap)
    ├─→ drums.wav
    ├─→ bass.wav
    └─→ other.wav
    ↓
[Use vocals.wav only]
    ↓
[VAD + Spectral Clustering]
    ↓
[ECAPA-TDNN Embeddings]
    ↓
[Pinecone Storage]
```

## Why It's Failing

### Problem 1: Processing Time (Main Issue)

**What's happening:**
- Demucs is a **computationally expensive** deep learning model
- Processing 950 seconds (~16 minutes) of audio takes a **very long time**
- Even with GPU acceleration, it can take 30+ minutes
- Without proper chunking, it tries to process the entire file at once → **hangs/freezes**

**Root cause:**
- Demucs processes audio in chunks, but our initial implementation tried to process very long audio files without proper segmentation
- The model loads the entire audio into memory, which causes:
  - Memory exhaustion
  - Processing stalls
  - System hangs

**Evidence:**
```
Processing 950.0s audio...
Running separation (this may take a while on CPU)...
Using full-length processing (no segments) for long audio...
^C  [User had to cancel - process hung]
```

### Problem 2: Tensor Shape Mismatches

**What's happening:**
- Demucs expects specific tensor shapes: `[batch, channels, samples]`
- When processing very long audio, tensor dimensions can exceed model limits
- Error: `shape '[1, 4, -1, 343980]' is invalid for input of size 3528000`

**Root cause:**
- The `segment` parameter wasn't being used correctly for very long files
- Model tried to reshape tensors incorrectly

### Problem 3: Memory Constraints

**What's happening:**
- Demucs models are large (several GB)
- Processing long audio requires significant RAM/VRAM
- Apple Silicon (MPS) has different memory constraints than CUDA

**Root cause:**
- No memory management for long audio files
- Processing entire file at once overwhelms system

## Current Status

### What We've Fixed

1. **✅ Always Use Segments**
   - Now processes audio in chunks (10s, 15s, 30s, or 60s depending on length)
   - Prevents hanging by processing manageable pieces

2. **✅ GPU Detection**
   - Automatically detects and uses GPU (CUDA/MPS) if available
   - Falls back to CPU if no GPU

3. **✅ Lighter Model**
   - Using `htdemucs_ft` instead of `htdemucs` (faster, slightly lower quality)

4. **✅ Skip Option**
   - Added `--skip_separation` flag to bypass separation entirely
   - Useful when speed is more important than accuracy

### Current Implementation

```python
# Adaptive segment sizes based on audio length
if duration_sec < 60:      segment_length = 10.0   # < 1 min
elif duration_sec < 300:   segment_length = 15.0   # 1-5 min
elif duration_sec < 600:   segment_length = 30.0   # 5-10 min
else:                      segment_length = 60.0    # > 10 min

# Process in chunks
sources = apply_model(model_obj, wav_batch, device=device, segment=segment_length)
```

## Why Source Separation is Slow

### Computational Complexity

1. **Model Size**: Demucs models are large neural networks (100M+ parameters)
2. **Processing**: Each audio sample must pass through multiple layers
3. **Quality vs Speed**: Higher quality models = slower processing

### Time Estimates

For a **950-second (16-minute) audio file**:

| Method | Estimated Time |
|--------|---------------|
| CPU (no GPU) | 2-4 hours |
| Apple Silicon GPU (MPS) | 30-60 minutes |
| NVIDIA GPU (CUDA) | 10-20 minutes |
| Skip separation | < 5 minutes |

### Why It's Worth It (When It Works)

- **Better accuracy**: Clean vocals = better speaker identification
- **Less overlap**: Separated vocals reduce speaker mixing
- **Higher quality embeddings**: Cleaner audio → better ECAPA-TDNN embeddings

## Alternatives and Solutions

### Option 1: Skip Separation (Fastest)

**When to use:**
- Speed is priority
- Audio quality is already good
- Overlapping speakers are minimal

```bash
python flow_segment_embeddings_separated.py audio.mp4 --skip_separation
```

**Pros:**
- Fast (< 5 minutes)
- No additional dependencies
- Works immediately

**Cons:**
- Less accurate with overlapping speakers
- May mix speakers in segments

### Option 2: Use Separation with Chunks (Current Fix)

**When to use:**
- Need better accuracy
- Have time to wait (30-60 min for long files)
- Overlapping speakers are common

```bash
python flow_segment_embeddings_separated.py audio.mp4
```

**Pros:**
- Better accuracy
- Handles overlapping speakers
- Processes in manageable chunks

**Cons:**
- Still slow for very long files
- Requires GPU for reasonable speed

### Option 3: Process Shorter Segments

**When to use:**
- Very long files (>20 minutes)
- Can split audio into smaller files

**Approach:**
1. Split audio into 5-10 minute chunks
2. Process each chunk separately
3. Combine results

**Pros:**
- More reliable
- Can parallelize processing
- Less memory usage

**Cons:**
- Requires manual splitting
- Need to combine results

### Option 4: Use Faster Separation Models

**Alternatives:**
- **Spleeter**: Faster but requires TensorFlow (installation issues)
- **Lighter Demucs models**: `mdx_extra` or `mdx_q` (quantized)
- **Real-time models**: Trade quality for speed

**Pros:**
- Faster processing
- Lower memory usage

**Cons:**
- Lower separation quality
- May not help much with overlapping speakers

### Option 5: Post-Processing Overlap Detection (Recommended Alternative)

Instead of source separation, detect and filter overlapping segments:

**Approach:**
1. Run diarization on original audio
2. Detect segments with overlapping speakers (using embedding analysis)
3. Filter out or flag mixed segments
4. Only store clean, single-speaker segments

**Pros:**
- Much faster (no separation needed)
- Still improves accuracy
- Works with existing pipeline

**Cons:**
- Requires implementing overlap detection logic
- May miss some overlaps

## Recommendations

### For Your Use Case (950s audio file)

1. **Short term**: Use `--skip_separation` flag
   ```bash
   python flow_segment_embeddings_separated.py audio.mp4 --skip_separation
   ```
   - Fast, works immediately
   - Acceptable accuracy for most cases

2. **Medium term**: Implement Option 5 (overlap detection)
   - Better accuracy than skipping separation
   - Much faster than source separation
   - No external dependencies

3. **Long term**: Use separation only for critical cases
   - When accuracy is paramount
   - For shorter audio files (< 5 minutes)
   - When you have GPU and time

## Technical Details

### Demucs Model Architecture

- **Type**: U-Net based neural network
- **Input**: Stereo audio (2 channels, 44.1kHz)
- **Output**: 4 stems (drums, bass, other, vocals)
- **Processing**: Convolutional layers + attention mechanisms

### Why Chunking Helps

1. **Memory**: Processes smaller chunks = less RAM usage
2. **Stability**: Prevents tensor shape issues
3. **Progress**: Can show progress per chunk
4. **Recovery**: If one chunk fails, others can still succeed

### Current Limitations

1. **Speed**: Still slow even with chunks (60s chunks × 16 = long wait)
2. **Memory**: GPU memory can still be limiting
3. **Quality**: `htdemucs_ft` is faster but lower quality than `htdemucs`
4. **Compatibility**: MPS (Apple Silicon) may have different behavior than CUDA

## Conclusion

**Source separation is a powerful technique** for handling overlapping speakers, but it comes with significant computational costs. For your 950-second audio file:

- **Best immediate solution**: Use `--skip_separation` for speed
- **Best long-term solution**: Implement overlap detection (Option 5)
- **Best accuracy solution**: Use separation with patience (30-60 min wait)

The current implementation should work with chunked processing, but expect it to take 30-60 minutes for a 16-minute audio file even with GPU acceleration.

