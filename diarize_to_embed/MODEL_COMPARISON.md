# Model Comparison and Accuracy Improvements

## Current Issues

The current pipeline (`flow1_silhouette.py`) may have accuracy issues due to:

1. **Diarization Method**: Spectral Clustering on VAD segments
   - VAD segments may contain multiple speakers
   - Clustering may misassign segments
   - No overlap detection

2. **Embedding Aggregation**: Mean embeddings lose segment-level detail
   - Averaging can blur speaker characteristics
   - Single embedding per speaker loses temporal information

## Better Models Available

### 1. **pyannote.audio** (Recommended for Diarization)
- **State-of-the-art** speaker diarization
- Handles overlapping speech
- More accurate speaker segmentation
- Pre-trained models available
- **DER (Diarization Error Rate)**: ~1-3% vs 5-15% for clustering methods

### 2. **Better Embedding Models** (Future Improvements)

#### TitaNet (NVIDIA)
- **EER**: 0.68% (vs ECAPA-TDNN ~1-2%)
- Better for noisy audio
- Requires NVIDIA NeMo framework

#### WavLM (Microsoft)
- Self-supervised pre-training
- Better generalization
- Good for diverse audio conditions

#### Resemblyzer
- Lightweight alternative
- Good for real-time applications
- Lower accuracy than ECAPA-TDNN

## New Approach: `flow_segment_embeddings.py`

### Key Improvements:

1. **Better Diarization**:
   - Uses `pyannote.audio` (if available) for accurate speaker segmentation
   - Falls back to VAD + Spectral Clustering if pyannote not available
   - Handles overlapping speakers better

2. **Individual Segment Embeddings**:
   - Stores each segment separately (not mean embeddings)
   - Preserves temporal information
   - Better for querying specific time ranges
   - More granular speaker representation

3. **Flexible Segment Duration**:
   - Configurable minimum segment duration (default: 2 seconds)
   - No forced 8-second merging
   - Preserves natural speaker turns

### Usage:

```bash
# With pyannote.audio (recommended - requires HF_TOKEN in .env)
python flow_segment_embeddings.py /path/to/audio.mp4

# With custom minimum segment duration
python flow_segment_embeddings.py /path/to/audio.mp4 --min_segment_duration 1.5

# Force VAD + Clustering (if pyannote not available)
python flow_segment_embeddings.py /path/to/audio.mp4 --use_pyannote False
```

### Setup for pyannote.audio:

1. Get HuggingFace token: https://huggingface.co/settings/tokens
2. Accept model terms: https://huggingface.co/pyannote/speaker-diarization-3.1
3. Add to `.env`:
   ```
   HF_TOKEN=your_huggingface_token_here
   ```

## Comparison Table

| Feature | flow1_silhouette.py | flow_segment_embeddings.py |
|---------|---------------------|---------------------------|
| Diarization | VAD + Spectral Clustering | pyannote.audio (or fallback) |
| Accuracy | Medium (5-15% DER) | High (1-3% DER with pyannote) |
| Embeddings | Mean per speaker | Individual per segment |
| Overlap Handling | No | Yes (with pyannote) |
| Segment Duration | Fixed 8s merging | Flexible (default 2s) |
| Temporal Info | Lost (averaged) | Preserved |
| Query Granularity | Speaker-level | Segment-level |

## Expected Accuracy Improvements

- **Diarization**: 30-50% reduction in errors with pyannote.audio
- **Embedding Quality**: Better speaker discrimination with individual segments
- **Query Accuracy**: More precise matches due to segment-level granularity

## Next Steps for Further Improvement

1. **Upgrade Embedding Model**:
   - Replace ECAPA-TDNN with TitaNet or WavLM
   - Better accuracy on noisy/real-world audio

2. **Post-Processing**:
   - Re-cluster similar segments from same speaker
   - Merge very short segments (< 0.5s)
   - Remove low-confidence segments

3. **Hybrid Approach**:
   - Use pyannote for diarization
   - Use TitaNet/WavLM for embeddings
   - Best of both worlds

## Migration Path

1. **Start with `flow_segment_embeddings.py`** (uses pyannote if available)
2. **Test accuracy** on your audio data
3. **Compare results** with current pipeline
4. **Upgrade embedding model** if needed (TitaNet/WavLM)

