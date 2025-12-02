"""
Flow for creating individual segment embeddings with FOSS overlap detection.
Uses Silero VAD + DSP-based overlap detection (spectral flatness + harmonicity + energy).
NO source separation models required - 100% FOSS and fast.
Stores each clean speaker segment as a separate embedding in Pinecone.

Based on Option 1 from plann.md - Fully FOSS Diarization (NO Source Separation)
"""
import torch
import functools
# Monkey-patch torch.load to default weights_only=False for SpeechBrain compatibility
torch.load = functools.partial(torch.load, weights_only=False)

# Apply torchaudio compatibility patch before importing speechbrain
try:
    import torchaudio_patch
except ImportError:
    pass  # Patch file not found, will try to continue anyway

import numpy as np
import librosa
from sklearn.cluster import SpectralClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from speechbrain.inference import SpeakerRecognition
from pinecone import Pinecone, ServerlessSpec
import os
import subprocess
from tqdm import tqdm
import argparse
import sys
from dotenv import load_dotenv
import uuid

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "YOUR_KEY")
INDEX_NAME = "speakers"

def is_overlapped(segment_audio, sr=16000):
    """
    Detect overlapping speakers using FOSS DSP (no ML required).
    
    Uses:
    - Spectral flatness: Overlapping speech is flatter (less harmonic structure)
    - Harmonicity: Single voices are more harmonic
    - Energy: Multiple speakers = higher energy
    
    Args:
        segment_audio: numpy array of audio samples
        sr: sample rate (default: 16000)
    
    Returns:
        bool: True if segment likely contains overlapping speakers
    """
    if len(segment_audio) < sr * 0.5:  # Need at least 0.5 seconds
        return False
    
    try:
        # Compute Short-Time Fourier Transform
        S = np.abs(librosa.stft(segment_audio, sr=sr, hop_length=512))
        
        # 1. Spectral flatness (overlapping speech is flatter/noisier)
        # High flatness = noisy/overlapped, Low flatness = clean single speaker
        flatness = librosa.feature.spectral_flatness(S=S).mean()
        
        # 2. Harmonicity (single voices = more harmonic)
        # Extract harmonic component
        harmonic = librosa.effects.harmonic(segment_audio)
        # Low harmonicity std = multiple speakers interfering
        hnr_std = harmonic.std()
        
        # 3. Energy (two people talking = higher energy)
        energy = np.mean(segment_audio ** 2)
        
        # Thresholds (tuned for 16kHz audio)
        # High flatness (>0.25) AND low harmonicity (<0.01) AND sufficient energy (>0.01)
        is_overlap = (flatness > 0.25) and (hnr_std < 0.01) and (energy > 0.01)
        
        return is_overlap
        
    except Exception as e:
        # If analysis fails, assume not overlapped (conservative)
        print(f"  Warning: Overlap detection failed for segment: {e}")
        return False

def score_segment_quality(embedding, all_embeddings, exclude_idx=None):
    """
    Score segment quality based on how distinct/clean the embedding is.
    Lower similarity to other segments = more distinct = higher quality.
    """
    # Compute similarity to all other embeddings
    similarities = cosine_similarity([embedding], all_embeddings)[0]
    
    # Exclude self-similarity if this embedding is in the array
    if exclude_idx is not None:
        similarities = np.delete(similarities, exclude_idx)
    
    # Quality score: maximum similarity to other segments
    # Lower max similarity = more distinct = better quality
    quality_score = np.max(similarities)
    
    return quality_score

def estimate_n_speakers_silhouette(embeddings, max_speakers=10):
    """
    Estimate the number of speakers using Silhouette Score.
    """
    print("Estimating number of speakers using Silhouette Score...")
    
    best_n = 2
    best_score = -1
    
    # Silhouette score requires at least 2 clusters and at least 2 samples
    if len(embeddings) < 2:
        print("Not enough samples for clustering. Defaulting to 1 speaker.")
        return 1
        
    # Try range of clusters
    possible_k = range(2, min(max_speakers + 1, len(embeddings)))
    
    for k in possible_k:
        # Use KMeans for simple clustering to test silhouette
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)
        
        score = silhouette_score(embeddings, labels, metric='cosine')
        print(f"  k={k}: score={score:.4f}")
        
        if score > best_score:
            best_score = score
            best_n = k
            
    print(f"Best estimation: {best_n} speakers (score={best_score:.4f})")
    
    return best_n

def main():
    parser = argparse.ArgumentParser(
        description="Create individual segment embeddings with FOSS overlap detection (no source separation)."
    )
    parser.add_argument("audio_path", type=str, help="Full path to the input audio/video file")
    parser.add_argument("--n_speakers", type=int, default=0, 
                       help="Number of speakers to find (default: 0 = auto-detect)")
    parser.add_argument("--min_segment_duration", type=float, default=3.0,
                       help="Minimum segment duration in seconds for embedding extraction (default: 3.0)")
    parser.add_argument("--max_segment_duration", type=float, default=5.0,
                       help="Maximum segment duration in seconds to avoid mixing speakers (default: 5.0)")
    
    args = parser.parse_args()
    
    audio_path = args.audio_path
    n_speakers = args.n_speakers
    min_segment_duration = args.min_segment_duration
    max_segment_duration = args.max_segment_duration
    
    if not os.path.exists(audio_path):
        print(f"Error: File not found at {audio_path}")
        sys.exit(1)

    print(f"Processing: {audio_path}")
    print("="*60)
    print("FOSS OVERLAP DETECTION PIPELINE (Option 1)")
    print("="*60)

    ##############################################
    # 1. Load and convert audio if needed
    ##############################################
    print("\n[Step 1] Loading audio...")
    
    # Check if input is video format (.mov, .mp4) and convert if necessary
    temp_audio_file = None
    if audio_path.lower().endswith(('.mov', '.mp4')):
        video_format = '.mov' if audio_path.lower().endswith('.mov') else '.mp4'
        print(f"Detected {video_format} file. Converting to temporary WAV format...")
        temp_wav_path = audio_path.rsplit('.', 1)[0] + "_temp_converted.wav"
        
        try:
            cmd = [
                "ffmpeg", "-y",
                "-i", audio_path,
                "-acodec", "pcm_s16le",
                "-ar", "16000",  # 16kHz for VAD and ECAPA-TDNN
                "-ac", "1",  # Mono for processing
                "-loglevel", "error",
                temp_wav_path
            ]
            subprocess.run(cmd, check=True)
            print(f"Converted to {temp_wav_path}")
            temp_audio_file = temp_wav_path
            audio_to_process = temp_wav_path
        except subprocess.CalledProcessError as e:
            print(f"Error converting {video_format} file: {e}")
            sys.exit(1)
    else:
        # Load directly if not .mov/.mp4 (librosa handles mp3, wav, flac, etc.)
        audio_to_process = audio_path

    # Load audio
    wav, sr = librosa.load(audio_to_process, sr=16000, mono=True)
    print(f"Loaded audio: {len(wav)/sr:.2f}s at {sr}Hz")

    ##############################################
    # 2. Silero VAD - Detect speech segments
    ##############################################
    print("\n[Step 2] Running VAD (Silero)...")
    vad_model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        trust_repo=True
    )
    (get_speech_timestamps, save_audio, read_audio, VADIterator, collect_chunks) = utils

    wav_tensor = torch.tensor(wav)
    speech_ts = get_speech_timestamps(wav_tensor, vad_model, sampling_rate=16000)
    
    print(f"VAD detected {len(speech_ts)} speech segments.")
    if len(speech_ts) == 0:
        print("No speech detected. Exiting.")
        if temp_audio_file and os.path.exists(temp_audio_file):
            os.remove(temp_audio_file)
        sys.exit(0)

    ##############################################
    # 3. Overlap Detection (FOSS DSP)
    ##############################################
    print("\n[Step 3] Detecting overlapping speakers using DSP...")
    clean_segments = []
    overlapped_segments = []
    
    for ts in tqdm(speech_ts, desc="Analyzing segments"):
        start_sample = int(ts['start'])
        end_sample = int(ts['end'])
        segment_audio = wav[start_sample:end_sample]
        
        # Check if segment contains overlapping speakers
        if is_overlapped(segment_audio, sr=sr):
            overlapped_segments.append((start_sample, end_sample))
        else:
            clean_segments.append((start_sample, end_sample))
    
    print(f"  Clean segments (single speaker): {len(clean_segments)}")
    print(f"  Overlapped segments (filtered out): {len(overlapped_segments)}")
    
    if len(clean_segments) == 0:
        print("ERROR: No clean segments found after overlap detection.")
        if temp_audio_file and os.path.exists(temp_audio_file):
            os.remove(temp_audio_file)
        sys.exit(1)

    ##############################################
    # 4. Merge consecutive clean segments to optimal length (3-5 seconds)
    ##############################################
    print(f"\n[Step 4] Merging clean segments to {min_segment_duration}-{max_segment_duration}s range...")
    
    min_segment_length = int(min_segment_duration * sr)
    max_segment_length = int(max_segment_duration * sr)
    
    merged_segments = []
    current_segment_samples = []
    current_start = None
    current_end = None
    
    for start_sample, end_sample in clean_segments:
        segment = wav[start_sample:end_sample]
        
        if current_start is None:
            current_start = start_sample
        
        current_segment_samples.append(segment)
        current_end = end_sample
        
        merged_length = sum(len(s) for s in current_segment_samples)
        
        if merged_length >= min_segment_length:
            if merged_length > max_segment_length:
                # Process up to max length, start fresh
                segments_to_process = current_segment_samples[:-1]
                if segments_to_process:
                    merged_segment = np.concatenate(segments_to_process)
                    merged_segments.append((
                        current_start,
                        current_start + sum(len(s) for s in segments_to_process),
                        merged_segment
                    ))
                
                current_segment_samples = [segment]
                current_start = start_sample
                current_end = end_sample
            else:
                # Normal case: between min-max seconds
                merged_segment = np.concatenate(current_segment_samples)
                merged_segments.append((current_start, current_end, merged_segment))
                
                current_segment_samples = []
                current_start = None
                current_end = None
    
    # Handle remaining segments
    if current_segment_samples:
        merged_length = sum(len(s) for s in current_segment_samples)
        if merged_length >= 2.0 * sr:  # At least 2 seconds
            merged_segment = np.concatenate(current_segment_samples)
            merged_segments.append((current_start, current_end, merged_segment))
    
    print(f"Created {len(merged_segments)} merged segments from {len(clean_segments)} clean VAD segments")

    ##############################################
    # 5. Load ECAPA-TDNN for embeddings
    ##############################################
    print("\n[Step 5] Loading ECAPA-TDNN model...")
    
    spk_model = SpeakerRecognition.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="pretrained_models/spkrec-ecapa-voxceleb", 
        run_opts={"device": "cpu"}
    )

    ##############################################
    # 6. Extract embeddings from clean segments
    ##############################################
    print("\n[Step 6] Extracting embeddings from clean segments...")
    embeddings = []
    times = []
    
    for start_sample, end_sample, segment_audio in tqdm(merged_segments, desc="Extracting embeddings"):
        # Convert to tensor
        seg_tensor = torch.tensor(segment_audio).unsqueeze(0)
        
        # Extract embedding
        emb = spk_model.encode_batch(seg_tensor)
        emb = emb.squeeze().detach().cpu().numpy()
        
        embeddings.append(emb)
        times.append((start_sample/sr, end_sample/sr))
    
    if not embeddings:
        print("ERROR: No embeddings extracted.")
        if temp_audio_file and os.path.exists(temp_audio_file):
            os.remove(temp_audio_file)
        sys.exit(1)
    
    embeddings = np.vstack(embeddings)
    embedding_dim = embeddings.shape[1]
    print(f"Extracted {len(embeddings)} embeddings (dimension: {embedding_dim})")

    ##############################################
    # 7. Spectral Clustering
    ##############################################
    print("\n[Step 7] Clustering speakers...")
    
    if n_speakers <= 0:
        n_speakers = estimate_n_speakers_silhouette(embeddings)

    print(f"Clustering into {n_speakers} speakers (Spectral Clustering)...")
    
    clusterer = SpectralClustering(
        n_clusters=n_speakers,
        affinity='nearest_neighbors',
        assign_labels='kmeans',
        random_state=42
    )
    labels = clusterer.fit_predict(embeddings)

    ##############################################
    # 8. Group segments by speaker and apply quality filtering
    ##############################################
    print("\n[Step 8] Grouping segments by speaker and applying quality filtering...")
    speaker_embeddings = {}
    speaker_segments = {}
    speaker_indices = {}
    
    for idx, ((start, end), label, emb) in enumerate(zip(times, labels, embeddings)):
        speaker_tag = label
        speaker_segments.setdefault(speaker_tag, []).append((start, end))
        
        if speaker_tag not in speaker_embeddings:
            speaker_embeddings[speaker_tag] = []
            speaker_indices[speaker_tag] = []
        speaker_embeddings[speaker_tag].append(emb)
        speaker_indices[speaker_tag].append(idx)
    
    # Quality-based filtering
    speaker_filtered_embeddings = {}
    speaker_filtered_timestamps = {}
    
    for speaker_tag, emb_list in speaker_embeddings.items():
        if len(emb_list) == 0:
            continue
        
        speaker_seg_times = speaker_segments[speaker_tag]
        quality_scores = []
        
        for i, emb in enumerate(emb_list):
            score = score_segment_quality(emb, embeddings, exclude_idx=speaker_indices[speaker_tag][i])
            quality_scores.append(score)
        
        quality_scores = np.array(quality_scores)
        quality_threshold = np.percentile(quality_scores, 75)
        high_quality_mask = quality_scores <= quality_threshold
        
        filtered_embeddings = [emb for emb, keep in zip(emb_list, high_quality_mask) if keep]
        filtered_timestamps = [ts for ts, keep in zip(speaker_seg_times, high_quality_mask) if keep]
        
        if len(filtered_embeddings) == 0:
            print(f"Warning: All segments filtered out for speaker {speaker_tag}. Using all segments.")
            filtered_embeddings = emb_list
            filtered_timestamps = speaker_seg_times
        
        speaker_filtered_embeddings[speaker_tag] = filtered_embeddings
        speaker_filtered_timestamps[speaker_tag] = filtered_timestamps
        
        print(f"Speaker {speaker_tag}: {len(emb_list)} segments -> {len(filtered_embeddings)} high-quality segments")

    ##############################################
    # 9. Initialize Pinecone
    ##############################################
    print("\n[Step 9] Connecting to Pinecone...")
    pc = Pinecone(api_key=PINECONE_API_KEY)
    
    existing_indexes = [i.name for i in pc.list_indexes()]
    if INDEX_NAME not in existing_indexes:
        print(f"Creating Pinecone index '{INDEX_NAME}'...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=embedding_dim,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
        print(f"Index '{INDEX_NAME}' created successfully.")
    else:
        print(f"Using existing index '{INDEX_NAME}'.")
    
    index = pc.Index(INDEX_NAME)

    ##############################################
    # 10. Store individual segment embeddings
    ##############################################
    print("\n[Step 10] Storing embeddings in Pinecone...")
    vectors_to_upsert = []
    segment_counter = {}
    
    for speaker_tag, filtered_emb_list in speaker_filtered_embeddings.items():
        speaker_tag_int = int(speaker_tag)
        filtered_timestamps = speaker_filtered_timestamps.get(speaker_tag, [])
        
        if speaker_tag_int not in segment_counter:
            segment_counter[speaker_tag_int] = 0
        
        for i, (emb, timestamp) in enumerate(zip(filtered_emb_list, filtered_timestamps)):
            start_time, end_time = timestamp
            duration = end_time - start_time
            
            segment_counter[speaker_tag_int] += 1
            vector_id = str(uuid.uuid4())
            
            metadata = {
                "speakerTag": speaker_tag_int,
                "audioFile": os.path.basename(audio_path),
                "startTime": float(start_time),
                "endTime": float(end_time),
                "duration": float(duration),
                "segmentIndex": segment_counter[speaker_tag_int],
                "method": "foss_overlap_detection",
                "overlapFiltered": True
            }
            
            vectors_to_upsert.append({
                "id": vector_id,
                "values": emb.tolist(),
                "metadata": metadata
            })
    
    # Upsert in batches
    if vectors_to_upsert:
        try:
            print(f"Upserting {len(vectors_to_upsert)} segment embeddings...")
            batch_size = 100
            total_stored = 0
            for i in range(0, len(vectors_to_upsert), batch_size):
                batch = vectors_to_upsert[i:i+batch_size]
                result = index.upsert(vectors=batch)
                total_stored += len(batch)
                print(f"  Stored batch {i//batch_size + 1}: {len(batch)} embeddings")
            
            print(f"✓ Successfully stored {total_stored} segment embeddings in Pinecone.")
        except Exception as e:
            print(f"✗ ERROR storing embeddings: {e}")
            raise
    else:
        print("✗ ERROR: No embeddings to store!")
        sys.exit(1)
    
    # Cleanup temporary files
    if temp_audio_file and os.path.exists(temp_audio_file):
        os.remove(temp_audio_file)
        print(f"\nCleaned up temporary file: {temp_audio_file}")
    
    total_segments = sum(len(emb_list) for emb_list in speaker_filtered_embeddings.values())
    print(f"\n{'='*60}")
    print(f"✓ COMPLETE!")
    print(f"{'='*60}")
    print(f"Stored {len(vectors_to_upsert)} clean segment embeddings")
    print(f"From {len(speaker_filtered_embeddings)} speakers")
    print(f"Filtered out {len(overlapped_segments)} overlapped segments")
    print(f"Pinecone index: '{INDEX_NAME}'")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()

