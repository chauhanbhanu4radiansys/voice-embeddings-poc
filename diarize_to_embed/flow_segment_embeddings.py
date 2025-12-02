"""
Flow for creating individual segment embeddings (not mean embeddings).
Uses VAD + Spectral Clustering for diarization (same as flow1_silhouette.py).
Stores each speaker segment as a separate embedding in Pinecone.
"""
import torch
import functools
# Monkey-patch torch.load to default weights_only=False for SpeechBrain compatibility
torch.load = functools.partial(torch.load, weights_only=False)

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
        description="Create individual segment embeddings using VAD + Spectral Clustering."
    )
    parser.add_argument("audio_path", type=str, help="Full path to the input audio/video file")
    parser.add_argument("--n_speakers", type=int, default=0, 
                       help="Number of speakers to find (default: 0 = auto-detect)")
    parser.add_argument("--min_segment_duration", type=float, default=2.0,
                       help="Minimum segment duration in seconds for filtering (default: 2.0)")
    
    args = parser.parse_args()
    
    audio_path = args.audio_path
    n_speakers = args.n_speakers
    min_segment_duration = args.min_segment_duration
    
    if not os.path.exists(audio_path):
        print(f"Error: File not found at {audio_path}")
        sys.exit(1)

    print(f"Processing: {audio_path}")

    ##############################################
    # 1. Load audio
    ##############################################
    print("Loading audio...")
    
    # Check if input is video format (.mov, .mp4) and convert if necessary
    if audio_path.lower().endswith(('.mov', '.mp4')):
        video_format = '.mov' if audio_path.lower().endswith('.mov') else '.mp4'
        print(f"Detected {video_format} file. Converting to temporary WAV format for processing...")
        temp_wav_path = audio_path.rsplit('.', 1)[0] + "_temp_converted.wav"
        
        try:
            # Convert video to .wav (16kHz mono) using ffmpeg
            cmd = [
                "ffmpeg", "-y",
                "-i", audio_path,
                "-acodec", "pcm_s16le",
                "-ar", "16000",
                "-ac", "1",
                "-loglevel", "error",
                temp_wav_path
            ]
            subprocess.run(cmd, check=True)
            print(f"Converted to {temp_wav_path}")
            
            # Use the converted file for loading
            wav, sr = librosa.load(temp_wav_path, sr=16000, mono=True)
            
            # Clean up temp file
            os.remove(temp_wav_path)
            print("Temporary WAV file removed.")
            
        except subprocess.CalledProcessError as e:
            print(f"Error converting {video_format} file: {e}")
            sys.exit(1)
        except Exception as e:
            print(f"Unexpected error during conversion: {e}")
            sys.exit(1)
    else:
        # Load directly if not video format (librosa handles mp3, wav, flac, etc.)
        wav, sr = librosa.load(audio_path, sr=16000, mono=True)

    ##############################################
    # 2. Silero VAD (public, no token)
    ##############################################
    print("Running VAD...")
    vad_model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        trust_repo=True
    )
    (get_speech_timestamps, save_audio, read_audio, VADIterator, collect_chunks) = utils

    wav_tensor = torch.tensor(wav)
    speech_ts = get_speech_timestamps(wav_tensor, vad_model, sampling_rate=16000)
    
    print(f"Detected {len(speech_ts)} speech segments.")
    if len(speech_ts) == 0:
        print("No speech detected. Exiting.")
        sys.exit(0)

    ##############################################
    # 3. Load ECAPA-TDNN (Auto-download from HF)
    ##############################################
    print("Loading SpeechBrain ECAPA-TDNN model (auto-download)...")
    
    spk_model = SpeakerRecognition.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="pretrained_models/spkrec-ecapa-voxceleb", 
        run_opts={"device": "cpu"}
    )

    ##############################################
    # 4. Extract embeddings for each VAD speech chunk
    # Merge consecutive segments to reach 3-5 seconds (optimal for ECAPA-TDNN)
    ##############################################
    print("Extracting embeddings...")
    min_segment_duration_sec = 3.0  # 3-5 seconds optimal for ECAPA-TDNN
    max_segment_duration_sec = 5.0  # Cap at 5 seconds to avoid mixing speakers
    min_segment_length = int(min_segment_duration_sec * sr)  # 3 seconds at 16kHz
    max_segment_length = int(max_segment_duration_sec * sr)  # 5 seconds at 16kHz
    print(f"VAD detected {len(speech_ts)} segments. Merging consecutive segments to reach {min_segment_duration_sec}-{max_segment_duration_sec}s range...")
    embeddings = []
    times = []
    merged_segments = []
    current_segment_samples = []
    current_start = None
    current_end = None
    
    for ts in tqdm(speech_ts):
        start_sample, end_sample = int(ts['start']), int(ts['end'])
        segment = wav[start_sample:end_sample]
        
        if current_start is None:
            current_start = start_sample
        
        current_segment_samples.append(segment)
        current_end = end_sample
        
        # Check if merged segment is long enough
        merged_length = sum(len(s) for s in current_segment_samples)
        
        # Extract embedding when we reach 3 seconds, but cap at 5 seconds to avoid mixing speakers
        if merged_length >= min_segment_length:
            # If we've exceeded 5 seconds, process what we have and start fresh with current segment
            if merged_length > max_segment_length:
                # Process segments up to 5 seconds (exclude the current one that pushed us over)
                segments_to_process = current_segment_samples[:-1]  # Exclude last segment
                if segments_to_process:
                    merged_segment = np.concatenate(segments_to_process)
                    seg_tensor = torch.tensor(merged_segment).unsqueeze(0)
                    emb = spk_model.encode_batch(seg_tensor)
                    emb = emb.squeeze().detach().cpu().numpy()
                    embeddings.append(emb)
                    end_sample_for_seg = current_start + sum(len(s) for s in segments_to_process)
                    times.append((current_start/sr, end_sample_for_seg/sr))
                    merged_segments.append((current_start/sr, end_sample_for_seg/sr, len(segments_to_process)))
                
                # Start fresh with the current segment that pushed us over
                current_segment_samples = [segment]
                current_start = start_sample
                current_end = end_sample
            else:
                # Normal case: between 3-5 seconds
                merged_segment = np.concatenate(current_segment_samples)
                
                # SpeechBrain expects tensor (batch, time)
                seg_tensor = torch.tensor(merged_segment).unsqueeze(0)
                
                # encode_batch returns (batch, 1, embedding_dim)
                emb = spk_model.encode_batch(seg_tensor)
                emb = emb.squeeze().detach().cpu().numpy()
                
                embeddings.append(emb)
                times.append((current_start/sr, current_end/sr))
                merged_segments.append((current_start/sr, current_end/sr, len(current_segment_samples)))
                
                # Reset for next merge
                current_segment_samples = []
                current_start = None
                current_end = None
    
    # Handle remaining segments that didn't reach minimum duration
    if current_segment_samples:
        merged_length = sum(len(s) for s in current_segment_samples)
        # Include if at least 2 seconds (reasonable minimum for ECAPA-TDNN)
        if merged_length >= 2.0 * sr:  # At least 2 seconds
            merged_segment = np.concatenate(current_segment_samples)
            seg_tensor = torch.tensor(merged_segment).unsqueeze(0)
            emb = spk_model.encode_batch(seg_tensor)
            emb = emb.squeeze().detach().cpu().numpy()
            embeddings.append(emb)
            times.append((current_start/sr, current_end/sr))
            merged_segments.append((current_start/sr, current_end/sr, len(current_segment_samples)))
            print(f"Included final segment: {merged_length/sr:.2f}s (from {len(current_segment_samples)} VAD segments)")
    
    if not embeddings:
        print("ERROR: No valid segments found after merging.")
        sys.exit(1)
    
    print(f"Created {len(embeddings)} merged segments (>={min_segment_duration_sec}s each) from {len(speech_ts)} VAD segments")

    embeddings = np.vstack(embeddings)
    print(f"Embeddings shape: {embeddings.shape}")
    
    embedding_dim = embeddings.shape[1]

    ##############################################
    # 5. Spectral Clustering (best for ECAPA)
    ##############################################
    
    if n_speakers is None or n_speakers <= 0:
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
    # 6. Group segments by speaker and apply quality filtering
    ##############################################
    print("Grouping segments by speaker and computing quality scores...")
    speaker_embeddings = {}
    speaker_segments = {}
    speaker_indices = {}  # Track indices for quality scoring
    
    for idx, ((start, end), label, emb) in enumerate(zip(times, labels, embeddings)):
        speaker_tag = label
        speaker_segments.setdefault(speaker_tag, []).append((start, end))
        
        # Accumulate embeddings and their indices for mean computation
        if speaker_tag not in speaker_embeddings:
            speaker_embeddings[speaker_tag] = []
            speaker_indices[speaker_tag] = []
        speaker_embeddings[speaker_tag].append(emb)
        speaker_indices[speaker_tag].append(idx)
    
    ##############################################
    # 7. Quality-based filtering: Keep only high-quality segments
    ##############################################
    print("Applying quality-based filtering to select clean segments...")
    speaker_filtered_embeddings = {}
    speaker_filtered_timestamps = {}  # Track timestamps of filtered segments
    
    for speaker_tag, emb_list in speaker_embeddings.items():
        if len(emb_list) == 0:
            continue
        
        # Get corresponding timestamps for this speaker's segments
        speaker_seg_times = speaker_segments[speaker_tag]
        
        # Score quality of each segment for this speaker
        quality_scores = []
        for i, emb in enumerate(emb_list):
            # Score against all embeddings (excluding this one)
            score = score_segment_quality(emb, embeddings, exclude_idx=speaker_indices[speaker_tag][i])
            quality_scores.append(score)
        
        quality_scores = np.array(quality_scores)
        
        # Use top-quality segments (lower score = more distinct = better)
        # Keep segments in the bottom 75th percentile (most distinct 75%)
        quality_threshold = np.percentile(quality_scores, 75)
        high_quality_mask = quality_scores <= quality_threshold
        
        filtered_embeddings = [emb for emb, keep in zip(emb_list, high_quality_mask) if keep]
        filtered_timestamps = [ts for ts, keep in zip(speaker_seg_times, high_quality_mask) if keep]
        
        if len(filtered_embeddings) == 0:
            # Fallback: if all segments filtered out, use all segments
            print(f"Warning: All segments filtered out for speaker {speaker_tag}. Using all segments.")
            filtered_embeddings = emb_list
            filtered_timestamps = speaker_seg_times
        
        speaker_filtered_embeddings[speaker_tag] = filtered_embeddings
        speaker_filtered_timestamps[speaker_tag] = filtered_timestamps
        
        print(f"Speaker {speaker_tag}: {len(emb_list)} segments -> {len(filtered_embeddings)} high-quality segments "
              f"(quality threshold: {quality_threshold:.4f})")

    ##############################################
    # 8. Initialize Pinecone
    ##############################################
    print("\nConnecting to Pinecone...")
    pc = Pinecone(api_key=PINECONE_API_KEY)
    
    existing_indexes = [i.name for i in pc.list_indexes()]
    if INDEX_NAME not in existing_indexes:
        print(f"Creating Pinecone index '{INDEX_NAME}' with dimension {embedding_dim}...")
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
    # 9. Store individual segment embeddings in Pinecone
    ##############################################
    print("Storing individual segment embeddings in Pinecone...")
    vectors_to_upsert = []
    
    # Store each filtered segment as a separate vector
    segment_counter = {}  # Track segment count per speaker
    
    for speaker_tag, filtered_emb_list in speaker_filtered_embeddings.items():
        speaker_tag_int = int(speaker_tag)
        filtered_timestamps = speaker_filtered_timestamps.get(speaker_tag, [])
        
        # Initialize counter for this speaker
        if speaker_tag_int not in segment_counter:
            segment_counter[speaker_tag_int] = 0
        
        # Store each segment individually
        for i, (emb, timestamp) in enumerate(zip(filtered_emb_list, filtered_timestamps)):
            start_time, end_time = timestamp
            duration = end_time - start_time
            
            # Filter by minimum duration if specified
            if duration < min_segment_duration:
                continue
            
            segment_counter[speaker_tag_int] += 1
            
            # Generate UUID v4 for vector ID
            vector_id = str(uuid.uuid4())
            
            # Prepare metadata
            metadata = {
                "speakerTag": speaker_tag_int,
                "audioFile": os.path.basename(audio_path),
                "startTime": float(start_time),
                "endTime": float(end_time),
                "duration": float(duration),
                "segmentIndex": segment_counter[speaker_tag_int]
            }
            
            vectors_to_upsert.append({
                "id": vector_id,
                "values": emb.tolist(),
                "metadata": metadata
            })
            
            print(f"Prepared segment {segment_counter[speaker_tag_int]} for speaker {speaker_tag_int}: "
                  f"{start_time:.2f}s - {end_time:.2f}s (duration: {duration:.2f}s, ID: {vector_id})")
    
    # Upsert in batches (Pinecone recommends batches of 100)
    if vectors_to_upsert:
        try:
            print(f"\nUpserting {len(vectors_to_upsert)} segment embeddings to Pinecone...")
            
            # Upsert in batches
            batch_size = 100
            total_stored = 0
            for i in range(0, len(vectors_to_upsert), batch_size):
                batch = vectors_to_upsert[i:i+batch_size]
                result = index.upsert(vectors=batch)
                total_stored += len(batch)
                print(f"  Stored batch {i//batch_size + 1}: {len(batch)} embeddings")
            
            print(f"✓ Successfully stored {total_stored} segment embeddings in Pinecone.")
        except Exception as e:
            print(f"✗ ERROR storing embeddings in Pinecone: {e}")
            raise
    else:
        print("✗ ERROR: No embeddings to store!")
        sys.exit(1)
    
    # Summary
    total_segments = sum(len(emb_list) for emb_list in speaker_filtered_embeddings.values())
    print(f"\n✓ Done! Stored {len(vectors_to_upsert)} segment embeddings from {len(speaker_filtered_embeddings)} speakers "
          f"in Pinecone index '{INDEX_NAME}'.")

if __name__ == "__main__":
    main()
