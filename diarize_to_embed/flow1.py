import torch
import functools
# Monkey-patch torch.load to default weights_only=False for SpeechBrain compatibility
torch.load = functools.partial(torch.load, weights_only=False)

import numpy as np
import librosa
from sklearn.cluster import SpectralClustering
from sklearn.metrics.pairwise import cosine_similarity
from speechbrain.inference import SpeakerRecognition
from pinecone import Pinecone, ServerlessSpec
import os
import subprocess
from tqdm import tqdm
import argparse
import sys
from dotenv import load_dotenv

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "YOUR_KEY")
INDEX_NAME = "speakers"

def score_segment_quality(embedding, all_embeddings, exclude_idx=None):
    """
    Score segment quality based on how distinct/clean the embedding is.
    Lower similarity to other segments = more distinct = higher quality.
    
    Args:
        embedding: The embedding vector to score
        all_embeddings: All embeddings array (n_segments, embedding_dim)
        exclude_idx: Index to exclude from comparison (if this embedding is in all_embeddings)
    
    Returns:
        Quality score (lower = better quality, more distinct)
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

def main():
    parser = argparse.ArgumentParser(description="Diarize speakers and store embeddings in Pinecone using ECAPA-TDNN.")
    parser.add_argument("audio_path", type=str, help="Full path to the input audio file")
    parser.add_argument("--n_speakers", type=int, default=0, help="Number of speakers to find (default: 0 = auto-detect)")
    
    args = parser.parse_args()
    
    audio_path = args.audio_path
    n_speakers = args.n_speakers
    
    if not os.path.exists(audio_path):
        print(f"Error: File not found at {audio_path}")
        sys.exit(1)

    print(f"Processing: {audio_path}")

    ##############################################
    # 1. Load audio
    ##############################################
    ##############################################
    # 1. Load audio
    ##############################################
    print("Loading audio...")
    
    # Check if input is .mov or .mp4 and convert if necessary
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
    
    # We let SpeechBrain handle the download to ~/.cache/huggingface
    # This works because the model is public (no token needed)
    spk_model = SpeakerRecognition.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="pretrained_models/spkrec-ecapa-voxceleb", 
        run_opts={"device": "cpu"}
    )

    ##############################################
    # 4. Extract embeddings for each VAD speech chunk
    # Merge consecutive segments to reach minimum 8 seconds
    ##############################################
    print("Extracting embeddings...")
    print(f"VAD detected {len(speech_ts)} segments. Merging consecutive segments to reach 8 seconds minimum...")
    
    min_segment_length = 8 * sr  # 8 seconds at 16kHz = 128000 samples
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
        
        if merged_length >= min_segment_length:
            # Merge all segments and extract embedding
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
    
    # Handle remaining segments that didn't reach 8 seconds
    if current_segment_samples:
        merged_length = sum(len(s) for s in current_segment_samples)
        if merged_length >= min_segment_length * 0.5:  # At least 4 seconds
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
        print(f"Total VAD segments: {len(speech_ts)}")
        if len(speech_ts) > 0:
            segment_lengths = [(int(ts['end']) - int(ts['start']))/sr for ts in speech_ts]
            print(f"VAD segment lengths: min={min(segment_lengths):.2f}s, max={max(segment_lengths):.2f}s, avg={np.mean(segment_lengths):.2f}s")
        sys.exit(1)
    
    print(f"Created {len(embeddings)} merged segments (>=8s each) from {len(speech_ts)} VAD segments")
    if merged_segments:
        avg_merge = np.mean([m[2] for m in merged_segments])
        print(f"Average {avg_merge:.1f} VAD segments merged per embedding segment")

    embeddings = np.vstack(embeddings)
    print(f"Embeddings shape: {embeddings.shape}")
    
    # ECAPA-TDNN produces 192-dimensional embeddings
    embedding_dim = embeddings.shape[1]

    ##############################################
    # 5. Spectral Clustering (best for ECAPA)
    ##############################################
    
    if n_speakers is None or n_speakers <= 0:
        print("Estimating number of speakers using Eigengap Analysis...")
        # Compute affinity matrix
        affinity = cosine_similarity(embeddings)
        
        # Compute Laplacian
        from scipy.sparse.csgraph import laplacian
        from scipy.linalg import eigh
        
        # Make affinity positive and zero diagonal
        affinity[affinity < 0] = 0
        np.fill_diagonal(affinity, 0)
        
        L = laplacian(affinity, normed=True)
        eigenvalues, _ = eigh(L)
        
        # The number of clusters k is usually the number of zero eigenvalues (connected components)
        # or the index of the largest gap in the first few eigenvalues.
        # We look at the first 10 eigenvalues
        max_speakers = 10
        eigenvalues = eigenvalues[:max_speakers]
        diffs = np.diff(eigenvalues)
        
        # The gap is between lambda_k and lambda_{k+1}
        # We want the index k that maximizes the gap
        n_speakers = np.argmax(diffs) + 1
        
        print(f"Estimated number of speakers: {n_speakers}")
        
        # Fallback if estimation is weird (e.g. 1 speaker)
        if n_speakers < 2:
            print("Estimation returned < 2 speakers. Defaulting to 2.")
            n_speakers = 2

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
    # 8. Compute mean embeddings from filtered segments
    ##############################################
    print("Computing mean embeddings from high-quality segments...")
    speaker_mean_embeddings = {}
    for speaker_tag, filtered_emb_list in speaker_filtered_embeddings.items():
        speaker_mean_embeddings[speaker_tag] = np.mean(filtered_emb_list, axis=0)

    ##############################################
    # 9. Initialize Pinecone and store embeddings
    ##############################################
    print("Connecting to Pinecone...")
    pc = Pinecone(api_key=PINECONE_API_KEY)
    
    # Check if index exists, if not create it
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
    # 10. Store embeddings in Pinecone
    ##############################################
    print("Storing embeddings in Pinecone...")
    vectors_to_upsert = []
    
    for speaker_tag, mean_emb in speaker_mean_embeddings.items():
        # Create unique ID for this speaker
        # Convert numpy int to Python native int for Pinecone compatibility
        speaker_tag_int = int(speaker_tag)
        vector_id = f"speaker_{speaker_tag_int}_{os.path.basename(audio_path)}"
        
        # Get timestamps for this speaker's filtered segments
        filtered_timestamps = speaker_filtered_timestamps.get(speaker_tag, [])
        
        # Compute overall time range (earliest start, latest end)
        if filtered_timestamps:
            start_times = [ts[0] for ts in filtered_timestamps]
            end_times = [ts[1] for ts in filtered_timestamps]
            earliest_start = float(min(start_times))
            latest_end = float(max(end_times))
            # Format timestamps as strings for metadata (Pinecone prefers strings for metadata)
            timestamp_ranges = [f"{ts[0]:.2f}-{ts[1]:.2f}" for ts in filtered_timestamps]
        else:
            earliest_start = 0.0
            latest_end = 0.0
            timestamp_ranges = []
        
        # Metadata with speakerTag and timestamps (must be native Python types for Pinecone)
        metadata = {
            "speakerTag": speaker_tag_int,
            "startTime": earliest_start,
            "endTime": latest_end,
            "segmentCount": len(filtered_timestamps),
            "segments": ",".join(timestamp_ranges[:10])  # Store first 10 segments, comma-separated
        }
        
        vectors_to_upsert.append({
            "id": vector_id,
            "values": mean_emb.tolist(),
            "metadata": metadata
        })
        
        print(f"Prepared embedding for speaker {speaker_tag_int} (ID: {vector_id})")
    
    # Upsert in batches
    if vectors_to_upsert:
        print(f"\nAttempting to upsert {len(vectors_to_upsert)} vectors to Pinecone...")
        try:
            result = index.upsert(vectors=vectors_to_upsert)
            print(f"✓ Successfully stored {len(vectors_to_upsert)} speaker embeddings in Pinecone.")
            print(f"  Upsert result: {result}")
        except Exception as e:
            print(f"✗ ERROR storing embeddings in Pinecone: {e}")
            print(f"  Number of vectors attempted: {len(vectors_to_upsert)}")
            print(f"  First vector ID: {vectors_to_upsert[0]['id'] if vectors_to_upsert else 'N/A'}")
            print(f"  First vector dimension: {len(vectors_to_upsert[0]['values']) if vectors_to_upsert else 'N/A'}")
            raise
    else:
        print("✗ ERROR: No embeddings to store!")
        print(f"  Speaker mean embeddings count: {len(speaker_mean_embeddings)}")
        print(f"  Speaker filtered embeddings: {list(speaker_filtered_embeddings.keys())}")
        sys.exit(1)
    
    print(f"\n✓ Done! Stored {len(speaker_mean_embeddings)} speaker embeddings in Pinecone index '{INDEX_NAME}'.")

if __name__ == "__main__":
    main()

