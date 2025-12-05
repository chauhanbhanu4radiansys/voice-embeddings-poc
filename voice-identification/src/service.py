"""
Voice Identification Service
Core processing logic for speaker diarization and embedding storage/query.
"""
import torch
import functools
# Monkey-patch torch.load for SpeechBrain compatibility
torch.load = functools.partial(torch.load, weights_only=False)

# Apply torchaudio compatibility patch before importing speechbrain
# Patch is applied at handler level before importing this module

import numpy as np
import librosa
import os
import subprocess
import uuid
import tempfile
from sklearn.cluster import SpectralClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from speechbrain.pretrained import EncoderClassifier as SpeakerRecognition
from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm
from typing import Dict, Any, List, Tuple, Optional

# Helper functions imported at handler level to avoid circular imports


# Overlap detection function
def is_overlapped(segment_audio: np.ndarray, sr: int = 16000) -> bool:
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
        flatness = librosa.feature.spectral_flatness(S=S).mean()
        
        # 2. Harmonicity (single voices = more harmonic)
        harmonic = librosa.effects.harmonic(segment_audio)
        hnr_std = harmonic.std()
        
        # 3. Energy (two people talking = higher energy)
        energy = np.mean(segment_audio ** 2)
        
        # Thresholds (tuned for 16kHz audio)
        is_overlap = (flatness > 0.25) and (hnr_std < 0.01) and (energy > 0.01)
        
        return is_overlap
        
    except Exception as e:
        print(f"  Warning: Overlap detection failed for segment: {e}")
        return False


def score_segment_quality(embedding: np.ndarray, all_embeddings: np.ndarray, exclude_idx: Optional[int] = None) -> float:
    """Score segment quality based on distinctness."""
    similarities = cosine_similarity([embedding], all_embeddings)[0]
    
    if exclude_idx is not None:
        similarities = np.delete(similarities, exclude_idx)
    
    quality_score = np.max(similarities)
    return quality_score


def estimate_n_speakers_silhouette(embeddings: np.ndarray, max_speakers: int = 10) -> int:
    """Estimate the number of speakers using Silhouette Score."""
    print("Estimating number of speakers using Silhouette Score...")
    
    if len(embeddings) < 2:
        print("Not enough samples for clustering. Defaulting to 1 speaker.")
        return 1
    
    best_n = 2
    best_score = -1
    
    for k in range(2, min(max_speakers + 1, len(embeddings))):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)
        
        score = silhouette_score(embeddings, labels, metric='cosine')
        print(f"  k={k}: score={score:.4f}")
        
        if score > best_score:
            best_score = score
            best_n = k
            
    print(f"Best estimation: {best_n} speakers (score={best_score:.4f})")
    return best_n


def process_voice_identification(
    audio_file_path: str,
    pinecone_api_key: str,
    pinecone_index_name: str = "speakers",
    n_speakers: int = 0,
    min_segment_duration: float = 3.0,
    max_segment_duration: float = 5.0,
    audio_file_name: Optional[str] = None
) -> bool:
    """
    Process audio file: diarize speakers, detect overlaps, extract embeddings, store in Pinecone.
    
    Args:
        audio_file_path: Local path to audio/video file
        pinecone_api_key: Pinecone API key
        pinecone_index_name: Pinecone index name (default: "speakers")
        n_speakers: Number of speakers (0 = auto-detect)
        min_segment_duration: Minimum segment duration in seconds
        max_segment_duration: Maximum segment duration in seconds
        audio_file_name: Original filename for metadata
    
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        print(f"Processing: {audio_file_path}")
        print("="*60)
        print("FOSS OVERLAP DETECTION PIPELINE")
        print("="*60)
        
        # Load and convert audio if needed
        print("\n[Step 1] Loading audio...")
        temp_audio_file = None
        if audio_file_path.lower().endswith(('.mov', '.mp4')):
            video_format = '.mov' if audio_file_path.lower().endswith('.mov') else '.mp4'
            print(f"Detected {video_format} file. Converting to temporary WAV format...")
            temp_wav_path = os.path.join('/tmp', f"temp_converted_{uuid.uuid4().hex}.wav")
            
            cmd = [
                "ffmpeg", "-y",
                "-i", audio_file_path,
                "-acodec", "pcm_s16le",
                "-ar", "16000",
                "-ac", "1",
                "-loglevel", "error",
                temp_wav_path
            ]
            subprocess.run(cmd, check=True)
            temp_audio_file = temp_wav_path
            audio_to_process = temp_wav_path
        else:
            audio_to_process = audio_file_path
        
        wav, sr = librosa.load(audio_to_process, sr=16000, mono=True)
        print(f"Loaded audio: {len(wav)/sr:.2f}s at {sr}Hz")
        
        # VAD
        print("\n[Step 2] Running VAD (Silero)...")
        vad_model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True
        )
        (get_speech_timestamps, _, _, _, _) = utils
        
        wav_tensor = torch.tensor(wav)
        speech_ts = get_speech_timestamps(wav_tensor, vad_model, sampling_rate=16000)
        
        print(f"VAD detected {len(speech_ts)} speech segments.")
        if len(speech_ts) == 0:
            print("No speech detected.")
            if temp_audio_file and os.path.exists(temp_audio_file):
                os.remove(temp_audio_file)
            return False
        
        # Overlap Detection
        print("\n[Step 3] Detecting overlapping speakers using DSP...")
        clean_segments = []
        overlapped_segments = []
        
        for ts in tqdm(speech_ts, desc="Analyzing segments"):
            start_sample = int(ts['start'])
            end_sample = int(ts['end'])
            segment_audio = wav[start_sample:end_sample]
            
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
            return False
        
        # Merge segments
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
                    merged_segment = np.concatenate(current_segment_samples)
                    merged_segments.append((current_start, current_end, merged_segment))
                    current_segment_samples = []
                    current_start = None
                    current_end = None
        
        if current_segment_samples:
            merged_length = sum(len(s) for s in current_segment_samples)
            if merged_length >= 2.0 * sr:
                merged_segment = np.concatenate(current_segment_samples)
                merged_segments.append((current_start, current_end, merged_segment))
        
        print(f"Created {len(merged_segments)} merged segments")
        
        # Load ECAPA-TDNN
        print("\n[Step 5] Loading ECAPA-TDNN model...")
        spk_model = SpeakerRecognition.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="pretrained_models/spkrec-ecapa-voxceleb",
            run_opts={"device": "cpu"}
        )
        
        # Extract embeddings
        print("\n[Step 6] Extracting embeddings from clean segments...")
        embeddings = []
        times = []
        
        for start_sample, end_sample, segment_audio in tqdm(merged_segments, desc="Extracting embeddings"):
            seg_tensor = torch.tensor(segment_audio).unsqueeze(0)
            emb = spk_model.encode_batch(seg_tensor)
            emb = emb.squeeze().detach().cpu().numpy()
            embeddings.append(emb)
            times.append((start_sample/sr, end_sample/sr))
        
        if not embeddings:
            print("ERROR: No embeddings extracted.")
            if temp_audio_file and os.path.exists(temp_audio_file):
                os.remove(temp_audio_file)
            return False
        
        embeddings = np.vstack(embeddings)
        embedding_dim = embeddings.shape[1]
        print(f"Extracted {len(embeddings)} embeddings (dimension: {embedding_dim})")
        
        # Clustering
        print("\n[Step 7] Clustering speakers...")
        if n_speakers <= 0:
            n_speakers = estimate_n_speakers_silhouette(embeddings)
        
        clusterer = SpectralClustering(
            n_clusters=n_speakers,
            affinity='nearest_neighbors',
            assign_labels='kmeans',
            random_state=42
        )
        labels = clusterer.fit_predict(embeddings)
        
        # Quality filtering
        print("\n[Step 8] Applying quality filtering...")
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
                filtered_embeddings = emb_list
                filtered_timestamps = speaker_seg_times
            
            speaker_filtered_embeddings[speaker_tag] = filtered_embeddings
            speaker_filtered_timestamps[speaker_tag] = filtered_timestamps
        
        # Initialize Pinecone
        print("\n[Step 9] Connecting to Pinecone...")
        pc = Pinecone(api_key=pinecone_api_key)
        
        existing_indexes = [i.name for i in pc.list_indexes()]
        if pinecone_index_name not in existing_indexes:
            print(f"Creating Pinecone index '{pinecone_index_name}'...")
            pc.create_index(
                name=pinecone_index_name,
                dimension=embedding_dim,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1")
            )
            print(f"Index '{pinecone_index_name}' created successfully.")
        else:
            print(f"Using existing index '{pinecone_index_name}'.")
        
        index = pc.Index(pinecone_index_name)
        
        # Store embeddings
        print("\n[Step 10] Storing embeddings in Pinecone...")
        vectors_to_upsert = []
        segment_counter = {}
        
        audio_filename = audio_file_name or os.path.basename(audio_file_path)
        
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
                    "audioFile": audio_filename,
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
        
        if vectors_to_upsert:
            batch_size = 100
            total_stored = 0
            for i in range(0, len(vectors_to_upsert), batch_size):
                batch = vectors_to_upsert[i:i+batch_size]
                index.upsert(vectors=batch)
                total_stored += len(batch)
            
            print(f"✓ Successfully stored {total_stored} segment embeddings in Pinecone.")
        else:
            print("✗ ERROR: No embeddings to store!")
            if temp_audio_file and os.path.exists(temp_audio_file):
                os.remove(temp_audio_file)
            return False
        
        # Cleanup
        if temp_audio_file and os.path.exists(temp_audio_file):
            os.remove(temp_audio_file)
        
        print(f"\n✓ COMPLETE! Stored {len(vectors_to_upsert)} embeddings from {len(speaker_filtered_embeddings)} speakers")
        return True
        
    except Exception as e:
        print(f"✗ ERROR processing voice identification: {e}")
        import traceback
        traceback.print_exc()
        return False


def query_speakers(
    audio_file_path: str,
    pinecone_api_key: str,
    pinecone_index_name: str = "speakers",
    top_k: int = 10
) -> Dict[str, Any]:
    """
    Query Pinecone for similar speakers using an audio snippet.
    
    Args:
        audio_file_path: Local path to audio/video snippet
        pinecone_api_key: Pinecone API key
        pinecone_index_name: Pinecone index name (default: "speakers")
        top_k: Number of top results to return
    
    Returns:
        Dictionary with query results or error information
    """
    try:
        print(f"Processing audio snippet: {audio_file_path}")
        
        # Load audio
        print("Loading audio...")
        temp_audio_file = None
        if audio_file_path.lower().endswith(('.mov', '.mp4')):
            temp_wav_path = os.path.join('/tmp', f"temp_converted_{uuid.uuid4().hex}.wav")
            cmd = [
                "ffmpeg", "-y",
                "-i", audio_file_path,
                "-acodec", "pcm_s16le",
                "-ar", "16000",
                "-ac", "1",
                "-loglevel", "error",
                temp_wav_path
            ]
            subprocess.run(cmd, check=True)
            temp_audio_file = temp_wav_path
            audio_to_process = temp_wav_path
        else:
            audio_to_process = audio_file_path
        
        wav, sr = librosa.load(audio_to_process, sr=16000, mono=True)
        
        # Pad if too short
        min_length = 8000  # 0.5 seconds at 16kHz
        if len(wav) < min_length:
            wav = np.pad(wav, (0, min_length - len(wav)), mode='constant')
        
        # Extract embedding
        print("Extracting embedding from audio snippet...")
        spk_model = SpeakerRecognition.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="pretrained_models/spkrec-ecapa-voxceleb",
            run_opts={"device": "cpu"}
        )
        
        wav_tensor = torch.tensor(wav).unsqueeze(0)
        emb = spk_model.encode_batch(wav_tensor)
        emb = emb.squeeze().detach().cpu().numpy()
        
        print(f"Embedding extracted. Shape: {emb.shape}")
        
        # Query Pinecone
        print(f"Querying Pinecone index '{pinecone_index_name}' for top {top_k} similar speakers...")
        pc = Pinecone(api_key=pinecone_api_key)
        index = pc.Index(pinecone_index_name)
        
        query_result = index.query(
            vector=emb.tolist(),
            top_k=top_k,
            include_metadata=True
        )
        
        # Format results
        results = {
            "success": True,
            "matches": []
        }
        
        for match in query_result['matches']:
            results['matches'].append({
                "id": match['id'],
                "score": float(match['score']),
                "metadata": match.get('metadata', {})
            })
        
        # Cleanup
        if temp_audio_file and os.path.exists(temp_audio_file):
            os.remove(temp_audio_file)
        
        print(f"✓ Found {len(results['matches'])} similar speakers")
        return results
        
    except Exception as e:
        print(f"✗ ERROR querying speakers: {e}")
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "error": str(e),
            "matches": []
        }

