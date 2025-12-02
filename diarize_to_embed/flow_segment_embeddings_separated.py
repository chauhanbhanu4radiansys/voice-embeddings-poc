"""
Flow for creating individual segment embeddings with source separation.
Uses source separation (Spleeter/Demucs) to separate overlapping speakers before diarization.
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
import tempfile
import shutil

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

def separate_sources_spleeter(audio_path, output_dir, stems=2):
    """
    Separate audio sources using Spleeter.
    stems=2: vocals + accompaniment
    stems=4: vocals + drums + bass + other
    """
    try:
        from spleeter.separator import Separator
        from spleeter.audio.adapter import AudioAdapter
    except ImportError:
        print("ERROR: Spleeter not installed. Install with: pip install spleeter")
        return None
    
    print(f"Separating audio sources using Spleeter ({stems}-stems)...")
    
    # Create separator
    separator = Separator(f'spleeter:{stems}stems')
    audio_adapter = AudioAdapter.default()
    
    # Load audio
    waveform, sample_rate = audio_adapter.load(audio_path)
    
    # Separate sources
    prediction = separator.separate(waveform)
    
    # Save separated sources
    separated_files = {}
    for stem_name, stem_audio in prediction.items():
        output_file = os.path.join(output_dir, f"{stem_name}.wav")
        audio_adapter.save(output_file, stem_audio, sample_rate)
        separated_files[stem_name] = output_file
        print(f"  Saved {stem_name}: {output_file}")
    
    return separated_files, sample_rate

def separate_sources_demucs(audio_path, output_dir, model='htdemucs_ft'):
    """
    Separate audio sources using Demucs (better quality than Spleeter).
    Uses the demucs package API for easier installation.
    Optimized with GPU support, lighter model, and chunked processing.
    """
    try:
        from demucs.pretrained import get_model
        from demucs.apply import apply_model
        import torchaudio
        import time
    except ImportError as e:
        print(f"ERROR: Demucs dependencies not available: {e}")
        print("Install with: pip install demucs")
        return None
    
    print(f"Separating audio sources using Demucs (model: {model})...")
    
    # Detect best available device (Option 1: GPU support)
    if torch.cuda.is_available():
        device = 'cuda'
        print(f"  Using GPU (CUDA) for faster processing")
    elif torch.backends.mps.is_available():
        device = 'mps'
        print(f"  Using GPU (MPS/Apple Silicon) for faster processing")
    else:
        device = 'cpu'
        print(f"  Using CPU (this may take a while for long audio files)")
    
    # Load Demucs model
    try:
        model_obj = get_model(model)
        model_obj.eval()
        if device != 'cpu':
            model_obj = model_obj.to(device)
            print(f"  Model loaded on {device}")
    except Exception as e:
        print(f"ERROR loading Demucs model: {e}")
        return None
    
    # Load audio using torchaudio (Demucs expects stereo format)
    try:
        wav, sr = torchaudio.load(audio_path)
        # Demucs requires stereo (2 channels), so duplicate if mono
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)  # Duplicate mono to stereo
        elif wav.shape[0] > 2:
            # If more than 2 channels, take first 2
            wav = wav[:2]
        # Ensure sample rate is 44100 (Demucs requirement)
        if sr != 44100:
            resampler = torchaudio.transforms.Resample(sr, 44100)
            wav = resampler(wav)
            sr = 44100
    except Exception as e:
        print(f"ERROR loading audio with torchaudio: {e}")
        # Fallback to librosa, but ensure stereo
        wav_np, sr = librosa.load(audio_path, sr=44100, mono=False)
        if len(wav_np.shape) == 1:
            # Mono: duplicate to stereo
            wav_np = np.vstack([wav_np, wav_np])
        elif wav_np.shape[0] > 2:
            # More than 2 channels: take first 2
            wav_np = wav_np[:2]
        wav = torch.from_numpy(wav_np).float()
    
    # Ensure wav is stereo [2, samples]
    if wav.shape[0] != 2:
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        else:
            wav = wav[:2]
    
    # Ensure wav is float32 and contiguous
    wav = wav.float()
    if not wav.is_contiguous():
        wav = wav.contiguous()
    
    # Move audio to device
    wav = wav.to(device)
    
    # Estimate processing time
    duration_sec = wav.shape[1] / sr
    print(f"  Processing {duration_sec:.1f}s audio...")
    
    # Separate sources with chunked processing (Option 3: segment_size parameter)
    # ALWAYS use segments to avoid getting stuck on long audio files
    print("  Running separation (this may take a while)...")
    start_time = time.time()
    with torch.no_grad():
        # Option 3: Use segment processing (REQUIRED for long audio to avoid getting stuck)
        # Processes audio in chunks instead of all at once
        # apply_model expects [batch, channels, samples] format
        # wav is [channels, samples], so we add batch dimension: [1, channels, samples]
        wav_batch = wav.unsqueeze(0)  # Shape: [1, 2, samples]
        
        # Adaptive segment length based on audio duration
        # Always use segments to prevent memory issues and getting stuck
        if duration_sec < 60:  # Less than 1 minute
            segment_length = 10.0
        elif duration_sec < 300:  # Less than 5 minutes
            segment_length = 15.0
        elif duration_sec < 600:  # Less than 10 minutes
            segment_length = 30.0
        else:  # Very long audio (>10 min)
            segment_length = 60.0  # Use 60-second chunks for very long audio
        
        print(f"  Processing in {segment_length}s segments (estimated {int(duration_sec/segment_length)} chunks)...")
        
        try:
            sources = apply_model(model_obj, wav_batch, device=device, segment=segment_length)
        except RuntimeError as e:
            # If segment processing fails, try with smaller segments
            error_msg = str(e).lower()
            if "shape" in error_msg or "size" in error_msg or "invalid" in error_msg or "memory" in error_msg:
                print(f"  Warning: Segment processing failed, trying with smaller segments (5s)...")
                try:
                    sources = apply_model(model_obj, wav_batch, device=device, segment=5.0)
                except RuntimeError as e2:
                    print(f"  ERROR: Separation failed even with small segments: {e2}")
                    raise
            else:
                raise
    
    elapsed = time.time() - start_time
    if elapsed > 0:
        speed_factor = duration_sec / elapsed
        print(f"  Separation completed in {elapsed:.1f}s ({speed_factor:.2f}x real-time)")
    
    # Move back to CPU for processing
    sources = sources.cpu()
    
    # Demucs returns: [batch, sources, channels, samples]
    # Sources: ['drums', 'bass', 'other', 'vocals'] for 4-stem models
    source_names = ['drums', 'bass', 'other', 'vocals']
    
    separated_files = {}
    for i, source_name in enumerate(source_names):
        if i >= sources.shape[1]:
            continue
            
        source_audio = sources[0][i].cpu()  # [channels, samples]
        
        # Convert to mono (take mean of channels)
        if source_audio.shape[0] > 1:
            source_audio = source_audio.mean(dim=0)
        else:
            source_audio = source_audio[0]
        
        # Convert to numpy
        source_audio_np = source_audio.numpy()
        
        # Resample to 16kHz for diarization
        if sr != 16000:
            source_audio_np = librosa.resample(source_audio_np, orig_sr=sr, target_sr=16000)
        
        output_file = os.path.join(output_dir, f"{source_name}.wav")
        import soundfile as sf
        sf.write(output_file, source_audio_np, 16000)
        separated_files[source_name] = output_file
        print(f"  Saved {source_name}: {output_file}")
    
    return separated_files, 16000

def main():
    parser = argparse.ArgumentParser(
        description="Create individual segment embeddings with source separation for overlapping speakers."
    )
    parser.add_argument("audio_path", type=str, help="Full path to the input audio/video file")
    parser.add_argument("--n_speakers", type=int, default=0, 
                       help="Number of speakers to find (default: 0 = auto-detect)")
    parser.add_argument("--min_segment_duration", type=float, default=2.0,
                       help="Minimum segment duration in seconds for filtering (default: 2.0)")
    parser.add_argument("--separator", type=str, default="demucs", choices=["spleeter", "demucs"],
                       help="Source separation method: spleeter or demucs (default: demucs)")
    parser.add_argument("--use_vocals_only", action="store_true", default=True,
                       help="Use only vocals track after separation (default: True)")
    parser.add_argument("--skip_separation", action="store_true", default=False,
                       help="Skip source separation and process original audio directly (faster but less accurate)")
    
    args = parser.parse_args()
    
    audio_path = args.audio_path
    n_speakers = args.n_speakers
    min_segment_duration = args.min_segment_duration
    
    if not os.path.exists(audio_path):
        print(f"Error: File not found at {audio_path}")
        sys.exit(1)

    print(f"Processing: {audio_path}")

    ##############################################
    # 1. Load and convert audio if needed
    ##############################################
    print("Loading audio...")
    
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
                "-ar", "44100",  # Higher sample rate for better separation
                "-ac", "2",  # Stereo for better separation
                "-loglevel", "error",
                temp_wav_path
            ]
            subprocess.run(cmd, check=True)
            print(f"Converted to {temp_wav_path}")
            temp_audio_file = temp_wav_path
            audio_to_separate = temp_wav_path
        except subprocess.CalledProcessError as e:
            print(f"Error converting {video_format} file: {e}")
            sys.exit(1)
    else:
        # Convert to WAV if needed for separation
        if not audio_path.lower().endswith('.wav'):
            temp_wav_path = audio_path.rsplit('.', 1)[0] + "_temp_converted.wav"
            try:
                cmd = [
                    "ffmpeg", "-y",
                    "-i", audio_path,
                    "-acodec", "pcm_s16le",
                    "-ar", "44100",
                    "-ac", "2",
                    "-loglevel", "error",
                    temp_wav_path
                ]
                subprocess.run(cmd, check=True)
                temp_audio_file = temp_wav_path
                audio_to_separate = temp_wav_path
            except:
                audio_to_separate = audio_path
        else:
            audio_to_separate = audio_path

    ##############################################
    # 2. Source Separation
    ##############################################
    print("\n" + "="*60)
    print("SOURCE SEPARATION")
    print("="*60)
    
    # Create temporary directory for separated sources
    temp_sep_dir = tempfile.mkdtemp(prefix="audio_separation_")
    print(f"Temporary separation directory: {temp_sep_dir}")
    
    separated_files = None
    separation_sr = None
    
    if args.separator == "spleeter":
        try:
            separated_files, separation_sr = separate_sources_spleeter(
                audio_to_separate, temp_sep_dir, stems=2
            )
        except Exception as e:
            print(f"ERROR with Spleeter: {e}")
            print("Falling back to direct processing without separation...")
            separated_files = None
    elif args.separator == "demucs":
        try:
            # Option 2: Use lighter model (htdemucs_ft is faster than htdemucs)
            separated_files, separation_sr = separate_sources_demucs(
                audio_to_separate, temp_sep_dir, model='htdemucs_ft'
            )
        except Exception as e:
            print(f"ERROR with Demucs: {e}")
            print("Falling back to direct processing without separation...")
            separated_files = None
    
    # Choose which track to process (only if separation was performed)
    if args.skip_separation:
        # Already set above
        pass
    elif separated_files and args.use_vocals_only:
        if 'vocals' in separated_files:
            audio_to_process = separated_files['vocals']
            print(f"\nUsing vocals track for diarization: {audio_to_process}")
        elif 'vocals.wav' in separated_files:
            audio_to_process = separated_files['vocals.wav']
            print(f"\nUsing vocals track for diarization: {audio_to_process}")
        else:
            # Fallback to first available track
            audio_to_process = list(separated_files.values())[0]
            print(f"\nUsing first available track: {audio_to_process}")
    elif separated_files:
        # Use all tracks or mix them
        audio_to_process = list(separated_files.values())[0]
        print(f"\nUsing first separated track: {audio_to_process}")
    else:
        # No separation available, use original
        audio_to_process = audio_to_separate
        print("\nProcessing original audio (no separation available)")

    ##############################################
    # 3. Load audio for processing
    ##############################################
    print("\nLoading audio for diarization...")
    wav, sr = librosa.load(audio_to_process, sr=16000, mono=True)

    ##############################################
    # 4. Silero VAD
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
        # Cleanup
        if temp_sep_dir and os.path.exists(temp_sep_dir):
            shutil.rmtree(temp_sep_dir)
        if temp_audio_file and os.path.exists(temp_audio_file):
            os.remove(temp_audio_file)
        sys.exit(0)

    ##############################################
    # 5. Load ECAPA-TDNN
    ##############################################
    print("Loading SpeechBrain ECAPA-TDNN model...")
    
    spk_model = SpeakerRecognition.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="pretrained_models/spkrec-ecapa-voxceleb", 
        run_opts={"device": "cpu"}
    )

    ##############################################
    # 6. Extract embeddings with 3-5 second segments
    ##############################################
    print("Extracting embeddings...")
    min_segment_duration_sec = 3.0
    max_segment_duration_sec = 5.0
    min_segment_length = int(min_segment_duration_sec * sr)
    max_segment_length = int(max_segment_duration_sec * sr)
    print(f"Merging consecutive segments to reach {min_segment_duration_sec}-{max_segment_duration_sec}s range...")
    
    embeddings = []
    times = []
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
        
        merged_length = sum(len(s) for s in current_segment_samples)
        
        if merged_length >= min_segment_length:
            if merged_length > max_segment_length:
                # Process up to 5 seconds, start fresh
                segments_to_process = current_segment_samples[:-1]
                if segments_to_process:
                    merged_segment = np.concatenate(segments_to_process)
                    seg_tensor = torch.tensor(merged_segment).unsqueeze(0)
                    emb = spk_model.encode_batch(seg_tensor)
                    emb = emb.squeeze().detach().cpu().numpy()
                    embeddings.append(emb)
                    end_sample_for_seg = current_start + sum(len(s) for s in segments_to_process)
                    times.append((current_start/sr, end_sample_for_seg/sr))
                
                current_segment_samples = [segment]
                current_start = start_sample
                current_end = end_sample
            else:
                # Normal case: 3-5 seconds
                merged_segment = np.concatenate(current_segment_samples)
                seg_tensor = torch.tensor(merged_segment).unsqueeze(0)
                emb = spk_model.encode_batch(seg_tensor)
                emb = emb.squeeze().detach().cpu().numpy()
                embeddings.append(emb)
                times.append((current_start/sr, current_end/sr))
                
                current_segment_samples = []
                current_start = None
                current_end = None
    
    # Handle remaining segments
    if current_segment_samples:
        merged_length = sum(len(s) for s in current_segment_samples)
        if merged_length >= 2.0 * sr:
            merged_segment = np.concatenate(current_segment_samples)
            seg_tensor = torch.tensor(merged_segment).unsqueeze(0)
            emb = spk_model.encode_batch(seg_tensor)
            emb = emb.squeeze().detach().cpu().numpy()
            embeddings.append(emb)
            times.append((current_start/sr, current_end/sr))
            print(f"Included final segment: {merged_length/sr:.2f}s")
    
    if not embeddings:
        print("ERROR: No valid segments found.")
        if temp_sep_dir and os.path.exists(temp_sep_dir):
            shutil.rmtree(temp_sep_dir)
        if temp_audio_file and os.path.exists(temp_audio_file):
            os.remove(temp_audio_file)
        sys.exit(1)
    
    print(f"Created {len(embeddings)} merged segments (>={min_segment_duration_sec}s each)")

    embeddings = np.vstack(embeddings)
    embedding_dim = embeddings.shape[1]

    ##############################################
    # 7. Spectral Clustering
    ##############################################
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
    # 8. Group segments and quality filtering
    ##############################################
    print("Grouping segments by speaker and computing quality scores...")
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
    
    print("Applying quality-based filtering...")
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
    print("\nConnecting to Pinecone...")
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
    print("Storing individual segment embeddings in Pinecone...")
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
            
            if duration < min_segment_duration:
                continue
            
            segment_counter[speaker_tag_int] += 1
            vector_id = str(uuid.uuid4())
            
            metadata = {
                "speakerTag": speaker_tag_int,
                "audioFile": os.path.basename(audio_path),
                "startTime": float(start_time),
                "endTime": float(end_time),
                "duration": float(duration),
                "segmentIndex": segment_counter[speaker_tag_int],
                "sourceSeparation": args.separator,
                "vocalsOnly": args.use_vocals_only
            }
            
            vectors_to_upsert.append({
                "id": vector_id,
                "values": emb.tolist(),
                "metadata": metadata
            })
            
            print(f"Prepared segment {segment_counter[speaker_tag_int]} for speaker {speaker_tag_int}: "
                  f"{start_time:.2f}s - {end_time:.2f}s (ID: {vector_id})")
    
    # Upsert in batches
    if vectors_to_upsert:
        try:
            print(f"\nUpserting {len(vectors_to_upsert)} segment embeddings...")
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
    print("\nCleaning up temporary files...")
    if temp_sep_dir and os.path.exists(temp_sep_dir):
        shutil.rmtree(temp_sep_dir)
        print(f"Removed temporary separation directory: {temp_sep_dir}")
    if temp_audio_file and os.path.exists(temp_audio_file):
        os.remove(temp_audio_file)
        print(f"Removed temporary audio file: {temp_audio_file}")
    
    total_segments = sum(len(emb_list) for emb_list in speaker_filtered_embeddings.values())
    print(f"\n✓ Done! Stored {len(vectors_to_upsert)} segment embeddings from {len(speaker_filtered_embeddings)} speakers "
          f"in Pinecone index '{INDEX_NAME}'.")

if __name__ == "__main__":
    main()

