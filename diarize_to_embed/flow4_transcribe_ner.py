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
import soundfile as sf
import json
import whisper
import spacy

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
    parser = argparse.ArgumentParser(description="Diarize + Transcribe + NER (Whisper + Spacy).")
    parser.add_argument("audio_path", type=str, help="Full path to the input audio file")
    parser.add_argument("--n_speakers", type=int, default=0, help="Number of speakers to find (default: 0 = auto-detect)")
    parser.add_argument("--model_size", type=str, default="base", help="Whisper model size (tiny, base, small, medium, large)")
    
    args = parser.parse_args()
    
    audio_path = args.audio_path
    n_speakers = args.n_speakers
    model_size = args.model_size
    
    if not os.path.exists(audio_path):
        print(f"Error: File not found at {audio_path}")
        sys.exit(1)

    print(f"Processing: {audio_path}")

    ##############################################
    # 1. Load audio
    ##############################################
    print("Loading audio...")
    
    # Check if input is .mov and convert if necessary
    if audio_path.lower().endswith('.mov'):
        print(f"Detected .mov file. Converting to temporary WAV format for processing...")
        temp_wav_path = audio_path.rsplit('.', 1)[0] + "_temp_converted.wav"
        
        try:
            # Convert .mov to .wav (16kHz mono) using ffmpeg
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
            print(f"Error converting .mov file: {e}")
            sys.exit(1)
        except Exception as e:
            print(f"Unexpected error during conversion: {e}")
            sys.exit(1)
    else:
        # Load directly if not .mov (librosa handles mp3, wav, flac, etc.)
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
    # NO MERGING - Process segments directly
    ##############################################
    print("Extracting embeddings (No minimum length limit)...")
    
    embeddings = []
    times = []
    
    for ts in tqdm(speech_ts):
        start_sample, end_sample = int(ts['start']), int(ts['end'])
        segment = wav[start_sample:end_sample]
        
        # Optional: Skip extremely short segments (< 0.2s) to avoid model errors
        if len(segment) < 0.2 * sr:
            continue
            
        # SpeechBrain expects tensor (batch, time)
        seg_tensor = torch.tensor(segment).unsqueeze(0)
        
        # encode_batch returns (batch, 1, embedding_dim)
        emb = spk_model.encode_batch(seg_tensor)
        emb = emb.squeeze().detach().cpu().numpy()
        
        embeddings.append(emb)
        times.append((start_sample/sr, end_sample/sr))
    
    if not embeddings:
        print("ERROR: No valid segments found.")
        sys.exit(1)
    
    print(f"Created {len(embeddings)} embeddings from VAD segments")

    embeddings = np.vstack(embeddings)
    print(f"Embeddings shape: {embeddings.shape}")
    
    embedding_dim = embeddings.shape[1]

    ##############################################
    # 5. Clustering (Spectral Clustering)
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
    speaker_indices = {}
    
    for idx, ((start, end), label, emb) in enumerate(zip(times, labels, embeddings)):
        speaker_tag = label
        speaker_segments.setdefault(speaker_tag, []).append((start, end))
        
        if speaker_tag not in speaker_embeddings:
            speaker_embeddings[speaker_tag] = []
            speaker_indices[speaker_tag] = []
        speaker_embeddings[speaker_tag].append(emb)
        speaker_indices[speaker_tag].append(idx)
    
    ##############################################
    # 7. Quality-based filtering
    ##############################################
    print("Applying quality-based filtering to select clean segments...")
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
        
        # Keep segments in the bottom 75th percentile (most distinct)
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
    # 8. Compute mean embeddings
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
    
    existing_indexes = [i.name for i in pc.list_indexes()]
    if INDEX_NAME not in existing_indexes:
        print(f"Creating Pinecone index '{INDEX_NAME}'...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=embedding_dim,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
    else:
        print(f"Using existing index '{INDEX_NAME}'.")
    
    index = pc.Index(INDEX_NAME)
    
    ##############################################
    # 10. Store embeddings in Pinecone
    ##############################################
    print("Storing embeddings in Pinecone...")
    vectors_to_upsert = []
    
    # Also generate full-length audio files for each speaker
    print("Generating full-length audio tracks for each speaker...")
    output_dir = os.path.dirname(audio_path)
    base_name = os.path.basename(audio_path).rsplit('.', 1)[0]
    
    for speaker_tag, mean_emb in speaker_mean_embeddings.items():
        speaker_tag_int = int(speaker_tag)
        vector_id = f"speaker_{speaker_tag_int}_{os.path.basename(audio_path)}"
        
        filtered_timestamps = speaker_filtered_timestamps.get(speaker_tag, [])
        
        # --- Generate Audio Track ---
        # Create a silent track of the same length as the original audio
        speaker_audio = np.zeros_like(wav)
        
        if filtered_timestamps:
            for start_sec, end_sec in filtered_timestamps:
                start_sample = int(start_sec * sr)
                end_sample = int(end_sec * sr)
                # Ensure we don't go out of bounds
                end_sample = min(end_sample, len(wav))
                start_sample = max(0, start_sample)
                
                if start_sample < end_sample:
                    speaker_audio[start_sample:end_sample] = wav[start_sample:end_sample]
            
            # Save the track
            out_filename = os.path.join(output_dir, f"{base_name}_speaker_{speaker_tag_int}.wav")
            sf.write(out_filename, speaker_audio, sr)
            print(f"Saved audio track: {out_filename}")

        # --- Prepare Pinecone Metadata ---
        if filtered_timestamps:
            start_times = [ts[0] for ts in filtered_timestamps]
            end_times = [ts[1] for ts in filtered_timestamps]
            earliest_start = float(min(start_times))
            latest_end = float(max(end_times))
            timestamp_ranges = [f"{ts[0]:.2f}-{ts[1]:.2f}" for ts in filtered_timestamps]
        else:
            earliest_start = 0.0
            latest_end = 0.0
            timestamp_ranges = []
        
        metadata = {
            "speakerTag": speaker_tag_int,
            "startTime": earliest_start,
            "endTime": latest_end,
            "segmentCount": len(filtered_timestamps),
            "segments": ",".join(timestamp_ranges[:10])
        }
        
        vectors_to_upsert.append({
            "id": vector_id,
            "values": mean_emb.tolist(),
            "metadata": metadata
        })
        
        print(f"Prepared embedding for speaker {speaker_tag_int} (ID: {vector_id})")
    
    if vectors_to_upsert:
        try:
            result = index.upsert(vectors=vectors_to_upsert)
            print(f"✓ Successfully stored {len(vectors_to_upsert)} speaker embeddings in Pinecone.")
        except Exception as e:
            print(f"✗ ERROR storing embeddings in Pinecone: {e}")
            raise
    else:
        print("✗ ERROR: No embeddings to store!")
        sys.exit(1)
    
    print(f"\n✓ Done! Stored {len(speaker_mean_embeddings)} speaker embeddings in Pinecone index '{INDEX_NAME}'.")

    ##############################################
    # 11. Transcription & NER
    ##############################################
    print(f"\nLoading Whisper model '{model_size}' for transcription...")
    whisper_model = whisper.load_model(model_size)
    
    print("Transcribing audio...")
    # Transcribe the whole file
    # Note: If we converted .mov to .wav, we should use the wav file path if possible, 
    # but here we only have 'wav' array in memory. Whisper needs a file path or array.
    # We can pass the 'wav' numpy array directly to whisper!
    # Whisper expects 16kHz audio, which 'wav' already is.
    
    # However, passing the array directly is faster than reloading the file.
    # Whisper expects float32 array.
    
    result = whisper_model.transcribe(wav.astype(np.float32))
    
    print(f"Transcription complete. Found {len(result['segments'])} segments.")
    
    print("Loading Spacy for NER...")
    nlp = spacy.load("en_core_web_sm")
    
    print("Processing segments for Speaker Mapping and NER...")
    
    final_output = []
    
    # Prepare diarization segments for quick lookup
    # List of (start, end, speaker_tag)
    diarization_segments = []
    for speaker_tag, timestamps in speaker_filtered_timestamps.items():
        for start, end in timestamps:
            diarization_segments.append((start, end, int(speaker_tag)))
    
    for segment in result['segments']:
        text = segment['text'].strip()
        start = segment['start']
        end = segment['end']
        
        # --- Speaker Mapping ---
        # Find which speaker has the most overlap with this transcript segment
        max_overlap = 0
        assigned_speaker = -1 # Unknown
        
        for d_start, d_end, d_speaker in diarization_segments:
            # Calculate overlap
            overlap_start = max(start, d_start)
            overlap_end = min(end, d_end)
            overlap_duration = max(0, overlap_end - overlap_start)
            
            if overlap_duration > max_overlap:
                max_overlap = overlap_duration
                assigned_speaker = d_speaker
        
        # --- NER Extraction ---
        doc = nlp(text)
        entities = []
        for ent in doc.ents:
            entities.append({
                "text": ent.text,
                "label": ent.label_
            })
        
        final_output.append({
            "start": start,
            "end": end,
            "speaker": assigned_speaker,
            "text": text,
            "entities": entities
        })
    
    # Export to JSON
    json_filename = os.path.join(output_dir, f"{base_name}_transcribed.json")
    with open(json_filename, "w") as f:
        json.dump(final_output, f, indent=2)
    
    print(f"Saved Transcribed & NER JSON: {json_filename}")

if __name__ == "__main__":
    main()
