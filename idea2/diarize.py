import torch
import librosa
import numpy as np
import soundfile as sf
from resemblyzer import VoiceEncoder, preprocess_wav
from sklearn.cluster import AgglomerativeClustering
import subprocess
import os
from tqdm import tqdm
import argparse
import sys

def extract_snippet(infile, outfile, start, duration):
    cmd = [
        "ffmpeg", "-y",
        "-i", infile,
        "-ss", str(start),
        "-t", str(duration),
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        "-loglevel", "error",
        outfile
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

def main():
    parser = argparse.ArgumentParser(description="Diarize speakers from an audio file using Resemblyzer.")
    parser.add_argument("audio_path", type=str, help="Full path to the input audio file (mp3, wav, etc.)")
    parser.add_argument("--output_dir", type=str, default="snippets", help="Directory to save speaker snippets")
    parser.add_argument("--threshold", type=float, default=0.8, help="Clustering distance threshold (default: 0.8)")
    
    args = parser.parse_args()
    
    audio_path = args.audio_path
    output_dir = args.output_dir
    
    if not os.path.exists(audio_path):
        print(f"Error: File not found at {audio_path}")
        sys.exit(1)

    print(f"Processing: {audio_path}")

    #########################################
    # 1. Load & preprocess audio
    #########################################
    print("Loading audio...")
    # Resemblyzer's preprocess_wav loads audio and resamples to 16k, normalizes volume, etc.
    # But we also need the full audio for VAD and extraction.
    # Let's use librosa to load it as we need it for VAD timestamps.
    wav, sr = librosa.load(audio_path, sr=16000, mono=True)

    #########################################
    # 2. Silero VAD
    #########################################
    print("Running VAD (Voice Activity Detection)...")
    vad_model, utils = torch.hub.load(
        repo_or_dir='snakers4/silero-vad',
        model='silero_vad',
        force_reload=False,
        trust_repo=True
    )

    # Unpack utils (handling the 5 return values correctly)
    (get_speech_timestamps, save_audio, read_audio, VADIterator, collect_chunks) = utils

    # get_speech_timestamps expects a tensor
    wav_tensor = torch.tensor(wav)
    speech_ts = get_speech_timestamps(wav_tensor, vad_model, sampling_rate=16000)

    print(f"Detected {len(speech_ts)} speech segments.")
    
    if len(speech_ts) == 0:
        print("No speech detected. Exiting.")
        sys.exit(0)

    #########################################
    # 3. Speaker Embeddings (Resemblyzer)
    #########################################
    print("Loading VoiceEncoder (Resemblyzer)...")
    encoder = VoiceEncoder()

    embeddings = []
    segment_times = []

    print("Extracting embeddings...")
    for ts in tqdm(speech_ts):
        start_sample, end_sample = ts['start'], ts['end']
        
        # Ensure indices are ints
        start_sample = int(start_sample)
        end_sample = int(end_sample)

        seg = wav[start_sample:end_sample]
        
        # Skip very short segments (< 0.5s)
        if len(seg) < 8000: 
            continue

        # Resemblyzer embed_utterance takes a numpy array
        # It handles preprocessing internally if needed, but we already have 16k mono audio.
        # We can pass preprocess_wav=False if we are sure, but default is safe.
        emb = encoder.embed_utterance(seg)
        embeddings.append(emb)
        segment_times.append((start_sample / sr, end_sample / sr))

    if not embeddings:
        print("No valid speech segments found after filtering.")
        sys.exit(0)

    embeddings = np.vstack(embeddings)
    print(f"Embeddings shape: {embeddings.shape}")

    #########################################
    # 4. Cluster speakers
    #########################################
    print(f"Clustering with threshold {args.threshold}...")
    clusterer = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=args.threshold,
        metric="cosine",
        linkage="average"
    )

    labels = clusterer.fit_predict(embeddings)
    num_speakers = len(set(labels))

    print(f"Identified {num_speakers} unique speakers.")

    #########################################
    # 5. Group segments by speaker
    #########################################
    speaker_segments = {}
    for (start, end), spk in zip(segment_times, labels):
        speaker_segments.setdefault(f"SPEAKER_{spk}", []).append((start, end))

    #########################################
    # 6. Export snippets via FFmpeg
    #########################################
    print(f"Exporting snippets to '{output_dir}'...")
    os.makedirs(output_dir, exist_ok=True)

    for spk, segments in speaker_segments.items():
        spk_dir = os.path.join(output_dir, spk)
        os.makedirs(spk_dir, exist_ok=True)

        for i, (start_sec, end_sec) in enumerate(segments):
            outfile = os.path.join(spk_dir, f"{spk}_{i:03d}.wav")
            extract_snippet(audio_path, outfile, start_sec, end_sec - start_sec)

    print(f"Done! Check the '{output_dir}' folder.")

if __name__ == "__main__":
    main()
