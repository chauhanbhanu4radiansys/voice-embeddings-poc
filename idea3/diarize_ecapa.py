import torch
import functools
# Monkey-patch torch.load to default weights_only=False for SpeechBrain compatibility
torch.load = functools.partial(torch.load, weights_only=False)

import numpy as np
import librosa
from sklearn.cluster import SpectralClustering
from speechbrain.inference import SpeakerRecognition
import soundfile as sf
from tqdm import tqdm
import subprocess
import os
import argparse
import sys

def extract_snippet(infile, outfile, start, duration):
    cmd = [
        "ffmpeg", "-y",
        "-i", infile,
        "-ss", str(start),
        "-t", str(duration),
        "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        "-loglevel", "error",
        outfile
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

def main():
    parser = argparse.ArgumentParser(description="Diarize speakers using local SpeechBrain ECAPA model.")
    parser.add_argument("audio_path", type=str, help="Full path to the input audio file")
    parser.add_argument("--output_dir", type=str, default="snippets", help="Output directory")
    parser.add_argument("--n_speakers", type=int, default=0, help="Number of speakers to find (default: 0 = auto-detect)")
    
    args = parser.parse_args()
    
    audio_path = args.audio_path
    output_dir = args.output_dir
    n_speakers = args.n_speakers
    
    if not os.path.exists(audio_path):
        print(f"Error: File not found at {audio_path}")
        sys.exit(1)

    print(f"Processing: {audio_path}")

    ##############################################
    # 1. Load audio
    ##############################################
    print("Loading audio...")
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
    # 3. Load ECAPA (Auto-download from HF)
    ##############################################
    print("Loading SpeechBrain ECAPA model (auto-download)...")
    
    # We let SpeechBrain handle the download to ~/.cache/huggingface
    # This works because the model is public (no token needed)
    spk_model = SpeakerRecognition.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="pretrained_models/spkrec-ecapa-voxceleb", 
        run_opts={"device": "cpu"}
    )

    ##############################################
    # 4. Extract embeddings for each VAD speech chunk
    ##############################################
    print("Extracting embeddings...")
    embeddings = []
    times = []

    for ts in tqdm(speech_ts):
        start_sample, end_sample = int(ts['start']), int(ts['end'])
        segment = wav[start_sample:end_sample]

        # Skip very short segments (< 0.5s)
        if len(segment) < 8000:
            continue

        # SpeechBrain expects tensor (batch, time)
        seg_tensor = torch.tensor(segment).unsqueeze(0)
        
        # encode_batch returns (batch, 1, embedding_dim)
        emb = spk_model.encode_batch(seg_tensor)
        emb = emb.squeeze().detach().cpu().numpy()
        
        embeddings.append(emb)
        times.append((start_sample/sr, end_sample/sr))

    if not embeddings:
        print("No valid segments found.")
        sys.exit(0)

    embeddings = np.vstack(embeddings)
    print(f"Embeddings shape: {embeddings.shape}")

    ##############################################
    # 5. Spectral Clustering (best for ECAPA)
    ##############################################
    
    if n_speakers is None or n_speakers <= 0:
        print("Estimating number of speakers using Eigengap Analysis...")
        # Compute affinity matrix
        from sklearn.metrics.pairwise import cosine_similarity
        affinity = cosine_similarity(embeddings)
        
        # Compute Laplacian
        # L = D - A
        # Normalized: L = I - D^-1/2 * A * D^-1/2
        # We can use sklearn's spectral_clustering helper or just do it manually for the gap
        
        # Simple Eigengap on the affinity matrix directly (often works well for cosine sim)
        # Or better: use the eigenvalues of the graph laplacian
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
    # 6. Group segments by speaker
    ##############################################
    speaker_segments = {}
    for (start, end), label in zip(times, labels):
        speaker = f"SPEAKER_{label}"
        speaker_segments.setdefault(speaker, []).append((start, end))

    ##############################################
    # 7. Export snippets via ffmpeg
    ##############################################
    print(f"Exporting snippets to '{output_dir}'...")
    os.makedirs(output_dir, exist_ok=True)

    for spk, segments in speaker_segments.items():
        spk_dir = os.path.join(output_dir, spk)
        os.makedirs(spk_dir, exist_ok=True)
        for i, (s,e) in enumerate(segments):
            outfile = os.path.join(spk_dir, f"{spk}_{i:03d}.wav")
            extract_snippet(audio_path, outfile, s, e - s)

    print(f"Done! Check the '{output_dir}' folder.")

if __name__ == "__main__":
    main()
