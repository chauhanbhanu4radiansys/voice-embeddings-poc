import torch
import librosa
import numpy as np
import soundfile as sf
from resemblyzer import VoiceEncoder, preprocess_wav
from sklearn.cluster import AgglomerativeClustering
import subprocess
import os
from tqdm import tqdm

#########################################
# 1. Load & preprocess audio
#########################################
audio_path = "input.wav"
wav, sr = librosa.load(audio_path, sr=16000, mono=True)

#########################################
# 2. Silero VAD
#########################################
vad_model, utils = torch.hub.load(
    repo_or_dir='snakers4/silero-vad',
    model='silero_vad',
    force_reload=False
)

(get_speech_timestamps, save_audio, read_audio, VADIterator) = utils

speech_ts = get_speech_timestamps(wav, vad_model, sampling_rate=16000)
print("Detected speech segments:", len(speech_ts))

#########################################
# 3. Speaker Embeddings (Resemblyzer)
#########################################
encoder = VoiceEncoder()

embeddings = []
segment_times = []

for ts in tqdm(speech_ts):
    start, end = ts['start'], ts['end']

    seg = wav[start:end]
    if len(seg) < 16000:  # skip <1 sec
        continue

    emb = encoder.embed_utterance(seg)
    embeddings.append(emb)
    segment_times.append((start / sr, end / sr))

embeddings = np.vstack(embeddings)
print("Embedding shape:", embeddings.shape)

#########################################
# 4. Cluster speakers
#########################################
clusterer = AgglomerativeClustering(
    n_clusters=None,
    distance_threshold=0.8  # tune 0.6–1.2
)

labels = clusterer.fit_predict(embeddings)
num_speakers = len(set(labels))
print("Identified speakers:", num_speakers)

#########################################
# 5. Group segments by speaker
#########################################
speaker_segments = {}
for (start, end), spk in zip(segment_times, labels):
    speaker_segments.setdefault(f"SPEAKER_{spk}", []).append((start, end))

#########################################
# 6. Export snippets via FFmpeg
#########################################
outdir = "snippets"
os.makedirs(outdir, exist_ok=True)

def extract_snippet(start, end, outfile):
    duration = end - start
    cmd = [
        "ffmpeg", "-y",
        "-i", audio_path,
        "-ss", str(start),
        "-t", str(duration),
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        outfile
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

for spk, segments in speaker_segments.items():
    os.makedirs(f"{outdir}/{spk}", exist_ok=True)

    for i, (start, end) in enumerate(segments):
        outfile = f"{outdir}/{spk}/{spk}_{i:03d}.wav"
        extract_snippet(start, end, outfile)

print("Done. Snippets saved in /snippets")
