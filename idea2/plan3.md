import torch
import librosa
import numpy as np
import soundfile as sf
from sklearn.cluster import AgglomerativeClustering
from speechbrain.pretrained import SpeakerRecognition
import subprocess
import os
from tqdm import tqdm

#########################################
# 1. Load audio (16k mono recommended)
#########################################
audio_path = "input.wav"
audio, sr = librosa.load(audio_path, sr=16000, mono=True)

#########################################
# 2. Silero VAD
#########################################
vad_model, utils = torch.hub.load(
    repo_or_dir='snakers4/silero-vad',
    model='silero_vad',
    force_reload=False
)

(get_speech_timestamps, _, read_audio, _) = utils

speech_ts = get_speech_timestamps(audio, vad_model, sampling_rate=16000)

print("Detected speech segments:", len(speech_ts))

#########################################
# 3. Extract Speaker Embeddings (SpeechBrain ECAPA)
#########################################
spk_model = SpeakerRecognition.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    run_opts={"device": "cpu"}
)

embeddings = []
segment_bounds = []

for ts in tqdm(speech_ts):
    start, end = ts['start'], ts['end']

    segment_audio = audio[start:end]
    if len(segment_audio) < 16000:   # too short (<1s)
        continue

    sf.write("tmp_seg.wav", segment_audio, sr)
    emb = spk_model.encode_batch(torch.tensor([segment_audio]))
    emb = emb.squeeze().detach().cpu().numpy()

    embeddings.append(emb)
    segment_bounds.append((start, end))

embeddings = np.vstack(embeddings)
print("Embeddings shape:", embeddings.shape)

#########################################
# 4. Clustering into speakers
#########################################
clusterer = AgglomerativeClustering(
    n_clusters=None,
    distance_threshold=1.0  # tune this 0.8-1.5 depending on your audio
)

labels = clusterer.fit_predict(embeddings)
num_speakers = len(set(labels))

print("Identified Speakers:", num_speakers)

#########################################
# 5. Create speaker segments
#########################################
speaker_segments = {}
for (start, end), label in zip(segment_bounds, labels):
    spk = f"SPEAKER_{label}"
    speaker_segments.setdefault(spk, []).append((start / sr, end / sr))

#########################################
# 6. Export WAV snippets using ffmpeg
#########################################
os.makedirs("snippets", exist_ok=True)

def extract_snippet(infile, outfile, start, duration):
    cmd = [
        "ffmpeg", "-y",
        "-i", infile,
        "-ss", str(start),
        "-t", str(duration),
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        outfile
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

for spk, segments in speaker_segments.items():
    os.makedirs(f"snippets/{spk}", exist_ok=True)

    for i, (start, end) in enumerate(segments):
        duration = end - start
        outfile = f"snippets/{spk}/{spk}_{i:03d}.wav"
        extract_snippet(audio_path, outfile, start, duration)

print("All snippets exported to /snippets folder")
