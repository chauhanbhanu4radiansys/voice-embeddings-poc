### ✅ You can use SpeechBrain ECAPA **without HF token**

as long as you **download the model manually once** (no token required because these models are *not gated*).

Then you load ECAPA **from a local folder**, completely offline.

This avoids:

* ❌ HF token
* ❌ gated models
* ❌ pyannote
* ❌ nemo
* ❌ cloud calls

And still gives you **top-tier CPU-friendly diarization**.

---

# ⭐ FINAL PIPELINE (Fully Offline, CPU-Only, No token)

### 1) Silero VAD

### 2) SpeechBrain ECAPA (local)

### 3) Spectral Clustering

### 4) Merge segments

### 5) Export snippets

### 6) (Optional) Whisper transcript assigned to speaker labels

This performs almost as well as pyannote, but without violating your constraints.

---

# 🟦 STEP 1 — Download SpeechBrain ECAPA LOCALLY (no token needed)

Run once:

```bash
git clone https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb
```

This repository is **public**, **not gated**, and **requires no token**.

---

# 🟦 STEP 2 — Load the ECAPA model from LOCAL DIR inside SpeechBrain

```python
from speechbrain.pretrained import SpeakerRecognition

spk_model = SpeakerRecognition.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="local_ecapa",   # local path
    use_auth_token=False,    # ensure no token
    run_opts={"device": "cpu"}  
)
```

To load offline, do:

```python
spk_model = SpeakerRecognition.from_hparams(
    source="local_models/spkrec-ecapa-voxceleb",
    savedir="local_models/spkrec-ecapa-voxceleb",
    run_opts={"device": "cpu"}
)
```

Where `local_models/spkrec-ecapa-voxceleb` is where you cloned HF repo.

---

# 🟩 STEP 3 — Complete CPU-Only Diarization Code (Silero + ECAPA + Clustering)

This is the **best working pipeline you can build** without pyannote/nemo/HF token.

```python
import torch
import numpy as np
import librosa
from sklearn.cluster import SpectralClustering
from speechbrain.pretrained import SpeakerRecognition
import soundfile as sf
from tqdm import tqdm
import subprocess
import os

##############################################
# 1. Load audio
##############################################
audio_path = "input.wav"
wav, sr = librosa.load(audio_path, sr=16000, mono=True)

##############################################
# 2. Silero VAD (public, no token)
##############################################
vad_model, utils = torch.hub.load(
    repo_or_dir="snakers4/silero-vad",
    model="silero_vad",
    force_reload=False
)
(get_speech_timestamps, _, read_audio, _) = utils

speech_ts = get_speech_timestamps(wav, vad_model, sampling_rate=16000)

##############################################
# 3. Load ECAPA locally (NO HF TOKEN)
##############################################
spk_model = SpeakerRecognition.from_hparams(
    source="local_models/spkrec-ecapa-voxceleb",
    savedir="local_models/spkrec-ecapa-voxceleb",
    run_opts={"device": "cpu"}
)

##############################################
# 4. Extract embeddings for each VAD speech chunk
##############################################
embeddings = []
times = []

for ts in tqdm(speech_ts):
    start, end = ts['start'], ts['end']
    segment = wav[start:end]

    if len(segment) < sr * 0.8:
        continue

    sf.write("tmp.wav", segment, sr)
    emb = spk_model.encode_batch(torch.tensor([segment])).squeeze().numpy()
    
    embeddings.append(emb)
    times.append((start/sr, end/sr))

embeddings = np.vstack(embeddings)

##############################################
# 5. Spectral Clustering (best for ECAPA)
##############################################
num_speakers = 2  # or detect automatically

clusterer = SpectralClustering(
    n_clusters=num_speakers,
    affinity='nearest_neighbors',
    assign_labels='kmeans'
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
os.makedirs("snippets", exist_ok=True)

def extract_snippet(start, end, outfile):
    duration = end - start
    cmd = [
        "ffmpeg", "-y",
        "-i", audio_path,
        "-ss", str(start),
        "-t", str(duration),
        "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        outfile
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

for spk, segments in speaker_segments.items():
    os.makedirs(f"snippets/{spk}", exist_ok=True)
    for i, (s,e) in enumerate(segments):
        extract_snippet(s,e,f"snippets/{spk}/{spk}_{i:03d}.wav")

print("Done.")
```

---

# 🟩 Why This Pipeline Works Well

### ✔ ECAPA (SpeechBrain) is state-of-the-art

Better embeddings than Resemblyzer.

### ✔ No HF token required

You downloaded the repo manually.

### ✔ No pyannote

No pyannote models or pipelines.

### ✔ No NeMo

Avoids NVIDIA dependencies.

### ✔ Fully offline

All model weights local.

### ✔ CPU friendly

ECAPA computes embeddings efficiently on CPU.

### ✔ Spectral clustering improves speaker separation

Agglomerative often merges speakers; spectral works better.
