Got it — you want to **force/ensure that only a 10-second chunk of audio** is used for creating embeddings.

This is a **good practice** because pyannote embeddings work best with
**5–10 seconds** of clean single-speaker audio.

Below is updated code that:

1. **Loads MP3**
2. **Extracts exactly the middle 10 seconds**
3. **Creates the embedding**
4. Works exactly the same with Pinecone or any vector DB

---

# ✅ **Updated Embedding Function Using 10 Seconds Only**

I will give you the updated embed function, and then provide the full updated pipeline.

---

# 🔥 **Updated embed_audio() — Extract EXACT 10 Seconds**

```python
def embed_audio(path, target_duration=10.0):
    audio, sr = librosa.load(path, sr=16000)

    num_samples_target = int(target_duration * sr)

    # If the audio is shorter, pad with zeros
    if len(audio) < num_samples_target:
        pad_length = num_samples_target - len(audio)
        audio = np.pad(audio, (0, pad_length), mode='constant')
    else:
        # Extract the middle 10 sec
        start = (len(audio) // 2) - (num_samples_target // 2)
        end = start + num_samples_target
        audio = audio[start:end]

    audio_tensor = torch.tensor(audio).unsqueeze(0)

    with torch.no_grad():
        embedding = model(audio_tensor)["embedding"].cpu().numpy().flatten()

    return embedding.tolist()
```

---

# 📄 **Complete Updated Script 1 — save_embedding.py**

```python
import librosa
import numpy as np
import torch
from pyannote.audio import Model
from pinecone import Pinecone, ServerlessSpec

PINECONE_API_KEY = "YOUR_KEY"
INDEX_NAME = "speakers"
HF_TOKEN = "YOUR_HF_TOKEN"

# Load pyannote model
model = Model.from_pretrained("pyannote/embedding", use_auth_token=HF_TOKEN)
model.eval()


def embed_audio(path, target_duration=10.0):
    audio, sr = librosa.load(path, sr=16000)

    num_samples_target = int(target_duration * sr)

    # If short, pad. if long, take center crop
    if len(audio) < num_samples_target:
        audio = np.pad(audio, (0, num_samples_target - len(audio)), mode='constant')
    else:
        start = (len(audio) // 2) - (num_samples_target // 2)
        audio = audio[start:start + num_samples_target]

    audio_tensor = torch.tensor(audio).unsqueeze(0)

    with torch.no_grad():
        emb = model(audio_tensor)["embedding"].cpu().numpy().flatten()

    return emb.tolist()


pc = Pinecone(api_key=PINECONE_API_KEY)

if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=512,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(INDEX_NAME)


def save_speaker(speaker_id, mp3_file):
    vec = embed_audio(mp3_file)
    metadata = {
        "speaker_id": speaker_id,
        "audio_path": mp3_file,
        "duration_used": "10_sec"
    }

    index.upsert([
        {"id": speaker_id, "values": vec, "metadata": metadata}
    ])

    print("Saved speaker:", speaker_id)


# save_speaker("speaker1", "john.mp3")
```

---

# 📄 **Complete Updated Script 2 — recognise_speaker.py**

```python
import librosa
import numpy as np
import torch
from pyannote.audio import Model
from pinecone import Pinecone

PINECONE_API_KEY = "YOUR_KEY"
INDEX_NAME = "speakers"
HF_TOKEN = "YOUR_HF_TOKEN"

model = Model.from_pretrained("pyannote/embedding", use_auth_token=HF_TOKEN)
model.eval()


def embed_audio(path, target_duration=10.0):
    audio, sr = librosa.load(path, sr=16000)

    num_samples_target = int(target_duration * sr)

    # Pad or center-crop
    if len(audio) < num_samples_target:
        audio = np.pad(audio, (0, num_samples_target - len(audio)), mode='constant')
    else:
        start = (len(audio) // 2) - (num_samples_target // 2)
        audio = audio[start:start + num_samples_target]

    audio_tensor = torch.tensor(audio).unsqueeze(0)

    with torch.no_grad():
        emb = model(audio_tensor)["embedding"].cpu().numpy().flatten()

    return emb.tolist()


pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(INDEX_NAME)


def recognise(mp3_file):
    vec = embed_audio(mp3_file)

    result = index.query(
        vector=vec,
        top_k=1,
        include_metadata=True
    )

    if len(result["matches"]) == 0:
        print("No match found")
        return None

    match = result["matches"][0]

    print("Predicted Speaker:", match["metadata"]["speaker_id"])
    print("Similarity Score:", match["score"])

    return match["metadata"]["speaker_id"]


# recognise("unknown.mp3")
```

---

# 🎯 **Why Use 10 Seconds?**

Because:

* pyannote embeddings stabilize after **5–10 seconds**
* too short audio (1–3 sec) → weak embedding → poor recognition
* too long audio → unnecessary computation, may include noise/silence
* center-crop removes silence and music intros/outros

Perfect balance = **10 seconds middle crop**.

---

# 🧠 Want Even Higher Accuracy?

I can help you add:

✔ Multi-sample embeddings per speaker
✔ Mean-pooled embeddings
✔ Threshold calibration
✔ Whisper transcript alignment (removing silent regions)
✔ Noise reduction before embedding

Just tell me!
