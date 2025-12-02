import librosa
import numpy as np
import torch
from pyannote.audio import Model
from pinecone import Pinecone
import os
from dotenv import load_dotenv

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "YOUR_KEY")
INDEX_NAME = "speakers"
HF_TOKEN = os.getenv("HF_TOKEN", "YOUR_HF_TOKEN")

try:
    model = Model.from_pretrained("pyannote/embedding", use_auth_token=HF_TOKEN)
except TypeError:
    model = Model.from_pretrained("pyannote/embedding", token=HF_TOKEN)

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
    print(f"Recognizing speaker from {mp3_file}...")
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

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Recognise speaker from audio file.")
    parser.add_argument("audio_path", type=str, help="Path to the audio file (mp3, wav, etc.)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.audio_path):
        print(f"Error: File not found at {args.audio_path}")
    else:
        recognise(args.audio_path)
