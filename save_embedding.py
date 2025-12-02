import librosa
import numpy as np
import torch
from pyannote.audio import Model
from pinecone import Pinecone, ServerlessSpec
import os
from dotenv import load_dotenv

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "YOUR_KEY")
INDEX_NAME = "speakers"
HF_TOKEN = os.getenv("HF_TOKEN", "YOUR_HF_TOKEN")

# Load pyannote model
# Note: use_auth_token is deprecated in some versions of transformers/huggingface_hub, 
# but pyannote might still use it. If it fails, we might need to use `token=HF_TOKEN`.
# Keeping as per plan for now.
try:
    model = Model.from_pretrained("pyannote/embedding", use_auth_token=HF_TOKEN)
except TypeError:
    # Fallback for newer versions if needed, though pyannote.audio usually handles this.
    model = Model.from_pretrained("pyannote/embedding", token=HF_TOKEN)

model.eval()


def embed_audio(path, target_duration=10.0):
    # Load audio with 16k sampling rate
    audio, sr = librosa.load(path, sr=16000)

    num_samples_target = int(target_duration * sr)

    # If short, pad. if long, take center crop
    if len(audio) < num_samples_target:
        # Pad with zeros at the end
        audio = np.pad(audio, (0, num_samples_target - len(audio)), mode='constant')
    else:
        # Center crop
        start = (len(audio) // 2) - (num_samples_target // 2)
        audio = audio[start:start + num_samples_target]

    # Convert to tensor and add batch dimension
    audio_tensor = torch.tensor(audio).unsqueeze(0)

    with torch.no_grad():
        emb = model(audio_tensor)["embedding"].cpu().numpy().flatten()

    return emb.tolist()


pc = Pinecone(api_key=PINECONE_API_KEY)

# Check if index exists, if not create it
existing_indexes = [i.name for i in pc.list_indexes()]
if INDEX_NAME not in existing_indexes:
    pc.create_index(
        name=INDEX_NAME,
        dimension=512,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(INDEX_NAME)


def save_speaker(speaker_id, mp3_file):
    print(f"Processing {mp3_file} for speaker {speaker_id}...")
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

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Save speaker embedding to Pinecone.")
    parser.add_argument("speaker_id", type=str, help="Unique identifier for the speaker")
    parser.add_argument("audio_path", type=str, help="Path to the audio file (mp3, wav, etc.)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.audio_path):
        print(f"Error: File not found at {args.audio_path}")
    else:
        save_speaker(args.speaker_id, args.audio_path)
