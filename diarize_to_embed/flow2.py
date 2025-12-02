import torch
import functools
# Monkey-patch torch.load to default weights_only=False for SpeechBrain compatibility
torch.load = functools.partial(torch.load, weights_only=False)

import numpy as np
import librosa
from speechbrain.inference import SpeakerRecognition
from pinecone import Pinecone
import os
import argparse
import sys
from dotenv import load_dotenv

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "YOUR_KEY")
INDEX_NAME = "speakers"

def main():
    parser = argparse.ArgumentParser(description="Query Pinecone with audio snippet to find similar speakers using ECAPA-TDNN.")
    parser.add_argument("audio_path", type=str, help="Full path to the input audio file")
    parser.add_argument("--top_k", type=int, default=10, help="Number of top results to return (default: 10)")
    
    args = parser.parse_args()
    
    audio_path = args.audio_path
    top_k = args.top_k
    
    if not os.path.exists(audio_path):
        print(f"Error: File not found at {audio_path}")
        sys.exit(1)

    print(f"Processing audio snippet: {audio_path}")

    ##############################################
    # 1. Load audio
    ##############################################
    print("Loading audio...")
    wav, sr = librosa.load(audio_path, sr=16000, mono=True)
    
    # Ensure minimum length (pad if too short)
    min_length = 8000  # 0.5 seconds at 16kHz
    if len(wav) < min_length:
        print(f"Audio is too short ({len(wav)/sr:.2f}s), padding to {min_length/sr:.2f}s...")
        wav = np.pad(wav, (0, min_length - len(wav)), mode='constant')

    ##############################################
    # 2. Load ECAPA-TDNN model
    ##############################################
    print("Loading SpeechBrain ECAPA-TDNN model...")
    
    spk_model = SpeakerRecognition.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="pretrained_models/spkrec-ecapa-voxceleb", 
        run_opts={"device": "cpu"}
    )

    ##############################################
    # 3. Extract embedding from audio snippet
    ##############################################
    print("Extracting embedding from audio snippet...")
    
    # SpeechBrain expects tensor (batch, time)
    wav_tensor = torch.tensor(wav).unsqueeze(0)
    
    # encode_batch returns (batch, 1, embedding_dim)
    emb = spk_model.encode_batch(wav_tensor)
    emb = emb.squeeze().detach().cpu().numpy()
    
    print(f"Embedding extracted. Shape: {emb.shape}")

    ##############################################
    # 4. Query Pinecone
    ##############################################
    print(f"Connecting to Pinecone index '{INDEX_NAME}'...")
    pc = Pinecone(api_key=PINECONE_API_KEY)
    
    try:
        index = pc.Index(INDEX_NAME)
    except Exception as e:
        print(f"Error connecting to Pinecone index: {e}")
        print(f"Make sure the index '{INDEX_NAME}' exists and your API key is correct.")
        sys.exit(1)
    
    print(f"Querying Pinecone for top {top_k} similar speakers...")
    
    query_result = index.query(
        vector=emb.tolist(),
        top_k=top_k,
        include_metadata=True
    )
    
    ##############################################
    # 5. Display results
    ##############################################
    print("\n" + "="*60)
    print(f"Top {len(query_result['matches'])} Similar Speakers:")
    print("="*60)
    
    if len(query_result['matches']) == 0:
        print("No matches found in the index.")
        print("Make sure you have run flow1.py to populate the index.")
    else:
        for i, match in enumerate(query_result['matches'], 1):
            print(f"\n{i}. Vector ID: {match['id']}")
            print(f"   Similarity Score: {match['score']:.4f}")
            if match.get('metadata'):
                speaker_tag = match['metadata'].get('speakerTag', 'N/A')
                print(f"   Speaker Tag: {speaker_tag}")
                # Print any other metadata
                for key, value in match['metadata'].items():
                    if key != 'speakerTag':
                        print(f"   {key}: {value}")
    
    print("\n" + "="*60)
    print("Query completed!")

if __name__ == "__main__":
    main()

