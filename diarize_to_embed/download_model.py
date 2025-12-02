#!/usr/bin/env python3
"""
Download SpeechBrain ECAPA-TDNN model files from HuggingFace.
"""
from huggingface_hub import hf_hub_download
import os
import sys

def download_model_files():
    repo_id = 'speechbrain/spkrec-ecapa-voxceleb'
    local_dir = 'pretrained_models/spkrec-ecapa-voxceleb'
    
    # Create directory
    os.makedirs(local_dir, exist_ok=True)
    
    # Required files
    required_files = [
        'hyperparams.yaml',
        'embedding_model.ckpt',
        'mean_var_norm_emb.ckpt',
        'classifier.ckpt'
    ]
    
    # Optional files (try both variants)
    optional_files = [
        'label_encoder.txt',  # Try .txt first (as per hyperparams.yaml)
        'label_encoder.ckpt'  # Fallback to .ckpt
    ]
    
    # Download required files
    print("Downloading required model files...")
    for filename in required_files:
        try:
            print(f"Downloading {filename}...")
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=local_dir
            )
            print(f"✓ Downloaded {filename}")
        except Exception as e:
            print(f"✗ Error downloading {filename}: {e}")
            sys.exit(1)
    
    # Download optional label encoder (try both variants)
    print("\nDownloading label encoder...")
    label_downloaded = False
    for filename in optional_files:
        try:
            print(f"Trying {filename}...")
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=local_dir
            )
            print(f"✓ Downloaded {filename}")
            label_downloaded = True
            break
        except Exception as e:
            print(f"  {filename} not found, trying next...")
            continue
    
    if not label_downloaded:
        print("⚠ Warning: Could not download label_encoder file")
        print("  This may be okay if not needed for inference")
    
    print("\n✓ Model files downloaded successfully!")
    
    # List downloaded files
    print("\nDownloaded files:")
    for file in os.listdir(local_dir):
        filepath = os.path.join(local_dir, file)
        size = os.path.getsize(filepath)
        print(f"  {file}: {size / (1024*1024):.2f} MB")

if __name__ == '__main__':
    download_model_files()

