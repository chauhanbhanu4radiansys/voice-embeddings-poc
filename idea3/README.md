# Offline Speaker Diarization (SpeechBrain ECAPA + Silero VAD)

This project implements a fully offline, CPU-friendly speaker diarization pipeline.
It uses **Silero VAD** for voice activity detection and a locally cloned **SpeechBrain ECAPA-TDNN** model for embeddings.

**No Hugging Face Token Required.**

## Prerequisites

1.  **Python 3.8+**
2.  **FFmpeg** installed on your system.
3.  **Git** (to clone the model).

## Setup

1.  Navigate to the `idea3` directory:
    ```bash
    cd idea3
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Model is already cloned** in `local_models/spkrec-ecapa-voxceleb`.
    If you need to re-download it manually:
    ```bash
    mkdir -p local_models
    git clone https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb local_models/spkrec-ecapa-voxceleb
    ```

## Usage

Run the `diarize_ecapa.py` script:

```bash
python diarize_ecapa.py /path/to/your/audio_file.mp3
```

### Options

*   `--n_speakers`: Number of speakers to detect (default: 2).
    *   Since we use Spectral Clustering, specifying the number of speakers usually gives better results than thresholding.
*   `--output_dir`: Custom output folder (default: `snippets`).

```bash
python diarize_ecapa.py /path/to/audio.mp3 --n_speakers 2
```

## Output

The script creates folders for each speaker:

```
snippets/
├── SPEAKER_0/
│   ├── SPEAKER_0_000.wav
│   └── ...
├── SPEAKER_1/
│   ├── SPEAKER_1_000.wav
│   └── ...
```
