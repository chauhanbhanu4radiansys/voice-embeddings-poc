# Custom Speaker Diarization (Resemblyzer + Silero VAD)

This project implements a custom speaker diarization pipeline using **Silero VAD** for voice activity detection and **Resemblyzer** for speaker embeddings. 

**No Hugging Face Token Required.**

## Prerequisites

1.  **Python 3.8+**
2.  **FFmpeg** installed on your system.
    *   Mac: `brew install ffmpeg`
    *   Linux: `sudo apt install ffmpeg`

## Installation

1.  Navigate to the `idea2` directory:
    ```bash
    cd idea2
    ```

2.  Install the required Python dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

Run the `diarize.py` script with the full path to your audio file.

```bash
python diarize.py /path/to/your/audio_file.mp3
```

### Options

*   `--output_dir`: Specify a custom output directory (default: `snippets`).
*   `--threshold`: Adjust the clustering threshold (default: `0.8`). 
    *   Lower (e.g., 0.6) = stricter matching (more speakers).
    *   Higher (e.g., 1.0) = looser matching (fewer speakers).

```bash
python diarize.py /path/to/audio.mp3 --output_dir my_snippets --threshold 0.7
```

## Output

The script will create a folder structure like this:

```
snippets/
├── SPEAKER_0/
│   ├── SPEAKER_0_000.wav
│   ├── SPEAKER_0_001.wav
│   └── ...
├── SPEAKER_1/
│   ├── SPEAKER_1_000.wav
│   └── ...
```

Each folder corresponds to a unique speaker identified in the audio.
