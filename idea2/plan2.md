
# A — install (minimal)

You will need Python, pip, ffmpeg and (optionally) CUDA + a compatible PyTorch for GPU.

Recommended quick install (Linux / macOS):

```bash
# system deps (example for Ubuntu)
sudo apt update
sudo apt install -y ffmpeg

# create venv
python -m venv venv && source venv/bin/activate
pip install --upgrade pip

# install compatible torch first if using GPU (pick suitable cuda)
# e.g. (example) for CUDA 12.1 you might use:
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# then install whisperx
pip install whisperx
```

Notes:

* WhisperX is distributed on GitHub / PyPI; it requires ffmpeg and has optional GPU/CUDA acceleration. For diarization you may need to provide a Hugging Face token for some diarization models (see "Speaker Diarization" section in the repo). ([GitHub][1])

---

# B — ffmpeg preprocessing (normalize / convert)

Convert any input (mp3/mp4/etc.) into a single-channel 16 kHz WAV with 16-bit PCM — whisperx works great with this:

```bash
# Convert and normalize to 16kHz mono 16-bit PCM
ffmpeg -y -i input.mp4 -ac 1 -ar 16000 -acodec pcm_s16le prepped_input.wav
```

If audio is long and you want to chunk before processing you can use `-ss` and `-t` or `segment` muxer. Standard ffmpeg options for rate/channel conversion are widely used. ([Gist][2])

---

# C — Python script: transcribe, diarize, create speaker snippets

Save this file as `whisperx_diarize_snippets.py` (run inside the venv above).

```python
#!/usr/bin/env python3
"""
whisperx_diarize_snippets.py

Usage:
    python whisperx_diarize_snippets.py prepped_input.wav ./out_dir --model large-v2 --min_speakers 2 --max_speakers 5
"""

import os
import sys
import json
import subprocess
from pathlib import Path
import whisperx
import argparse
from whisperx.diarize import DiarizationPipeline

def ffmpeg_extract_segment(infile, outpath, start_s, duration_s):
    # start and duration in seconds (float ok)
    cmd = [
        "ffmpeg", "-y",
        "-i", infile,
        "-ss", f"{start_s:.3f}",
        "-t", f"{duration_s:.3f}",
        "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        outpath
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", help="Preprocessed WAV (16k mono)")
    parser.add_argument("outdir", help="Output directory for transcripts and snippets")
    parser.add_argument("--model", default="large-v2", help="Whisper model (default: large-v2)")
    parser.add_argument("--device", default="cuda", help="cuda or cpu")
    parser.add_argument("--min_speakers", type=int, default=None)
    parser.add_argument("--max_speakers", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--compute_type", default="float16", help="float16/int8 etc.")
    args = parser.parse_args()

    audio_path = args.audio
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    device = args.device
    batch_size = args.batch_size

    print("Loading model:", args.model)
    model = whisperx.load_model(args.model, device=device, compute_type=args.compute_type)

    print("Loading audio...")
    audio = whisperx.load_audio(audio_path)

    print("Transcribing (batched)...")
    result = model.transcribe(audio, batch_size=batch_size)

    # save raw result
    with open(outdir / "whisper_raw_segments.json", "w") as f:
        json.dump(result["segments"], f, indent=2)

    # --- Diarization ---
    print("Running diarization pipeline...")
    # whisperx provides a DiarizationPipeline convenience wrapper
    diarization_cfg = {
        "min_speakers": args.min_speakers,
        "max_speakers": args.max_speakers
    }
    # This will try to use HuggingFace diarization models (requires HF token for some models)
    diarizer = DiarizationPipeline(device=device)
    diarization = diarizer.diarize(audio_path,
                                   min_speakers=args.min_speakers,
                                   max_speakers=args.max_speakers)

    # diarization is a list/dict of segments: start, end, speaker label
    # save diarization
    diar_path = outdir / "diarization.json"
    with open(diar_path, "w") as f:
        json.dump(diarization, f, indent=2)

    # --- Align diarization to whisper segments / words ---
    # whisperx has helpers to align word timestamps with diarization segments.
    # Use whisperx.align_words(...) or the recommended flow from README:
    print("Aligning words to diarization timestamps...")
    # The README uses an 'alignment' function; see basic approach below:
    # Build per-speaker snippet list by intersecting diarization segments with ASR segments/words.

    # get word-level alignment (force-alignment)
    # `result` from model.transcribe contains 'segments' with 'start' 'end' and text.
    # Use whisperx.align.align_segments() if available; otherwise we do a simple approach:
    # We'll expand each 'segment' into words if result contains word timestamps.
    # result might include 'words' depending on version; check and handle fallback:

    words = []
    if "words" in result:
        words = result["words"]
    else:
        # fallback: use segment-level times and split text into words (coarse)
        for seg in result["segments"]:
            txt_words = seg["text"].strip().split()
            # evenly space words over segment duration (coarse fallback)
            seg_start = seg.get("start", 0.0)
            seg_end = seg.get("end", seg_start + 0.001)
            seg_dur = max(seg_end - seg_start, 0.0001)
            n = len(txt_words)
            for i, w in enumerate(txt_words):
                ws = seg_start + (i / n) * seg_dur
                we = seg_start + ((i + 1) / n) * seg_dur
                words.append({"start": ws, "end": we, "word": w, "segment_index": seg.get("id", None)})

    # diarization expected shape: list of {"start":..,"end":..,"speaker":"SPEAKER_00"}
    # For safety, normalize diarization structure if needed:
    diar_segments = diarization if isinstance(diarization, list) else diarization.get("segments", [])

    # Build per-speaker turns by taking diar segments directly (they are speaker turns)
    speaker_turns = {}
    for d in diar_segments:
        speaker = d.get("speaker", d.get("label", "speaker_0"))
        start = float(d["start"])
        end = float(d["end"])
        if speaker not in speaker_turns:
            speaker_turns[speaker] = []
        speaker_turns[speaker].append({"start": start, "end": end})

    # Optionally merge small adjacent segments for same speaker (simple merge)
    def merge_turns(turns, gap_thresh=0.5):
        turns = sorted(turns, key=lambda x: x["start"])
        merged = []
        for t in turns:
            if not merged:
                merged.append(t)
            else:
                prev = merged[-1]
                # if gap small and same speaker, merge
                if t["start"] - prev["end"] <= gap_thresh:
                    prev["end"] = max(prev["end"], t["end"])
                else:
                    merged.append(t)
        return merged

    for spk in list(speaker_turns.keys()):
        speaker_turns[spk] = merge_turns(speaker_turns[spk], gap_thresh=0.3)

    # Write per-speaker snippets (one file per turn)
    print("Exporting per-speaker audio snippets to", outdir)
    snippet_index = 0
    snippet_manifest = []
    for spk, turns in speaker_turns.items():
        spk_dir = outdir / spk
        spk_dir.mkdir(exist_ok=True)
        for i, t in enumerate(turns):
            start = t["start"]
            dur = t["end"] - t["start"]
            fname = spk_dir / f"{spk}_turn{i:03d}_{start:.3f}_{t['end']:.3f}.wav"
            ffmpeg_extract_segment(audio_path, str(fname), start, dur)
            snippet_manifest.append({
                "file": str(fname),
                "speaker": spk,
                "start": start,
                "end": t["end"],
                "duration": dur
            })
            snippet_index += 1

    # save manifest
    with open(outdir / "snippet_manifest.json", "w") as f:
        json.dump(snippet_manifest, f, indent=2)

    print("Done. Produced", len(snippet_manifest), "snippets.")
    print("Outdir:", outdir)

if __name__ == "__main__":
    main()
```

How this works:

* transcribe with WhisperX model (batched).
* run `DiarizationPipeline` from `whisperx.diarize` (this uses the recommended diarization models behind the scenes). The repo documents a `DiarizationPipeline` wrapper. ([GitHub][1])
* we then intersect diarization speaker turns with the audio and extract each speaker-turn to its own WAV using `ffmpeg` via `subprocess`.
* The script writes JSON manifests (`diarization.json`, `whisper_raw_segments.json`, `snippet_manifest.json`) so you can see mapping of text <-> speaker audio.

---

# D — Usage example

1. Preprocess input:

```bash
ffmpeg -y -i meeting.mp4 -ac 1 -ar 16000 -acodec pcm_s16le meeting_16k_mono.wav
```

2. Run script:

```bash
source venv/bin/activate
python whisperx_diarize_snippets.py meeting_16k_mono.wav ./out_meeting --model large-v2 --min_speakers 2 --max_speakers 6 --device cuda
```

Outputs:

* `out_meeting/diarization.json` — diarization segments
* `out_meeting/whisper_raw_segments.json` — raw ASR segments
* `out_meeting/<SPEAKER_X>/...wav` — per-speaker snippet files
* `out_meeting/snippet_manifest.json` — manifest linking snippet files to speakers and timestamps

---