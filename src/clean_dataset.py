"""
clean_dataset.py
----------------
Clean data/balanced/ in place:
  1. Remove near-silent files (RMS < 0.01)
  2. Resample files with wrong sample rate to 22050 Hz
  3. Normalize clipped files (peak >= 0.99)
"""

import os
import sys
import numpy as np
import librosa
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classes import CLASSES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BALANCED = os.path.join(ROOT, "data", "balanced")

SR_TARGET = 22050
RMS_SILENCE = 0.01
CLIP_THRESH = 0.99

stats = {cls: {"deleted": 0, "resampled": 0, "normalized": 0, "ok": 0}
         for cls in CLASSES}

for cls in CLASSES:
    cls_dir = os.path.join(BALANCED, cls)
    files = sorted(f for f in os.listdir(cls_dir) if f.endswith(".wav"))
    print(f"\n-- {cls.upper()} ({len(files)} files) --")

    for fname in files:
        path = os.path.join(cls_dir, fname)
        try:
            info = sf.info(path)
            sr = info.samplerate
            dur = info.duration

            y, _ = librosa.load(path, sr=None, mono=True)
            rms = float(np.sqrt(np.mean(y ** 2)))
            peak = float(np.max(np.abs(y))) if len(y) > 0 else 0.0

            if rms < RMS_SILENCE or dur < 0.5:
                os.remove(path)
                stats[cls]["deleted"] += 1
                continue

            modified = False

            if sr != SR_TARGET:
                y = librosa.resample(y, orig_sr=sr, target_sr=SR_TARGET)
                sr = SR_TARGET
                modified = True
                stats[cls]["resampled"] += 1

            if peak >= CLIP_THRESH:
                y = y / (peak + 1e-8) * 0.95
                stats[cls]["normalized"] += 1
                modified = True

            if modified:
                sf.write(path, y, SR_TARGET)
            else:
                stats[cls]["ok"] += 1

        except Exception as e:
            print(f"  ERROR {fname}: {e}")

print(f"\n{'=' * 55}")
print("  CLEANING SUMMARY")
print(f"{'=' * 55}")
total_after = 0
for cls in CLASSES:
    s = stats[cls]
    remaining = len([f for f in os.listdir(os.path.join(BALANCED, cls))
                     if f.endswith(".wav")])
    total_after += remaining
    print(f"\n  {cls.upper()}")
    print(f"    deleted    : {s['deleted']}")
    print(f"    resampled  : {s['resampled']}")
    print(f"    normalized : {s['normalized']}")
    print(f"    remaining  : {remaining}")

print(f"\n  TOTAL remaining: {total_after} files")
print(f"{'=' * 55}")
