"""
balance_dataset.py
------------------
Cap hungry at 200, augment tired -> 250, discomfort -> 200.
Output: data/balanced/{hungry, tired, discomfort}/
"""

import os
import sys
import random
import shutil
import numpy as np
import librosa
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classes import CLASSES

random.seed(42)
np.random.seed(42)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "processed")
DST = os.path.join(ROOT, "data", "balanced")
SR = 22050

TARGETS = {
    "hungry": 200,
    "tired": 250,
    "discomfort": 200,
}


def add_noise(y, snr_db=20):
    rms = np.sqrt(np.mean(y ** 2))
    noise = np.random.randn(len(y))
    noise = noise / np.sqrt(np.mean(noise ** 2)) * rms / (10 ** (snr_db / 20))
    return np.clip(y + noise, -1.0, 1.0)


def time_shift(y, sr, max_fraction=0.15):
    shift = int(random.uniform(-max_fraction, max_fraction) * sr)
    return np.roll(y, shift)


def pitch_shift(y, sr, semitones=None):
    if semitones is None:
        semitones = random.uniform(-2, 2)
    return librosa.effects.pitch_shift(y, sr=sr, n_steps=semitones)


def time_stretch(y, rate=None):
    if rate is None:
        rate = random.uniform(0.85, 1.15)
    return librosa.effects.time_stretch(y, rate=rate)


AUGMENTATIONS = [add_noise, time_shift, pitch_shift, time_stretch]


def augment(y, sr, n=1):
    """Apply n random combined augmentations."""
    funcs = random.sample(AUGMENTATIONS, min(n, len(AUGMENTATIONS)))
    for fn in funcs:
        if fn in (time_shift, pitch_shift):
            y = fn(y, sr)
        else:
            y = fn(y)
    return y


def load_wav(path, sr=SR):
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def save_wav(y, path, sr=SR):
    sf.write(path, y, sr)


def process_class(cls, target):
    src_dir = os.path.join(SRC, cls)
    dst_dir = os.path.join(DST, cls)
    os.makedirs(dst_dir, exist_ok=True)

    files = [f for f in os.listdir(src_dir) if f.endswith(".wav")]
    n_orig = len(files)
    print(f"\n{'-' * 50}")
    print(f"  {cls.upper()}: {n_orig} files -> target {target}")

    if n_orig > target:
        files = random.sample(files, target)
        for f in files:
            shutil.copy(os.path.join(src_dir, f), os.path.join(dst_dir, f))
        print(f"  OK cap applied: {target} files copied")
        return target

    for f in files:
        shutil.copy(os.path.join(src_dir, f), os.path.join(dst_dir, f))

    needed = target - n_orig
    if needed <= 0:
        print("  OK no augmentation needed")
        return n_orig

    print(f"  -> {needed} files to generate via augmentation...")

    aug_per_file = (needed // n_orig) + 1
    ratio = needed / n_orig
    n_aug_ops = 2 if ratio > 1.5 else 1

    generated = 0
    files_cycle = files * (aug_per_file + 1)

    for i, src_file in enumerate(files_cycle):
        if generated >= needed:
            break
        y = load_wav(os.path.join(src_dir, src_file))
        y_a = augment(y, SR, n=n_aug_ops)
        out_name = f"aug_{i:04d}_{src_file}"
        save_wav(y_a, os.path.join(dst_dir, out_name))
        generated += 1
        if generated % 20 == 0:
            print(f"    {generated}/{needed} generated...")

    total = n_orig + generated
    print(f"  OK {n_orig} originals + {generated} augmented = {total} files")
    return total


if __name__ == "__main__":
    print("=" * 50)
    print("  DATASET BALANCING")
    print("=" * 50)

    results = {}
    for cls, target in TARGETS.items():
        results[cls] = process_class(cls, target)

    print(f"\n{'=' * 50}")
    print("  FINAL SUMMARY")
    print(f"{'=' * 50}")
    total = 0
    for cls, count in results.items():
        pct = count / sum(results.values()) * 100
        print(f"  {cls:<12}: {count:>4} files  ({pct:.1f}%)")
        total += count
    print(f"  {'TOTAL':<12}: {total:>4} files")
    print("\n  -> Dataset saved in: data/balanced/")
