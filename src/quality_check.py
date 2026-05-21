"""
quality_check.py
----------------
Check WAV quality in data/balanced/.
Criteria: duration, RMS, silence, clipping, sample rate, channels.
Writes reports/quality_report.txt and reports/quality_stats.json
"""

import os
import sys
import json
import numpy as np
import librosa
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classes import CLASSES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BALANCED = os.path.join(ROOT, "data", "balanced")
REPORTS = os.path.join(ROOT, "reports")
os.makedirs(REPORTS, exist_ok=True)

SR_EXPECTED = 22050
MIN_DURATION = 1.0
MAX_DURATION = 30.0
RMS_SILENCE = 0.01
CLIP_THRESH = 0.99

issues_global = []
stats_per_class = {}

for cls in CLASSES:
    cls_dir = os.path.join(BALANCED, cls)
    files = sorted(f for f in os.listdir(cls_dir) if f.endswith(".wav"))

    durations, rms_vals, sr_vals = [], [], []
    issues_cls = []

    for fname in files:
        path = os.path.join(cls_dir, fname)
        try:
            info = sf.info(path)
            sr = info.samplerate
            dur = info.duration
            ch = info.channels
            sr_vals.append(sr)

            y, _ = librosa.load(path, sr=sr, mono=True)
            rms = float(np.sqrt(np.mean(y ** 2)))
            peak = float(np.max(np.abs(y)))
            durations.append(dur)
            rms_vals.append(rms)

            file_issues = []
            if sr != SR_EXPECTED:
                file_issues.append(f"SR={sr} (expected {SR_EXPECTED})")
            if ch > 1:
                file_issues.append(f"stereo ({ch} channels)")
            if dur < MIN_DURATION:
                file_issues.append(f"too short ({dur:.2f}s)")
            if dur > MAX_DURATION:
                file_issues.append(f"too long ({dur:.1f}s)")
            if rms < RMS_SILENCE:
                file_issues.append(f"near-silent (RMS={rms:.4f})")
            if peak >= CLIP_THRESH:
                file_issues.append(f"clipping (peak={peak:.3f})")

            if file_issues:
                issues_cls.append((fname, file_issues))
                issues_global.append((cls, fname, file_issues))

        except Exception as e:
            issues_cls.append((fname, [f"ERROR: {e}"]))
            issues_global.append((cls, fname, [f"ERROR: {e}"]))

    stats_per_class[cls] = {
        "n_files": len(files),
        "n_issues": len(issues_cls),
        "dur_mean": float(np.mean(durations)) if durations else 0,
        "dur_min": float(np.min(durations)) if durations else 0,
        "dur_max": float(np.max(durations)) if durations else 0,
        "dur_std": float(np.std(durations)) if durations else 0,
        "rms_mean": float(np.mean(rms_vals)) if rms_vals else 0,
        "rms_min": float(np.min(rms_vals)) if rms_vals else 0,
        "silent_n": sum(1 for r in rms_vals if r < RMS_SILENCE),
        "issues": issues_cls,
    }

lines = []
lines.append("=" * 60)
lines.append("  QUALITY REPORT - Oh Baby Cry Dataset")
lines.append("=" * 60)

total_files = sum(s["n_files"] for s in stats_per_class.values())
total_issues = sum(s["n_issues"] for s in stats_per_class.values())
lines.append(f"\n  Files analyzed : {total_files}")
lines.append(f"  Files with issues : {total_issues} ({100 * total_issues / total_files:.1f}%)")

for cls, s in stats_per_class.items():
    lines.append(f"\n{'-' * 60}")
    lines.append(f"  CLASS : {cls.upper()}  ({s['n_files']} files)")
    lines.append(f"{'-' * 60}")
    lines.append(f"  Duration: mean={s['dur_mean']:.2f}s  min={s['dur_min']:.2f}s  "
                 f"max={s['dur_max']:.2f}s  std={s['dur_std']:.2f}s")
    lines.append(f"  RMS     : mean={s['rms_mean']:.4f}  min={s['rms_min']:.4f}")
    lines.append(f"  Silent  : {s['silent_n']} near-silent file(s)")
    lines.append(f"  Issues  : {s['n_issues']}")

    if s["issues"]:
        lines.append("")
        for fname, probs in s["issues"][:20]:
            lines.append(f"    !  {fname}")
            for p in probs:
                lines.append(f"       -> {p}")
        if len(s["issues"]) > 20:
            lines.append(f"    ... and {len(s['issues']) - 20} more")

lines.append(f"\n{'=' * 60}")
lines.append("  FILES TO REMOVE (critical)")
lines.append(f"{'=' * 60}")

critical = [(c, f, ps) for c, f, ps in issues_global
            if any("near-silent" in p or "ERROR" in p or "too short" in p for p in ps)]
if critical:
    for cls, fname, probs in critical:
        lines.append(f"  [{cls}] {fname}")
        for p in probs:
            lines.append(f"    -> {p}")
else:
    lines.append("  No critical files detected")

lines.append(f"\n{'=' * 60}\n")

report = "\n".join(lines)
print(report)

report_path = os.path.join(REPORTS, "quality_report.txt")
with open(report_path, "w") as f:
    f.write(report)

json_path = os.path.join(REPORTS, "quality_stats.json")
with open(json_path, "w") as f:
    out = {cls: {k: v for k, v in s.items() if k != "issues"}
           for cls, s in stats_per_class.items()}
    json.dump(out, f, indent=2)

print("  Report saved : reports/quality_report.txt")
print("  Stats JSON   : reports/quality_stats.json")
