"""
verify_split.py
---------------
Verifies a clean 5-fold split with zero leakage:
  - Folds are defined on ORIGINAL files only (no augmented files)
  - Augmented files are added to training only if their source is in train
  - Validation always contains originals only
  - No source group ever appears in both train and val
"""

import os
import sys
import re
import json
from sklearn.model_selection import StratifiedGroupKFold
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classes import CLASSES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "clean")
N_FOLDS = 5

AUG_RE = re.compile(r"^aug_\d+_(.+\.wav)$")

originals = []
orig_labels = []
aug_files = []

for cls in CLASSES:
    cls_dir = os.path.join(DATA_DIR, cls)
    for fname in sorted(os.listdir(cls_dir)):
        if not fname.endswith(".wav"):
            continue
        m = AUG_RE.match(fname)
        if m:
            aug_files.append((cls, fname, m.group(1)))
        else:
            originals.append((cls, fname))
            orig_labels.append(cls)

originals = np.array(originals, dtype=object)
orig_labels = np.array(orig_labels)
orig_groups = originals[:, 1]

n_orig = len(originals)
n_aug = len(aug_files)
print(f"Original files  : {n_orig}")
print(f"Augmented files : {n_aug}")
print(f"Total           : {n_orig + n_aug}")
print()

sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
X_dummy = np.zeros(n_orig)

leakage_found = False
split_plan = []

for fold, (train_idx, val_idx) in enumerate(
        sgkf.split(X_dummy, orig_labels, orig_groups)):

    val_originals = set(originals[val_idx, 1])
    train_originals = set(originals[train_idx, 1])

    train_augs = [(cls, fname) for cls, fname, src in aug_files
                  if src in train_originals]
    val_augs_excluded = [(cls, fname) for cls, fname, src in aug_files
                         if src in val_originals]

    overlap = train_originals & val_originals
    if overlap:
        print(f"[FOLD {fold + 1}] ORIGINAL OVERLAP: {overlap}")
        leakage_found = True

    leaked_augs = [(cls, fname) for cls, fname, src in aug_files
                   if src in val_originals and src in train_originals]
    if leaked_augs:
        print(f"[FOLD {fold + 1}] AUG SOURCE LEAK: {leaked_augs[:3]}")
        leakage_found = True

    val_class_counts = {cls: 0 for cls in CLASSES}
    for cls, fname in originals[val_idx]:
        val_class_counts[cls] += 1

    train_total = len(train_idx) + len(train_augs)
    val_total = len(val_idx)

    print(f"Fold {fold + 1}  train={train_total:3d} ({len(train_idx)} orig + {len(train_augs)} aug)"
          f"  val={val_total:3d} (originals only)"
          f"  | val classes: {val_class_counts}")

    split_plan.append({
        "fold": fold + 1,
        "val_files": [(cls, fname) for cls, fname in originals[val_idx]],
        "train_files": ([(cls, fname) for cls, fname in originals[train_idx]]
                        + [(cls, fname) for cls, fname in train_augs]),
    })

print()
if leakage_found:
    print("LEAKAGE DETECTED - do not use this split strategy")
else:
    print("NO LEAKAGE - split is clean")
    print("   Val = originals only. Augments only appear in training.")
    print("   No source group spans both train and val in any fold.")

out_path = os.path.join(ROOT, "reports", "split_plan.json")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, "w") as f:
    json.dump(split_plan, f, indent=2)
print(f"\nSplit plan saved -> reports/split_plan.json")
