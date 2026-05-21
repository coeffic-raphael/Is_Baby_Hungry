# Oh Baby Cry 🍼

> **Can a machine tell why a baby is crying?**  
> Binary audio classification — *hungry* vs *not hungry* — using the Donate-a-Cry corpus and CNN14 (PANNs) pretrained embeddings.

📄 **Full research write-up**: [Is_Baby_Hungry_Research_Notes.pdf](./Is_Baby_Hungry_Research_Notes.pdf)

---

## Results at a Glance

| Model | Accuracy | F1 (macro) |
|-------|----------|------------|
| XGBoost — MFCC features (3-class baseline) | 0.629 ± 0.023 | 0.603 ± 0.050 |
| CNN14 frozen + LogReg (3-class) | 0.648 ± 0.034 | 0.632 ± 0.045 |
| XGBoost — MFCC features (binary) | 0.695 ± 0.017 | 0.676 ± 0.023 |
| CNN14 frozen + LogReg **(binary — best)** | **0.729 ± 0.034** | **0.722 ± 0.029** |
| CNN14 head fine-tuned (binary) | 0.651 ± 0.077 | 0.640 ± 0.073 |

All results from a 5-fold cross-validation with **zero leakage** (originals only in validation, augmented files stay in training).

---

## Project Goal

**Short term** — solid, reproducible research project for a technical portfolio.  
**Long term** — a real-time parental app: detect whether a baby is hungry before the parent has to guess.

The key question that shaped every decision: *"Is the baby hungry?"* is the most actionable question a parent can ask. That insight led us to reframe a 3-class problem into a binary one — and it was the right call.

---

## Dataset

**Source**: [Donate-a-Cry Corpus](https://github.com/gveres/donateacry-corpus) — ~1,400 audio files crowdsourced from Android and iOS apps, originally labeled across 5 categories: `hungry`, `tired`, `belly_pain`, `discomfort`, `burping`.

**The challenge**: the corpus is fundamentally hungry-heavy.

| Class | Raw files |
|-------|-----------|
| hungry | ~742 |
| tired | ~60 |
| belly_pain | ~27 |
| discomfort | ~38 |
| burping | ~17 |

We initially merged into 3-class (`hungry` / `tired` / `discomfort`) to work with more data per class — but `discomfort` only reached 58 original files (35% of the majority class), making 3-class evaluation noisy and unreliable.

**Final dataset (binary)**:
- `hungry`: 167 originals + 0 augmented
- `not_hungry` (tired + discomfort): 194 originals + 140 augmented
- **Balance: 86%** — no aggressive class weighting needed

Audio preprocessing: resampled to 32 kHz, padded or truncated to 7 seconds.

---

## Data Analysis Findings

### Feature discriminability (ANOVA F-statistic on 123 handcrafted features)

The most discriminative features are spectral, not temporal:

| Feature | F-statistic |
|---------|-------------|
| Spectral centroid (mean) | 36.9 |
| Spectral rolloff (mean) | 34.2 |
| ZCR (mean) | 28.1 |
| Bandwidth (mean) | 26.5 |

### Pairwise class separability

The hardest pair was always `hungry ↔ tired` (pairwise centroid F=19.1), while `hungry ↔ discomfort` was the easiest (F=78.0). This told us early that collapsing the non-hungry classes would reduce — not increase — the classification difficulty for the part that matters most.

---

## Model Progression

```
Step 1 — Understand the data
  └── EDA: waveform analysis, spectrograms, duration distribution
  └── ANOVA: identify which features discriminate classes

Step 2 — Classical ML baseline (3-class)
  └── 123 MFCC + spectral features
  └── XGBoost → acc=0.629  F1=0.603

Step 3 — Pretrained audio embeddings (3-class)
  └── CNN14 (PANNs, pretrained on AudioSet 527 classes)
  └── 2048-dim frozen embeddings → Logistic Regression
  └── acc=0.648  F1=0.632  (+0.029 F1 vs XGBoost)

Step 4 — Fine-tuning CNN14 (3-class) ← negative result
  └── Unfreeze last conv blocks + fc1 → catastrophic overfitting
  └── Unfreeze fc1 only → embedding distribution shift, F1=0.31
  └── Lesson: 361 samples + 16M unfrozen params = guaranteed failure

Step 5 — Problem reframing: binary classification
  └── hungry (167) vs not_hungry (194) — 86% balance
  └── XGBoost binary → F1=0.676  (+0.073 vs 3-class XGBoost)
  └── CNN14 frozen + LogReg → F1=0.722  (+0.090 vs 3-class LogReg) ✓
  └── CNN14 head fine-tuned → F1=0.640 (beaten by LogReg, high variance)
```

---

## Best Model — CNN14 Frozen + Logistic Regression (Binary)

```
hungry  →  precision=0.74  recall=0.63  F1=0.68
not_hungry  →  precision=0.72  recall=0.81  F1=0.76

accuracy = 0.73   (361 samples, 5-fold CV)
macro F1 = 0.722
```

**Notable asymmetry**: the model is better at catching `not_hungry` (recall=0.81) than `hungry` (recall=0.63). For a parental app, the priority is maximizing `hungry` recall — missing a hungry baby is worse than a false alarm. The decision threshold can be lowered post-training to shift this tradeoff.

---

## Why Fine-Tuning Didn't Help

This is worth documenting explicitly.

CNN14 uses an internal `fc1` layer (2048→2048) whose output is the `embedding` we extract. Training the classification head in Phase 1 teaches it to recognize patterns in the *frozen* fc1 distribution. When fc1 is unfrozen in Phase 2, its weight distribution shifts — even with LR=1e-5 — and the head's learned associations break. This is a form of catastrophic forgetting specific to sequential training phases.

With only 361 original samples, fine-tuning any part of a 80M-parameter backbone is statistically unsound. The frozen embeddings are already rich enough; the bottleneck is data volume, not model capacity.

---

## Reproducing the Results

```bash
git clone <this-repo>
cd oh-baby-cry

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Download CNN14 weights (~350 MB, one-time)
mkdir -p ~/panns_data
curl -L -o ~/panns_data/Cnn14_mAP=0.431.pth \
  "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth"

# Run notebooks in order
jupyter notebook notebooks/
```

Notebook order:
1. `01_eda.ipynb` — exploratory data analysis
2. `02_feature_exploration.ipynb` — ANOVA, feature importance
3. `03_baseline.ipynb` — XGBoost 3-class baseline
4. `04_yamnet_frozen.ipynb` — CNN14 frozen embeddings, 3-class
5. `05_panns_finetune.ipynb` — CNN14 fine-tuning attempts (negative result, instructive)
6. `06_binary.ipynb` — binary reframing, all models, final results

---

## Key Takeaways

- **Problem framing matters more than model complexity.** Switching from 3-class to binary gave +9 F1 points with zero additional data or architecture changes.
- **Frozen pretrained embeddings are hard to beat on small datasets.** CNN14 + LogReg outperforms a gradient-trained head on the same backbone.
- **Negative results are results.** The fine-tuning failure is documented and explained — it's not a bug, it's a dataset size problem.
- **Leakage-free CV is non-negotiable.** Augmented files were always kept out of validation folds, using group-based stratified splits.

---

## Stack

| Domain | Library |
|--------|---------|
| Audio loading | `librosa` |
| Augmentation | `audiomentations` |
| Pretrained model | `panns-inference` (CNN14, AudioSet) |
| Classical ML | `scikit-learn`, `xgboost` |
| Deep learning | `PyTorch` |
| Visualization | `matplotlib`, `seaborn` |

---

## Future Work

- **Threshold tuning**: lower the decision threshold to prioritize `hungry` recall for the parental use case
- **More data**: Baby Chillanto database (access on request) could add ~500 hunger-labeled samples
- **Real-time inference**: sliding window over microphone stream, CoreML export for iOS
- **Wav2Vec2**: a foundation model approach if more labeled data becomes available
