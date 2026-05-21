# Oh Baby Cry - Research Notes

*Full technical narrative: decisions, dead ends, and lessons learned.*

---

## 1. Starting Point and Constraints

The goal was to build a baby cry classifier that could eventually power a parental app — specifically answering the question "is my baby hungry?" in real time. The constraints were clear from the start:

- **Small dataset**: the Donate-a-Cry corpus is the best publicly available labeled baby cry dataset, but it has ~1,400 files and is heavily class-imbalanced.
- **Local training only**: Apple Silicon Mac (MPS backend), no GPU cluster.
- **No external holdout**: no other public dataset with equivalent hungry/not-hungry labels exists. Baby Chillanto has a "hunger" class but requires a formal access request. Evaluation relies on 5-fold CV.
- **Reproducibility**: every split, every random seed, every augmentation strategy had to be documented and reproducible.

---

## 2. Dataset Analysis

### 2.1 What Donate-a-Cry actually contains

The corpus was collected via crowdsourcing — parents recorded their babies' cries on Android and iOS apps and submitted them with self-reported labels. This introduces noise: parents are not pediatric nurses. Labels like "discomfort" or "burping" are particularly unreliable.

Raw file distribution (before any filtering):

| Class | Android (.3gp) | iOS (.caf) | Total |
|-------|---------------|------------|-------|
| hungry | 485 | 257 | 742 |
| tired | 19 | 41 | 60 |
| discomfort | 16 | 22 | 38 |
| belly_pain | 10 | 17 | 27 |
| burping | 8 | 9 | 17 |
| don't know | 134 | 60 | 194 |

The corpus is fundamentally hungry-heavy. Every attempt to "add more data by going back to raw files" makes the imbalance worse, not better.

![Dataset distribution — class counts, duration, and sources](reports/01_distribution.png)

### 2.2 Feature analysis (ANOVA)

We extracted 123 handcrafted features: MFCC (mean + std, delta + delta-delta), spectral centroid, rolloff, bandwidth, ZCR, RMS, pitch features, and temporal activity features.

ANOVA F-statistics revealed that **spectral shape** — not temporal dynamics — is the primary discriminator:

- Spectral centroid (mean): F=36.9 — best single feature overall
- Spectral rolloff (mean): F=34.2
- ZCR (mean): F=28.1

Pairwise analysis was more telling:
- `hungry ↔ discomfort` (belly_pain + discomfort): F=78.0 — very easy to separate
- `hungry ↔ tired` (tired + burping): F=19.1 — much harder

![Top spectral features — violin plots per class with ANOVA F-statistics](reports/10_spectral_features.png)

This told us early that the 3-class problem's main difficulty was the hungry/tired boundary, and that collapsing discomfort+tired into "not_hungry" would not make the problem harder — it would remove the easy part of the not-hungry class, leaving only the genuinely harder tired examples. In practice, the binary reformulation gained ~9 F1 points because the within-not-hungry confusion (tired ↔ discomfort) disappeared entirely.

### 2.3 Split strategy

**Problem**: the dataset contains augmented files (generated via pitch shift, Gaussian noise, time shift). Naive k-fold would allow augmented versions of a validation file to appear in training — trivial leakage.

**Solution**: StratifiedGroupKFold on original files only. Augmented files are always assigned to training if and only if their source original is in training. Validation folds contain originals only.

This was verified explicitly with `src/verify_split.py`, which checks:
1. No original appears in both train and val
2. No augmented file's source is in val while the augment is in train
3. Val contains zero augmented files

Result: NO LEAKAGE confirmed across all 5 folds.

---

## 3. Model Progression

### 3.1 Classical ML Baseline (Notebook 03)

**Why XGBoost**: robust on small datasets, handles correlated features well, interpretable via feature importance.

Results on the 3-class problem (5-fold CV):

| Model | Acc | F1 |
|-------|-----|-----|
| Random Forest | 0.598 | 0.559 |
| **XGBoost** | **0.629** | **0.603** |

Feature importance confirmed the ANOVA findings: spectral centroid and rolloff dominate. MFCC deltas add little beyond raw MFCCs.

![XGBoost — Top 20 feature importances](reports/08_feature_importance.png)

![3-class baseline confusion matrices — XGBoost vs Random Forest](reports/07_baseline_confusion.png)

This baseline is meaningful: it represents what's achievable with handcrafted features and no deep learning. Every subsequent model had to beat it to justify its complexity.

### 3.2 CNN14 Frozen Embeddings (Notebook 04)

**Why CNN14**: PANNs (Pretrained Audio Neural Networks) trained on AudioSet 527 classes, producing 2048-dimensional embeddings via a global pooling + fc1 layer. The embeddings are rich enough to capture audio concepts far beyond the training vocabulary.

**Why not YAMNet**: TensorFlow 2.21 crashes on Apple Silicon due to a mutex deadlock in MPS-backed ops. CNN14 (PyTorch native) works correctly.

**Embedding extraction**: each file resampled to 32 kHz, passed through frozen CNN14, output is `embedding` key (post-fc1, pre-sigmoid).

Results (3-class):

| Model | Acc | F1 | vs XGBoost |
|-------|-----|----|------------|
| CNN14 + LogReg | 0.648 | 0.632 | +0.029 F1 |
| CNN14 + MLP | 0.615 | 0.583 | −0.020 F1 |

The MLP being worse than LogReg on 2048-dim embeddings with 361 training samples is expected: too many parameters, too few samples. LogReg is the right tool for this regime.

**Domain gap confirmed**: the expected range for CNN14 frozen on a similar task is 0.75–0.85. We landed at 0.648. The gap is real — CNN14 knows nothing about baby cry acoustics specifically — but the embeddings are still useful.

![CNN14 frozen 3-class — LogReg vs MLP confusion matrices](reports/09_panns_frozen_confusion.png)

### 3.3 CNN14 Fine-Tuning Attempts (Notebook 05)

Three progressive attempts, each diagnosing a different failure mode.

**v1 — Unfreeze conv_block5 + conv_block6 + fc1 (~16M params)**  
Result: catastrophic overfitting. Train F1 > 0.7, val F1 < 0.4. With 361 training samples and 16M free parameters, the model memorizes training noise immediately.

**v2 — Unfreeze fc1 only (~4M params), early stopping on inner val**  
Early stopping criterion: F1 on an inner validation set of ~29 samples. With that few samples, F1 has ±0.15 variance per epoch. The model was stopping at random points, not optimal ones. Val F1 = 0.37 on fold 1.

**v3 — Unfreeze fc1 only, fixed epochs (10 + 25), weight decay 1e-3**  
Training was stable (train F1 climbing to 0.42–0.44), but outer val = acc=0.356, F1=0.312. Worse than random.

**Root cause identified**: CNN14's `embedding` is the *output* of fc1, not the input. When we train the classification head in Phase 1 on frozen fc1 outputs, it learns to recognize patterns in distribution D₁. When fc1 unfreezes in Phase 2, its weights shift — even with LR=1e-5 — changing the distribution to D₂. The head's learned weights are now misaligned. This is sequential training catastrophic forgetting.

The fix would require either: (a) reinitializing the head at the start of Phase 2, or (b) never doing Phase 1. But with only 361 samples, neither approach gives enough signal for the backbone to learn domain-specific features without memorizing. Fine-tuning is simply not viable at this data scale.

**This is a valuable negative result**: it demonstrates understanding of what goes wrong, not just what works.

### 3.4 Binary Reframing (Notebook 06)

**The insight**: the corpus has 167 hungry originals and 194 non-hungry originals (tired=136, discomfort=58). Balance = 86%. The within-not-hungry confusion (tired ↔ discomfort, F=9.1 pairwise) was hurting the 3-class F1 without providing any useful information for the parental use case.

Remapping: `LABEL_MAP = {'hungry': 0, 'tired': 1, 'discomfort': 1}`. No new data, no new model, no new features. Same split plan.

Results:

| Model | Acc | F1 | vs 3-class equivalent |
|-------|-----|----|-----------------------|
| Binary XGBoost | 0.695 | 0.676 | +0.073 |
| **Binary CNN14+LogReg** | **0.729** | **0.722** | **+0.090** |
| Binary CNN14+head FT | 0.651 | 0.640 | +0.008 |

The fine-tuning (head only, 60 epochs, backbone fully frozen) was expected to outperform LogReg via its non-linear capacity. It didn't — LogReg remains the winner. This is consistent with the theory: with fixed linear embeddings, the optimal classifier is linear. The dropout in the head introduces variance that LogReg avoids.

**High variance warning**: the fine-tuning CV std is ±0.073, driven by fold 4 (F1=0.497 — near random). LogReg std is ±0.029. For a production model, stability matters.

![Binary classification — all models confusion matrices](reports/11_binary_confusion.png)

---

## 4. Final Model

**CNN14 frozen embeddings + Logistic Regression (binary)**

```
hungry     precision=0.74  recall=0.63  F1=0.68  (167 samples)
not_hungry precision=0.72  recall=0.81  F1=0.76  (194 samples)

accuracy  = 0.729
macro F1  = 0.722
```

**Threshold analysis**: the model's default threshold (0.5 on softmax) favors not_hungry recall (0.81) over hungry recall (0.63). For a parental app, missing a hungry baby is more costly than a false alarm. Lowering the classification threshold to ~0.35 should increase hungry recall to ~0.75+ at the cost of some not_hungry precision. This is a post-hoc adjustment that doesn't require retraining.

---

## 5. What We Would Do With More Data

The core limitation throughout this project was data volume. With 361 original samples, the ceiling is approximately F1=0.72–0.75 for this binary task using pretrained embeddings.

With 2,000+ samples:
- Fine-tuning CNN14 (fc1 + last conv block) would become viable
- Wav2Vec2 or other audio foundation models could be explored
- Speaker-independent validation (same baby never in both train and val) would be meaningful

Data sources to investigate:
- **Baby Chillanto** (CINVESTAV Mexico): ~2,268 samples including a "hunger" class. Academic access on request.
- **Synthetic augmentation**: more aggressive augmentation (room impulse responses, speed perturbation) could help regularization without improving the effective sample count.
- **Crowdsourcing**: building a new collection tool with better label quality controls than the original Donate-a-Cry app.

---

## 6. Reproducibility Notes

- All random seeds fixed: `random_state=42` throughout
- Split plan saved to `reports/split_plan.json` — same folds used across all notebooks
- CNN14 checkpoint: `Cnn14_mAP=0.431.pth` from Zenodo record 3987831
- Python environment: `requirements.txt` pinned
- Apple Silicon (MPS) compatible: no TensorFlow dependency

---

## 7. Results Timeline

| Date | Milestone | F1 |
|------|-----------|-----|
| Week 1 | EDA + feature analysis | — |
| Week 2 | XGBoost 3-class baseline | 0.603 |
| Week 3 | CNN14 frozen, 3-class | 0.632 |
| Week 4 | Fine-tuning attempts (3-class) | 0.312–0.370 ❌ |
| Week 5 | Binary reframing + CNN14 LogReg | **0.722** ✅ |
