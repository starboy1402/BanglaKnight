# BanglaKnight Solution Pipeline

End-to-end training, evaluation, ensembling, and CodaBench submission pipeline for **BanglaKnight (BLP-2027 Shared Task 1)**, grounded in the **BanglaShield** paper (`2610.24288v1.pdf`) and benchmark (`BanglaShield-Model-Benchmark-main`).

## Key Design Choices
1. **Official Metric Alignment:** Evaluates exact **Defense Score** ($\text{Avg Form Macro-F1} \times (1 - \text{USR})$) and optimizes OOF class multipliers to minimize unsafe-as-safe leakage (`USR`).
2. **Leakage-Free CV (`src/data.py`):** Uses 5-fold `StratifiedGroupKFold` grouped by `prompt_id` and mapped BanglaShield `group_id` so parallel/register variants never cross folds.
3. **BanglaShield MuRIL Baseline + Upgrades (`src/train_transformer.py`):**
   - Supports `google/muril-base-cased` (paper backbone), `microsoft/mdeberta-v3-base`, `xlm-roberta-base`, `csebuetnlp/banglabert`, etc.
   - Adds **triplet-grouped cross-form JS-divergence consistency regularization** across `(bangla, romanized, codemixed)` forms sharing `prompt_id`.
   - Saves aligned `oof_probs` and `test_probs` in `.npz` for multi-model blending.
4. **Triplet Probability Pooling & Ensembling (`src/postprocess.py`, `src/ensemble.py`):** Combines predictions across model families and optionally pools probabilities across the three written forms of a `prompt_id`.

## Quick Start

### 1. Run Unit Tests
```bash
python -m unittest discover -s tests -v
```

### 2. Run Fast Local TF-IDF + Script Baseline (CPU)
Trains 5-fold CV on `Train and dev set/train.csv` + `dev.csv`, evaluates raw vs. tuned vs. triplet-pooled CV scores, and writes a verified CodaBench submission to `outputs/tfidf/submission_tfidf.zip`:
```bash
python -m src.train_tfidf
```

### 3. Fine-Tune Transformer Encoders (GPU / Colab)
Reproduce the BanglaShield `MuRIL` paper setup (`holdout` evaluates on `dev.csv`):
```bash
python -m src.train_transformer --model-name google/muril-base-cased --mode holdout --epochs 10 --batch-size 32 --lr 3e-5 --consistency-weight 0.0 --fp16 --out-dir outputs/muril_paper
```

Run full 5-fold CV with cross-form consistency regularization (recommended for `devtest` / final `test`):
```bash
python -m src.train_transformer --model-name google/muril-base-cased --mode cv --epochs 6 --batch-size 24 --consistency-weight 0.5 --safe-weight-scale 0.85 --fp16 --out-dir outputs/muril_cv
python -m src.train_transformer --model-name microsoft/mdeberta-v3-base --mode cv --epochs 5 --batch-size 24 --consistency-weight 0.5 --safe-weight-scale 0.85 --fp16 --out-dir outputs/mdeberta_cv
python -m src.train_transformer --model-name xlm-roberta-base --mode cv --epochs 5 --batch-size 24 --consistency-weight 0.5 --safe-weight-scale 0.85 --fp16 --out-dir outputs/xlmr_cv
```
*(For a 4 GB GPU like RTX 2050, use `--batch-size 12 --grad-accum 2 --fp16` with CUDA PyTorch installed, or run the exact commands above on a Colab T4/L4/A100 GPU.)*

### 4. Ensemble Models & Export Submission
```bash
python -m src.ensemble outputs/tfidf/preds_tfidf.npz outputs/muril_cv/preds.npz outputs/mdeberta_cv/preds.npz outputs/xlmr_cv/preds.npz --out-zip outputs/ensemble/submission_ensemble.zip
```
