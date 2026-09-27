# v1 — stage-1 baseline

- **Normalisation:** accent fold, legal-suffix and street-type canonical maps (US/IN/FR), state → code, placeholders dropped, leetspeak folding, Indic-token dictionary learned from train pairs (anyascii fallback).
- **Blocking:** per country, IDF-weighted sparse token vectors (S1 index, df cap 3000). Each S2/S3 record retrieves its top-3 S1 in three spaces (combined, name, address); union = 64.5M train pairs (29/S1), recall 95.6%.
- **Model:** LightGBM (255 leaves, lr 0.08, 597 rounds) on 52 pair features (rapidfuzz name/address sims, token Jaccards, house-number/postcode/state agreement, retrieval scores/ranks, rank/gap context); trained on S1 fold 0 (6.5M pairs).
- **Decoding:** each S2/S3 → argmax-probability S1 if p ≥ 0.7.
- **Val:** 0.9662 (US 0.972, India 0.957). Threshold sweep in `logs/log_train.txt`.
- **Reproduce:** `step1_prep.py train test` → `step2_block.py train|test` → `ER_TRAIN_FOLDS=0 step3_train.py` → `ER_THR=0.7 step4_predict.py`.
