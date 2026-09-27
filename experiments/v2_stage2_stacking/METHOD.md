# v2 — stage-2 stacking (current best)

- Blocking and stage-1 as in v1 (model A = v1 model; model B trained on S1 fold 1).
- **OOF stage-1 scores** for all 64.5M train pairs (fold-0 S1 by B, others by A); test scored by A.
- **Pruning** p1 ≥ 0.01 → 3.87 pairs/S1 train (99.9% of candidate positives kept), 4.31/S1 test = `candidate_pairs.tsv`.
- **Stage-2 LightGBM** (457 rounds) on 64 features = stage-1 features + probability context (rank / gap to best & second / competitor sums within the record's S1 list and the S1's list, confident-candidate counts). Trained on folds 2–3, validated on fold 9.
- **Decoding:** assignment, thr 0.675. Val **0.9694** (sweep in `results.json`).
- **Reproduce:** v1 steps 1–3, then `step5_stage2_train.py`, then `ER_THR2=0.675 step6_stage2_predict.py`.
