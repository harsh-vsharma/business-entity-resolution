# Experiment log

Each version folder holds `METHOD.md` (what changed and how to reproduce it), `results.json` (validation metrics and
threshold sweeps) and `logs/`. v1–v3 also include `code/`, a frozen snapshot of the exact source used. v4 is the
current pipeline in [`../src`](../src).

Trained models and submission files are not included because of their size. They can be regenerated with
`scripts/run_all.sh`.

| Version | Method | Val macro F0.5 (held-out S1 fold) | Test candidates / S1 | Public LB |
| --- | --- | --- | --- | --- |
| [v1_stage1_baseline](v1_stage1_baseline/METHOD.md) | Multi-space sparse blocking (top-3 ×3) + stage-1 LightGBM + many-to-one assignment, thr 0.70 | 0.9662 | 36.3 (no pruning) | – |
| [v2_stage2_stacking](v2_stage2_stacking/METHOD.md) | v1 + out-of-fold stage-1 pruning (p1 ≥ 0.01) + stage-2 LightGBM on probability-context features, thr 0.675 | 0.9694 | 4.31 | – |
| [v3_freq_hdiff_wideblock](v3_freq_hdiff_wideblock/METHOD.md) | v2 + name/address ambiguity counts, numeric house-number difference, wider blocking (4/3/4), thr 0.725 | 0.9732 | 4.11 | **0.9663** (final submission) |
| [v4_multiretriever_context](v4_multiretriever_context/METHOD.md) | v3 + forward and char-trigram retrievers, uncapped composite tokens, sibling-corroboration and competitor-context features | **0.9768** | – | post-competition |

With a perfect classifier on the v1/v2 candidates, the ceiling is 0.9842. The remaining loss is mostly blocking recall.

**Running a snapshot:** the `code/` snapshots use the folder layout from the competition. Point them at the data and
working folders with `ER_DATA_DIR`, `ER_WORK_DIR` and `ER_OUT_DIR`.
