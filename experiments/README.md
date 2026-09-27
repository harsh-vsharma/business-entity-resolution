# Experiment log

Each version folder holds: `METHOD.md` (short description + how to reproduce), `results.json`,
`code/` (exact source snapshot used), `models/` (LightGBM text models + meta), `logs/`,
`outputs/` (submission TSVs — kept locally, gitignored because of size).

| Version | Method | Val macro F0.5 (S1 fold 9) | Test candidates / S1 | LB (public) | Status |
| --- | --- | --- | --- | --- | --- |
| v1_stage1_baseline | Multi-space sparse blocking (top-3 ×3) + stage-1 LightGBM + many-to-one assignment, thr 0.7 | 0.9662 | 36.3 (no pruning) | _tbd_ | submitted? |
| v2_stage2_stacking | v1 + OOF stage-1 pruning (p1 ≥ 0.01) + stage-2 LightGBM on probability-context features, thr 0.675 | **0.9694** | 4.31 | _tbd_ | current best (`output/`) |
| v3_freq_hdiff_wideblock | v2 + name/address ambiguity counts + numeric house-number diff, wider blocking (all:4, name:3, addr:4) | _running_ | _tbd_ | — | in progress |

Shared, version-independent inputs (in `work/`, gitignored): normalised records `norm_*.parquet`,
learned Indic maps `indic_*_map.parquet`. Ceiling with a perfect classifier on v1/v2 candidates: 0.9842.
