# v3 — ambiguity + house-number-diff features, wider blocking 

- v2 pipeline with blocking `ER_KINDS=all:4,name:3,addr:4` (79.5M raw train pairs; pruned 3.78/S1, 99.89% kept).
- New features: `sf_name/cf_name` (#S1 sharing the core name), `sf_addr/cf_addr` (#S1 sharing house-number+street key), `h_absdiff`, `h_reldiff`.
- **Val: stage-1 0.9706, stage-2 0.9732** at thr 0.725 (0.9732 at 0.70–0.75). Test: 4.11 candidates/S1, 5.73M matches.
- Run with `code/run_iter2.sh` (work dir `work2/`, outputs `output_iter2/`). Promoted to `output/`; `run_all.sh` defaults now reproduce v3.
- Result: stage-1 val 0.9706, **stage-2 val 0.9732** (thr 0.675; 0.65–0.75 flat at 0.9731–0.9732). Test: 4.11 candidates/S1, 5.75M matches, validator PASS (`--check-ids`). Promoted to `output/`.
