# v3 — ambiguity + house-number-diff features, wider blocking (submitted)

- v2 pipeline with blocking `ER_KINDS=all:4,name:3,addr:4` (79.5M raw train pairs; pruned 3.78/S1, 99.89% kept).
- New features: `sf_name/cf_name` (#S1 sharing the core name), `sf_addr/cf_addr` (#S1 sharing house-number+street key), `h_absdiff`, `h_reldiff`.
- **Val: stage-1 0.9706, stage-2 0.9732** at thr 0.725 (0.9732 at 0.70–0.75). Test: 4.11 candidates/S1, 5.73M matches.
- Test: validator PASS. **Submitted; public leaderboard macro F0.5 0.966256.**
- **Reproduce:** run the `code/` snapshot with `ER_KINDS=all:4,name:3,addr:4` and `ER_THR2=0.725` (same step order as `scripts/run_all.sh`).
