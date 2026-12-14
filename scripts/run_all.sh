#!/usr/bin/env bash
# End-to-end: raw TSVs -> normalisation -> blocking -> stage-1 (A, B) -> stage-2 -> output/*.tsv
# Env overrides: ER_DATA_DIR (dataset dir with train/ and test/), ER_WORK_DIR, ER_OUT_DIR, ER_THREADS.
set -euo pipefail
cd "$(dirname "$0")/../src"
PY=${PYTHON:-python}
$PY step1_prep.py train test                       # normalise all 6 source files, learn Indic token maps from train pairs
$PY step2_block.py train                           # multi-retriever blocking on train + recall report
$PY step2_block.py test                            # blocking on test
ER_TRAIN_FOLDS=0 $PY step3_train.py                # stage-1 model A (S1 fold 0), validation on fold 9
ER_TRAIN_FOLDS=1 ER_MODEL_NAME=model_lgb_b.txt ER_META_NAME=train_meta_b.json $PY step3_train.py   # stage-1 model B (fold 1)
$PY step5_stage2_train.py                          # OOF stage-1 scores, pruning, sibling/competitor context, stage-2 model
$PY step6_stage2_predict.py                        # final: candidate set (= candidate_pairs.tsv) + stage-2 matches -> output/
