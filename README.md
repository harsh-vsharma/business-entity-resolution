# Business Entity Resolution at Scale

**Amazon ML Challenge 2026 · Team bluely · IIT Mandi**

![Python](https://img.shields.io/badge/python-3.11-blue)
![LightGBM](https://img.shields.io/badge/model-LightGBM-success)
![Polars](https://img.shields.io/badge/data-Polars-orange)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

A laptop-scale pipeline that links noisy business records across three sources and **23M records** (US, India and an
unseen country, France). It uses sparse multi-space retrieval, a two-stage LightGBM matcher and many-to-one assignment
decoding.

| | Macro F0.5 |
| --- | --- |
| **Public leaderboard (final submission, v3)** | **0.9663** |
| Held-out validation, v3 | 0.9732 |
| Held-out validation, v4 (post-competition) | 0.9768 |

---

## The problem

Each Source 1 (S1) record is a reference business. Sources 2 and 3 contain noisy copies of those businesses, and many
distractors that match nothing. The task: for every S1 record, list all S2/S3 records that describe the same business,
scored by macro F0.5 (precision-weighted).

The noise is adversarial and varied:

- **Names:** moved or bracketed legal suffixes (`(Inc) Morris Flag`), leetspeak (`Kingst0n`), aliases (`X f/k/a Y`),
  domain-style names (`moselydental.com`), and **Indic-script transliterations**. 18% of Indian S2/S3 names are in
  Devanagari, Tamil, Gujarati, Bengali and others.
- **Addresses:** abbreviations and wrong expansions, re-ordered components, native-script state names, placeholders
  (`NULL`), and **house-number perturbations** (`1701 → 170`, `C-105 → 105`, ±small offsets).
- **Hard negatives:** the same name at an adjacent house number, and different businesses at the same address.
  A name-only retriever ranks the true match first only 44% of the time.

## Approach

```mermaid
flowchart LR
    A[Raw TSVs<br/>23M records] --> B[Normalisation<br/>+ learned Indic→English map]
    B --> C[Multi-space sparse retrieval<br/>combined · name · address<br/>forward · char-trigram]
    C --> D[Stage-1 LightGBM<br/>~70 pair features]
    D -->|prune p ≥ 0.01| E[Stage-2 LightGBM<br/>probability, sibling and<br/>competitor context]
    E --> F[Many-to-one<br/>assignment decoding]
    F --> G[matching_results.tsv]
```

1. **Exploit the structure.** EDA showed that no S2/S3 record ever matches more than one S1, and matches never cross
   countries. Every stage therefore works from the S2/S3 side ("which S1 does this record belong to, if any?") with
   country as a hard partition.
2. **Normalisation** (Polars, about 2 minutes for all 23M records). This covers accent folding, leetspeak folding,
   legal-form and street-type canonical maps for US, India and France, and house-number cleanup. A **token dictionary
   learned from 551k aligned training pairs** maps Indic-script tokens to English and covers 93.5% of test Indic tokens.
3. **Blocking.** Per-country IDF-weighted sparse vectors are retrieved with `sparse_dot_topn` in several spaces:
   combined, name-only and address-only, plus forward S1→record retrieval and character-trigram retrieval for records
   without an address. Composite tokens such as `1629_saner` (house number plus street word) survive re-ordering.
   Union recall reaches **96.6%** of all true pairs.
4. **Stage 1** scores the raw candidates with string-similarity, token-overlap, numeric and retrieval-rank features.
   Pruning at p ≥ 0.01 shrinks the candidate set to about **4 pairs per S1** while keeping 99.9% of reachable matches.
5. **Stage 2** adds context: the gaps between a pair's probability and those of competing candidates, sibling
   corroboration (agreement with the S1's other confident matches) and competitor similarity.
6. **Decoding** assigns each S2/S3 record to its single best S1 above a threshold tuned for macro F0.5.

The full write-up with EDA, feature lists and error analysis is in [`docs/methodology.md`](docs/methodology.md).

## Results

| Version | Main change | Val macro F0.5 |
| --- | --- | --- |
| v1 | Multi-space blocking + stage-1 LightGBM + assignment decoding | 0.9662 |
| v2 | Out-of-fold stage-1 pruning + stage-2 probability-context stacking | 0.9694 |
| **v3** | Ambiguity counts, house-number differences, wider blocking (**submitted, LB 0.9663**) | **0.9732** |
| v4 | Forward and trigram retrievers, uncapped composite tokens, sibling and competitor context | 0.9768 |

Validation is always on a held-out fold of S1 entities. Each version's method notes, metrics, logs and frozen code are in
[`experiments/`](experiments/).

## Repository layout

```
├── src/                  Pipeline (v4): normalisation, blocking, features, models, decoding
│   ├── step1_prep.py … step6_stage2_predict.py   entry points, run in order
│   └── config.py         paths and threads (overridable through environment variables)
├── scripts/run_all.sh    End-to-end run: raw data → output/*.tsv
├── tools/                Diagnostics: blocking-miss analysis, validation checks, threshold tuning
├── experiments/          v1–v4: method notes, results.json, logs, code snapshots
└── docs/methodology.md   Full methodology and error analysis
```

## Running it

**Requirements:** Python 3.11, about 16 GB RAM (peak about 10 GB). The full run takes about 2.5 hours on an M2 Pro laptop.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# macOS only: LightGBM needs OpenMP
brew install libomp
```

The challenge dataset is not redistributed here. Place it as:

```
data/train/train_source{1,2,3}.tsv
data/train/train_ground_truth.tsv
data/test/test_source{1,2,3}.tsv
```

Then run:

```bash
./scripts/run_all.sh
```

Outputs are written to `output/` (`matching_results.tsv`, `candidate_pairs.tsv`) and intermediates to `work/`.
To use other locations, set `ER_DATA_DIR`, `ER_WORK_DIR`, `ER_OUT_DIR` or `ER_THREADS`.

## Team

- **Harsh Vardhan Sharma**
- **Akshat Jha**
- **Bhavya Sunkari**

Indian Institute of Technology (IIT) Mandi

## License

Code is released under the [MIT License](LICENSE). The challenge data belongs to the organisers and is not included.
All libraries used are permissively licensed (MIT, BSD, Apache-2.0, ISC). No pretrained models or external data were
used.
