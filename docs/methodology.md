# Methodology — Business Entity Resolution (Amazon ML Challenge 2026)

**Team Name:** bluely
**Team Members:** Harsh Vardhan Sharma, Akshat Jha, Bhavya Sunkari (Indian Institute of Technology (IIT), Mandi)
**Submission Date:** 2026-09-27

> This is the methodology write-up submitted with the final entry (v3). Section 5.1 also lists v4, developed after the final upload.

---

## 1. Executive Summary

We solve the task as **reverse-direction blocking + two-stage gradient-boosted matching + many-to-one decoding**. Every Source 2/3 record queries a per-country, IDF-weighted sparse token index of Source 1 in three spaces: combined, name-only and address-only. It keeps only its top S1 records per space (4 combined, 3 name, 4 address), which directly uses the fact that every S2/S3 record belongs to at most one S1. A stage-1 LightGBM on ~60 string/structure features scores these pairs and prunes them (p ≥ 0.01) to a compact candidate set. A stage-2 LightGBM then adds context from the stage-1 probabilities of competing candidates. Final matches assign each S2/S3 record to its single best S1 above a threshold tuned for macro F0.5. Indic-script names are bridged with a token dictionary learned from the training pairs themselves; everything is country-agnostic so it transfers to the unseen France.

---

## 2. Methodology

### 2.1 Problem Analysis

EDA findings on the 2.2M-S1 / 10.3M-S2+S3 training set:

- **Many-to-one structure:** 7,638,365 positive pairs; **no S2/S3 record is matched to more than one S1**, and matches never cross countries. We therefore resolve from the S2/S3 side ("which S1 does this record belong to, if any?") and use country as a hard partition.
- **Match counts per S1:** 0 → 5.6% (singletons), 1 → 5.4%, 2 → 17%, 3 → 24%, 4 → 22%, 5 → 15%, 6+ → 11% (max 11); mean 3.46 (1.67 from S2, 1.79 from S3).
- **Distractors:** ~26% of S2/S3 records match no S1 (identical rate in US and India, pointing to a programmatic generator). Test has more S2/S3 records per S1 (2.82/2.93 vs 2.28/2.40 in train), so we expect more distractors and decode conservatively.
- **Name noise:** legal suffix variants moved to the front or bracketed ("(Inc) Morris Flag", "Morris Flag [Inc]"), junk prefixes ("--", "<<", "The"), typos including leetspeak ("Kingst0n", "Sb1", "5hakti"), dropped/added tokens ("Center", "Service", duplicated words), aliases ("X f/k/a Y"), domain-style names ("moselydental.com"), unrelated names (address-only evidence), and **Indic-script transliterations**: 18% of India S2/S3 names are in Devanagari, Tamil, Gujarati, Kannada, Bengali, Odia etc. ("गोल्डन इंजीनियरिंग प्राइवेट लिमिटेड" = Golden Engineering Private Limited).
- **Address noise:** upper-casing, abbreviations (Rd/Road, Mrg/Marg, R/Rue, BD/Boulevard), wrong expansions ("16th Saint" for 16th St), component re-ordering (state/city first), full vs abbreviated vs native-script state names (महाराष्ट्र), placeholders (None, NULL, <NULL>), missing components (3.4% empty), injected tokens ("Block E-786"), city variants ("X Township", "X CDP"), landmarks ("Near …"), and **house-number perturbations** (1701→170, 2213-, ##6726, C-105→105, zero-padding, ±small offsets).
- **Hard negatives:** the same name at an adjacent house number, and different businesses at the same address. Names are highly non-unique: a name-only retriever finds the true S1 at rank 1 only 44% of the time, so the address is the main disambiguator.

### 2.2 Solution Strategy

**Approach Type:** Blocking + two-stage classifier (LightGBM) + assignment decoding.
**Core Innovation:** Reverse-direction multi-space sparse retrieval exploiting the many-to-one structure. A learned stage-1 pruning gives a compact audited candidate set, stage-2 context stacking uses competing-candidate probabilities, and a data-learned Indic transliteration dictionary is applied.

---

## 3. Candidate Generation (Blocking)

1. **Normalisation** (Polars/Rust, ~2 min for all 23M records): Latin accent folding, lower-casing, dotted initials collapsed (L.L.C. → llc), punctuation removal, leetspeak folding in name tokens, and canonical maps for legal forms (US / India / France: inc, llc, pvt, ltd, sarl, sas, sci, eurl …) and street types (st, rd, ave, blvd, r, rte, che, imp …). US/Indian state names map to codes, placeholders are dropped, and zeros are stripped from house numbers. Indic tokens are mapped to English with a dictionary learned from 551k aligned training pairs (1,312 tokens; covers 93.5% of test Indic tokens), with an anyascii fallback. Native-script state names are learned the same way.
2. **Blocking tokens per record:** core-name tokens (legal/stop words removed), the concatenated core name (catches domain-style names), a first-two-token name bigram, address tokens, and **positional house-number composites** (number + following non-street-type word, e.g. `1629_saner`, robust to component re-ordering).
3. **Retrieval:** within each country, IDF weights come from S1 and tokens with df > 3000 are removed from the index, which bounds posting lists and makes this scale linearly. Each S2/S3 record retrieves its top S1 by cosine (sparse_dot_topn, 12 threads) in three spaces: combined (top-4), name-only (top-3) and address-only (top-4). The union is the raw candidate set, built in ~5 minutes per split on a laptop.
   - Train recall: combined top-1 = 92.1%, top-3 = 95.0%; union = **95.6% of all true pairs** at 29 raw pairs per S1 (3 retrievals per S2/S3 record).
4. **Learned pruning (final blocking stage):** the stage-1 matcher scores all raw pairs; only pairs with p1 ≥ 0.01 are kept. **This pruned set is `candidate_pairs.tsv`**, the exact input of the final (stage-2) model. On train it keeps **3.78 pairs per S1 while retaining 99.9% of the true pairs present in the raw candidates**; on test it holds 7.11M pairs (**4.11 per S1**; the true mean in train is 3.46).

Why nothing is lost: most remaining misses are records with an empty address and a generic name ("MONARCH"), where no model could separate the true S1 from the many same-name S1 at acceptable precision.

---

## 4. Matching Model

**Features used (~65):**
- Name: rapidfuzz ratio / token_set on the full normalised name; ratio, token_sort, token_set, partial_ratio, Jaro-Winkler and Levenshtein on the core name; core-token Jaccard and intersection size; first-token equality; legal-suffix agreement; token/char lengths; Indic-origin flag; S1-frequency of the core name (ambiguity).
- Address: ratio, token_set, token_sort, partial_ratio; token / word / number Jaccard and intersections; house-number equality, edit distance, absolute and relative numeric difference; postcode equality; state-code agreement; address lengths; empty/placeholder indicators; native-script flag; S1-frequency of the house-number+street key.
- Retrieval/context: cosine scores and ranks in each space, number of candidates, rank and gap to best/second within the S2/S3 record's S1 list and within the S1's list.
- Stage-2 only: stage-1 probability, its rank, gap to best/second and the sum of competitors within the record's S1 list, rank/gap/sum within the S1's list, and the number of confident (p1 > 0.5) candidates per S1 overall and per source.

**Model type:** LightGBM binary classifiers (MIT licence), 255 leaves, lr 0.08, up to 800 rounds with early stopping. Stage 1 uses two models trained on disjoint S1 folds to produce out-of-fold scores for all training pairs; stage 2 is trained on the OOF-pruned set of two further folds. Validation always uses a held-out S1 fold.
**Threshold selection method:** each S2/S3 record is assigned only to its highest-probability S1 (many-to-one constraint), and a global probability threshold is chosen by maximising validation macro F0.5. An expected-F0.5 per-S1 set selector was also tried; it was not better than the tuned threshold (0.9657 vs 0.9662).

---

## 5. Results & Error Analysis

- **Public leaderboard score of this submission:** 0.966256
- **F_0.5 Score (macro, held-out S1 fold, 220,682 S1):** v1 stage 1 = 0.9662; v2 stage 2 = 0.9694; **final (v3: + ambiguity-count and house-number-difference features, wider blocking) stage 1 = 0.9706, stage 2 = 0.9732**; ceiling with a perfect classifier on our candidates = 0.9842.
- **Per country (stage 1):** US 0.972, India 0.957. France (unseen): predicted-empty rate 5.5% and ~3.4 matches/S1, in line with train statistics (5.6%, 3.46).
- **Common false positives:** same business name at an adjacent house number (9407 vs 9408 Tower Bridge Rd); name-only records whose name is shared by several S1; generic names at the same building.
- **Common false negatives:** true matches whose house number was perturbed (7025 vs 7013) together with a noisy name; empty-address fragments with generic names (blocking misses); heavy name replacement (domain names, aliases).

---

### 5.1 Experiments (version history)

| Version | Change | Validation macro F0.5 |
| --- | --- | --- |
| v1 | Multi-space sparse blocking + stage-1 LightGBM + many-to-one assignment (thr 0.70) | 0.9662 |
| v2 | + out-of-fold stage-1 pruning (p1 >= 0.01) + stage-2 LightGBM on probability-context features (thr 0.675) | 0.9694 |
| **v3 (submitted)** | + name/address ambiguity counts, numeric house-number difference, wider blocking (4/3/4), thr 0.725 | **0.9732** |
| v4 (developed after the final upload; not submitted) | + forward S1->record retrieval, character-trigram retrieval for name-only records, uncapped composite tokens, sibling-corroboration and competitor-context features | 0.9768 |

Diagnostics that drove v4: 54% of blocking misses had name and address overlap with the true S1 but were outranked by same-street look-alikes after house-number perturbation; 33% were empty-address name-only records; widening top-k alone recovers little. Expected-F0.5 set selection and k-dependent thresholds were evaluated and did not beat a tuned global threshold.

## 6. Conclusion

Exploiting the dataset's many-to-one structure at every stage made a laptop-scale pipeline both accurate and compact: reverse-direction retrieval, pruning, context stacking, and assignment decoding. Data-learned normalisation (the Indic dictionary) and country-agnostic features carry over to unseen countries. Precision is already high; the remaining headroom is mainly blocking recall on empty-address, generic-name fragments.

---

## Appendix

### A. Code Artefacts

`src/` — see the repository README. Entry point `scripts/run_all.sh` runs
`step1_prep.py` → `step2_block.py train|test` → `step3_train.py` → `step5_stage2_train.py` → `step6_stage2_predict.py`,
writing `output/matching_results.tsv` and `output/candidate_pairs.tsv`.

### B. Additional Results

Stage-2 validation threshold sweep (macro F0.5): 0.3 → 0.9624, 0.5 → 0.9679, 0.6 → 0.9692, 0.65 → 0.9694, 0.7 → 0.9694, 0.8 → 0.9690. (v2). Final v3 sweep: 0.5 → 0.9718, 0.6 → 0.9728, 0.65 → 0.9731, 0.7 → 0.9732, 0.75 → 0.9732, 0.8 → 0.9729. Chosen: 0.725.

Top stage-2 features by gain: gap between this pair's stage-1 probability and the record's second-best S1 (`pq_gap_second`), stage-1 probability (`p1`), gap to the S1's best candidate, sum of competitors' probabilities (per S1 and per record), candidate counts, full-name ratio and address similarities.

Run time on an M2 Pro laptop (12 cores, 16 GB): normalisation 2 min, blocking 5.5 min per split, feature building ~12 s per million pairs, full pipeline ~1.5 h, peak RAM ~8 GB.
