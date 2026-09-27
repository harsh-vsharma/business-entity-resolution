# v4 — multi-retriever blocking + context-rich stage 2 (in progress)

Built on v3. Diagnosis on v3 (`work4/diag_miss.log`, `diag_val.log`): blocking missed 4.0% of true pairs;
54% of misses had name AND address overlap with the true S1 but were outranked (common-name tokens deleted by
the df-cap made those records address-only, then house-number perturbation left same-street ties); 33% were
empty-address name-only records (typos/leet/domain names); 13% address-only. Widening top-k recovers little
(top-20 in the combined space recovers only ~1/3 of misses). Competition-corrected validation = plain validation
(0.9732 both), so local scores are reliable.

Changes:
- Blocking tokens: composite tokens (concatenated name `c:`, name bigram `b:`, number+word `h:`, first-two-digits+word
  `h2:`, name-token+postcode `p:`) are never df-capped; unigram caps: combined 5000, name 10000, address 3000.
- Retrievers (`ER_KINDS=all:4,name:3,addr:6,fwd:3,cng:5`): combined top-4, name top-3, address top-6, forward
  S1 -> top-3 records per source in the combined space, character-trigram core-name retrieval (top-5) for records
  with <= 2 address tokens.
- Stage 1: models A (S1 fold 0) and B (fold 1); OOF p1 = B on fold 0, A on fold 1, average elsewhere; test = average.
- Stage 2 (trained on folds 4-8, val fold 9): + sibling corroboration (similarity of the record to the S1's other
  confident candidates), + competitor context on raw similarities (best other candidate's name/address sims,
  house-number agreement counts, own-minus-best-other gaps), + house-number prefix/suffix/length features.
- Decoding: argmax assignment with global threshold; k-dependent thresholds evaluated (`decode.assign_k`).

Train blocking result: union recall **96.64%** (v3: 95.99%) at 99.6M raw pairs (45/S1). Per retriever: combined
top-4 95.2%, address top-6 83.3%, forward top-3/source 86.0% (of pairs), name top-3 54.4%, trigram top-5 3.4%
(name-only records). Time 31 min on train (forward retriever is the slow part).

Stage 1 (fold 0, 10M pairs, 500 rounds): val macro F0.5 **0.9716** at thr 0.7 (v3 stage 1: 0.9706).
Pruning p1 >= 0.01 keeps 9.0M train pairs (4.08/S1) holding **96.5% of ALL true pairs** (v3: 96.0%).
Engineering notes: with 100M raw pairs the 16 GB machine thrashed until candidate preparation was made
memory-lean (one window op at a time, fold filtering, label join against the 7.6M positives, positional
attach of stage-1 scores, feature chunks spilled to Parquet). Stage-1 model B was dropped for time.
