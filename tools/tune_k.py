import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import polars as pl, sys, json
from metrics import macro_f05
from decode import assign, assign_k
from step1_prep import load_gt
from step4_predict import write_lists
W = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else None
va = pl.read_parquet(f'{W}/val_preds2.parquet')
if 'best_s1' in va.columns:
    va = va.filter((pl.col('best_s1') % 10 == 9) | pl.col('best_s1').is_null())
ids1 = pl.read_parquet(f'{W}/norm_train_s1.parquet', columns=['rid', 'entity_id'])
ids23 = pl.concat([pl.read_parquet(f'{W}/norm_train_s{k}.parquet', columns=['rid', 'entity_id']).with_columns(pl.lit(k, dtype=pl.UInt8).alias('src')) for k in (2, 3)])
wid = lambda d: d.join(ids1.rename({'rid': 's1_rid', 'entity_id': 's1_id'}), on='s1_rid').join(ids23.rename({'rid': 'c_rid', 'entity_id': 'c_id'}), on=['src', 'c_rid']).select('s1_id', 'c_id')
G = load_gt().join(ids1.rename({'entity_id': 's1_id'}), on='s1_id').filter(pl.col('rid') % 10 == 9).select('s1_id', 'matched')
base = {t: macro_f05(wid(assign(va, t, 'p2')), G) for t in (0.7, 0.725, 0.75)}
print('global thr:', {k: round(v, 5) for k, v in base.items()})
best_global = max(base.values())
thr = {0: 0.725, 1: 0.725, 2: 0.725, 3: 0.725}
grid = {0: [0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.725], 1: [0.6, 0.65, 0.7, 0.725, 0.75], 2: [0.65, 0.7, 0.725, 0.75, 0.8], 3: [0.65, 0.7, 0.725, 0.75, 0.8, 0.85]}
score = lambda th, cf: macro_f05(wid(assign_k(va, th, 'p2', conf=cf)), G)
best_conf = 0.9
for sweep in range(2):
    for kk in (0, 1, 2, 3):
        res = {}
        for v in grid[kk]:
            th = dict(thr); th[kk] = v; res[v] = score(th, best_conf)
        thr[kk] = max(res, key=res.get)
        print(f'sweep {sweep} k={kk}: {[(v, round(s, 5)) for v, s in res.items()]} -> {thr[kk]}', flush=True)
for cf in (0.8, 0.9, 0.95):
    print('conf', cf, round(score(thr, cf), 5))
final = score(thr, best_conf)
print(f'k-dependent thresholds {thr} conf={best_conf}: {final:.5f} vs best global {best_global:.5f} (gain {final-best_global:+.5f})')
json.dump({'thr_by_k': thr, 'conf': best_conf, 'val_k': final, 'val_global': best_global}, open(f'{W}/decode_k.json', 'w'))
if OUT and final - best_global >= 0.0003:
    import os; os.makedirs(OUT, exist_ok=True)
    pr = pl.read_parquet(f'{W}/test_preds2.parquet')
    t1 = pl.read_parquet(f'{W}/norm_test_s1.parquet', columns=['rid', 'entity_id']); t23 = pl.concat([pl.read_parquet(f'{W}/norm_test_s{k}.parquet', columns=['rid', 'entity_id']).with_columns(pl.lit(k, dtype=pl.UInt8).alias('src')) for k in (2, 3)])
    widt = lambda d: d.join(t1.rename({'rid': 's1_rid', 'entity_id': 's1_id'}), on='s1_rid').join(t23.rename({'rid': 'c_rid', 'entity_id': 'c_id'}), on=['src', 'c_rid']).select('s1_id', 'c_id')
    s1_ids = t1.select(pl.col('entity_id').alias('s1_id'))
    m = widt(assign_k(pr, thr, 'p2', conf=best_conf))
    write_lists(s1_ids, m, 'matched_entity_ids', f'{OUT}/matching_results.tsv')
    write_lists(s1_ids, widt(pr), 'candidate_entity_ids', f'{OUT}/candidate_pairs.tsv')
    print('wrote', OUT, 'matches', m.height)
