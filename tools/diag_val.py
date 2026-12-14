import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import polars as pl, sys
from metrics import macro_f05
from step1_prep import load_gt
from config import WORK_DIR
W = sys.argv[1] if len(sys.argv) > 1 else WORK_DIR
va = pl.read_parquet(f'{W}/val_preds2.parquet')  # fold-9 kept pairs: src,c_rid,s1_rid,y,p1,p2
p1 = pl.read_parquet(f'{W}/train_p1.parquet')
best = p1.sort('p1', descending=True).unique(['src', 'c_rid'], keep='first').select('src', 'c_rid', pl.col('s1_rid').alias('best_s1'), pl.col('p1').alias('best_p1'))
va = va.join(best, on=['src', 'c_rid'], how='left')
va = va.with_columns((pl.col('best_s1') % 10 != 9).alias('taken_elsewhere'), (pl.col('best_s1') == pl.col('s1_rid')).alias('is_global_argmax'))
print('val pairs', va.height, 'taken elsewhere', va['taken_elsewhere'].mean(), 'positives taken elsewhere', va.filter('y')['taken_elsewhere'].mean())
ids1 = pl.read_parquet(f'{W}/norm_train_s1.parquet', columns=['rid', 'entity_id', 'country'])
ids23 = pl.concat([pl.read_parquet(f'{W}/norm_train_s{k}.parquet', columns=['rid', 'entity_id']).with_columns(pl.lit(k, dtype=pl.UInt8).alias('src')) for k in (2, 3)])
gt = load_gt().join(ids1.rename({'entity_id': 's1_id'}), on='s1_id').filter(pl.col('rid') % 10 == 9)
wid = lambda d: d.join(ids1.rename({'rid': 's1_rid', 'entity_id': 's1_id'}), on='s1_rid').join(ids23.rename({'rid': 'c_rid', 'entity_id': 'c_id'}), on=['src', 'c_rid']).select('s1_id', 'c_id')
def dec(d, thr, prob='p2'):
    return d.filter(pl.col(prob) >= thr).sort(prob, descending=True).unique(['src', 'c_rid'], keep='first')
G = gt.select('s1_id', 'matched')
for thr in [0.5, 0.6, 0.65, 0.7, 0.725, 0.75, 0.8]:
    a = macro_f05(wid(dec(va, thr)), G)
    b = macro_f05(wid(dec(va.filter(~pl.col('taken_elsewhere')), thr)), G)
    print(f'thr={thr}: pessimistic(v3 style)={a:.4f}  corrected(global p1-argmax competition)={b:.4f}')
# decomposition at 0.725 corrected, by country
d = dec(va.filter(~pl.col('taken_elsewhere')), 0.725)
pred = wid(d)
pos = G.explode('matched').drop_nulls('matched').rename({'matched': 'c_id'})
ng = gt.select('s1_id', 'country', pl.col('matched').list.len().alias('ng'))
npd = pred.group_by('s1_id').len().rename({'len': 'np'}); tp = pred.join(pos, on=['s1_id', 'c_id']).group_by('s1_id').len().rename({'len': 'tp'})
x = ng.join(npd, on='s1_id', how='left').join(tp, on='s1_id', how='left').fill_null(0)
P = pl.col('tp') / pl.col('np'); R = pl.col('tp') / pl.col('ng')
x = x.with_columns(pl.when((pl.col('np') == 0) & (pl.col('ng') == 0)).then(1.0).when((pl.col('np') == 0) | (pl.col('ng') == 0) | (pl.col('tp') == 0)).then(0.0).otherwise(1.25 * P * R / (0.25 * P + R)).alias('f'))
print(x.group_by('country').agg(pl.col('f').mean(), pl.len()))
N = x.height
print('FP pairs', (x['np'] - x['tp']).sum(), 'FN pairs', (x['ng'] - x['tp']).sum(), 'TP', x['tp'].sum())
print('loss: singleton FP', x.filter(pl.col('ng') == 0).select((1 - pl.col('f')).sum()).item() / N, ' nonsingleton empty', x.filter((pl.col('ng') > 0) & (pl.col('np') == 0)).height / N, ' partial', x.filter((pl.col('ng') > 0) & (pl.col('np') > 0)).select((1 - pl.col('f')).sum()).item() / N)
# ceiling with perfect classifier on kept candidates (excluding taken elsewhere) and on all raw cands
print('ceiling perfect on kept cands:', macro_f05(wid(va.filter('y')), G))
lab = pl.read_parquet(f'{W}/cands_train_labels.parquet').filter(pl.col('y') & (pl.col('s1_rid') % 10 == 9))
print('ceiling perfect on raw cands:', macro_f05(wid(lab), G))
