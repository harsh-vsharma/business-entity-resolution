import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import polars as pl, numpy as np, sys, time
import blocking as B
from prep import blocking_tokens
from step1_prep import load_gt
from sparse_dot_topn import sp_matmul_topn
from config import WORK_DIR
W = sys.argv[1] if len(sys.argv) > 1 else WORK_DIR
t = time.time()
cols = ['rid', 'entity_id', 'country', 'core_toks', 'name_n', 'addr_toks', 'nums', 'words', 'hnum', 'name_indic']
s1 = pl.read_parquet(f'{W}/norm_train_s1.parquet', columns=cols)
s23 = pl.concat([pl.read_parquet(f'{W}/norm_train_s{k}.parquet', columns=cols).with_columns(pl.lit(k, dtype=pl.UInt8).alias('src')) for k in (2, 3)])
gt = load_gt().explode('matched').drop_nulls('matched')
pos = (gt.join(s1.select(pl.col('entity_id').alias('s1_id'), pl.col('rid').alias('s1_rid')), on='s1_id')
         .join(s23.select(pl.col('entity_id').alias('matched'), pl.col('rid').alias('c_rid'), 'src'), on='matched')
         .select('src', 'c_rid', 's1_rid'))
cands = pl.read_parquet(f'{W}/cands_train.parquet', columns=['src', 'c_rid', 's1_rid'])
miss = pos.join(cands, on=['src', 'c_rid', 's1_rid'], how='anti')
print('positives', pos.height, 'missed', miss.height, f'{miss.height/pos.height:.4f}', f'{time.time()-t:.0f}s', flush=True)
q_has = cands.select('src', 'c_rid').unique().with_columns(pl.lit(True).alias('q_has_cand'))
m = (miss.join(s1.rename(lambda c: 's_' + c), left_on='s1_rid', right_on='s_rid')
         .join(s23.rename(lambda c: c if c == 'src' else 'c_' + c), on=['src', 'c_rid'])
         .join(q_has, on=['src', 'c_rid'], how='left').with_columns(pl.col('q_has_cand').fill_null(False)))
m = m.with_columns(
    (pl.col('c_addr_toks').list.len() == 0).alias('c_addr_empty'),
    (pl.col('c_addr_toks').list.len() <= 2).alias('c_addr_short'),
    pl.col('s_core_toks').list.set_intersection('c_core_toks').list.len().alias('name_ov'),
    pl.col('s_addr_toks').list.set_intersection('c_addr_toks').list.len().alias('addr_ov'),
    (pl.col('s_hnum') == pl.col('c_hnum')).fill_null(False).alias('hn_eq'),
    (pl.col('c_core_toks').list.len() == 0).alias('c_core_empty'),
)
print(m.group_by('s_country').agg(pl.len(), pl.col('c_addr_empty').mean(), pl.col('c_addr_short').mean(), pl.col('c_name_indic').mean().alias('c_indic'),
      (pl.col('name_ov') == 0).mean().alias('no_name_ov'), (pl.col('addr_ov') == 0).mean().alias('no_addr_ov'), pl.col('hn_eq').mean(),
      pl.col('q_has_cand').mean(), pl.col('c_core_empty').mean(), (pl.col('src') == 2).mean().alias('is_s2')), flush=True)
print(m.group_by(pl.col('c_addr_empty'), (pl.col('name_ov') == 0).alias('no_name'), (pl.col('addr_ov') == 0).alias('no_addr')).len().sort('len', descending=True), flush=True)
# rank diagnostics per country on a sample
for ctry in ['US', 'India']:
    smp = m.filter(pl.col('s_country') == ctry).sample(min(4000, m.filter(pl.col('s_country') == ctry).height), seed=0)
    S = s1.filter(pl.col('country') == ctry).with_row_index('row')
    t1 = blocking_tokens(S, 'all').join(S.select('rid', 'row'), on='rid').select('row', 'h')
    n1 = S.height
    df = t1.group_by('h').len().rename({'len': 'df'}).with_columns((np.log((n1 + 1) / (pl.col('df') + 1)) + 1.0).cast(pl.Float32).alias('idf'), (pl.col('df') <= B.DF_CAP).alias('keep')).with_row_index('col')
    ncol = df.height
    S1 = B._csr(B._weights(t1, df), n1, ncol); S1T = S1.T.tocsr()
    Q = s23.rename({'rid': 'c_rid'}).join(smp.select('src', 'c_rid', 's1_rid'), on=['src', 'c_rid']).with_row_index('row').rename({'c_rid': 'rid'})
    tq = blocking_tokens(Q, 'all').join(Q.select('rid', 'row'), on='rid').select('row', 'h')
    Qm = B._csr(B._weights(tq, df), Q.height, ncol)
    C = sp_matmul_topn(Qm, S1T, top_n=200, threshold=0.0, sort=True, n_threads=12).tocoo()
    res = pl.DataFrame({'qrow': C.row.astype(np.uint32), 'srow': C.col.astype(np.uint32), 'score': C.data}).with_columns(pl.col('score').rank('ordinal', descending=True).over('qrow').alias('rank'))
    truth = Q.select('row', 's1_rid').join(S.select(pl.col('rid').alias('s1_rid'), pl.col('row').alias('srow')), on='s1_rid').rename({'row': 'qrow'})
    r = truth.join(res, on=['qrow', 'srow'], how='left')
    rk = r['rank']
    print(f'[{ctry}] reverse (record->S1, all space) rank of true S1 among {n1} S1: <=5 {(rk<=5).mean():.3f} <=10 {(rk<=10).mean():.3f} <=20 {(rk<=20).mean():.3f} <=50 {(rk<=50).mean():.3f} <=200 {(rk<=200).mean():.3f} not-in-200 {rk.is_null().mean():.3f}', flush=True)
    nz = pl.Series(np.diff(Qm.indptr)); print(f'[{ctry}] query nnz==0 frac {(nz==0).mean():.3f}', flush=True)
    # forward: true S1 -> all S2/S3 of country
    C23 = s23.filter(pl.col('country') == ctry).with_row_index('row')
    t23 = blocking_tokens(C23, 'all').join(C23.select('rid', 'row'), on='rid').select('row', 'h')
    Cm = B._csr(B._weights(t23, df), C23.height, ncol); CmT = Cm.T.tocsr()
    QS = S.join(smp.select('s1_rid').unique(), left_on='rid', right_on='s1_rid').with_row_index('qrow')
    F = sp_matmul_topn(S1[QS['row'].to_numpy()], CmT, top_n=50, threshold=0.0, sort=True, n_threads=12).tocoo()
    fres = pl.DataFrame({'qrow': F.row.astype(np.uint32), 'crow': F.col.astype(np.uint32), 'score': F.data}).with_columns(pl.col('score').rank('ordinal', descending=True).over('qrow').alias('rank'))
    ftruth = (smp.select('src', 'c_rid', 's1_rid').join(QS.select(pl.col('rid').alias('s1_rid'), 'qrow'), on='s1_rid')
              .join(C23.select('src', pl.col('rid').alias('c_rid'), pl.col('row').alias('crow')), on=['src', 'c_rid']))
    fr = ftruth.join(fres, on=['qrow', 'crow'], how='left')['rank']
    print(f'[{ctry}] forward (S1->record) rank of missed record among S2/S3: <=3 {(fr<=3).mean():.3f} <=5 {(fr<=5).mean():.3f} <=10 {(fr<=10).mean():.3f} <=20 {(fr<=20).mean():.3f} <=50 {(fr<=50).mean():.3f}', flush=True)
    both = pl.DataFrame({'rev': rk.to_numpy(), 'fwd': fr.to_numpy()}) if len(rk) == len(fr) else None
    ex = r.join(Q.select('row', 'name_n', 'addr_toks', 'src', pl.col('rid').alias('c_rid')), left_on='qrow', right_on='row').join(smp.select('src', 'c_rid', 's_name_n', 's_addr_toks'), on=['src', 'c_rid']).filter(pl.col('rank').is_null() | (pl.col('rank') > 20))
    pl.Config.set_fmt_str_lengths(60); pl.Config.set_tbl_width_chars(240)
    print(ex.select('rank', 's_name_n', 'name_n', pl.col('s_addr_toks').list.join(' '), pl.col('addr_toks').list.join(' ')).head(20), flush=True)
    print(f'{time.time()-t:.0f}s', flush=True)
