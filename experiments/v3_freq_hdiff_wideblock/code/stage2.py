import os
import numpy as np
import polars as pl
import lightgbm as lgb
from config import WORK_DIR, N_THREADS
from features import pair_features

P_PRUNE = float(os.environ.get("ER_P_PRUNE", "0.01"))
CHUNK = 2_000_000
LGB_PARAMS = dict(objective="binary", learning_rate=0.08, num_leaves=255, min_data_in_leaf=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=255,
                  num_threads=N_THREADS, verbose=-1, seed=0)


def to_x(d: pl.DataFrame, cols):
    return d.select([pl.col(x).cast(pl.Float32) for x in cols]).to_numpy()


def score_stage1(c: pl.DataFrame, recs: dict, models: list, cols: list, pick=None) -> pl.DataFrame:
    """Stage-1 probability for every candidate pair. pick(chunk_df) -> index of model per row (for OOF), else average."""
    out = []
    for st in range(0, c.height, CHUNK):
        d = pair_features(c.slice(st, CHUNK), recs)
        X = to_x(d, cols)
        if pick is None:
            p = np.mean([m.predict(X, num_iteration=m.best_iteration or None) for m in models], axis=0)
        else:
            idx = pick(d)
            p = np.empty(d.height, dtype=np.float64)
            for i, m in enumerate(models):
                sel = idx == i
                if sel.any():
                    p[sel] = m.predict(X[sel], num_iteration=m.best_iteration or None)
        out.append(d.select("src", "c_rid", "s1_rid").with_columns(pl.Series("p1", p.astype(np.float32))))
        print(f"    stage1 scored {st + d.height:,}/{c.height:,}", flush=True)
    return pl.concat(out)


def p_context(c: pl.DataFrame) -> pl.DataFrame:
    """Context of stage-1 probabilities within each S2/S3 record's S1 list and each S1's candidate list."""
    p = pl.col("p1")
    q = ["src", "c_rid"]
    return c.with_columns(
        p.rank("ordinal", descending=True).over(q).cast(pl.UInt8).alias("pq_rank"),
        (p - p.max().over(q)).alias("pq_gap_best"),
        (p.sum().over(q) - p).alias("pq_other_sum"),
        p.rank("ordinal", descending=True).over("s1_rid").cast(pl.UInt16).alias("ps_rank"),
        (p - p.max().over("s1_rid")).alias("ps_gap_best"),
        (p.sum().over("s1_rid") - p).alias("ps_other_sum"),
        (p > 0.5).sum().over("s1_rid").cast(pl.UInt16).alias("ps_n_confident"),
        (p > 0.5).sum().over(["s1_rid", "src"]).cast(pl.UInt16).alias("ps_n_conf_src"),
        pl.len().over("s1_rid").cast(pl.UInt16).alias("ps_ncand"),
        pl.len().over(q).cast(pl.UInt8).alias("pq_ncand"),
    ).with_columns(
        (p - p.filter(p < p.max()).max().over(q).fill_null(0)).alias("pq_gap_second"),
    )
