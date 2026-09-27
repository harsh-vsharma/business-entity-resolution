import os
import numpy as np
import polars as pl
import lightgbm as lgb
from rapidfuzz import process, fuzz
from config import WORK_DIR, N_THREADS
from features import pair_features

P_PRUNE = float(os.environ.get("ER_P_PRUNE", "0.01"))
CHUNK = 2_000_000
SIB_K = int(os.environ.get("ER_SIB_K", "5"))
SIB_PMIN = float(os.environ.get("ER_SIB_PMIN", "0.3"))
LGB_PARAMS = dict(objective="binary", learning_rate=0.08, num_leaves=255, min_data_in_leaf=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=255,
                  num_threads=N_THREADS, verbose=-1, seed=0)


def to_x(d: pl.DataFrame, cols):
    return d.select([pl.col(x).cast(pl.Float32) for x in cols]).to_numpy()


def score_stage1(c: pl.DataFrame, recs: dict, models: list, cols: list, pick=None) -> pl.DataFrame:
    """Stage-1 probability per candidate pair. pick(chunk) -> per-row 0 (model A), 1 (model B), 2 (average);
    None = average of all models."""
    out = []
    for st in range(0, c.height, CHUNK):
        d = pair_features(c.slice(st, CHUNK), recs)
        X = to_x(d, cols)
        if pick is None or len(models) == 1:
            p = np.mean([m.predict(X, num_iteration=m.best_iteration or None) for m in models], axis=0)
        else:
            idx = pick(d)
            pa = models[0].predict(X, num_iteration=models[0].best_iteration or None)
            pb = models[1].predict(X, num_iteration=models[1].best_iteration or None)
            p = np.where(idx == 0, pa, np.where(idx == 1, pb, 0.5 * (pa + pb)))
        out.append(d.select("src", "c_rid", "s1_rid").with_columns(pl.Series("p1", p.astype(np.float32))))
        print(f"    stage1 scored {st + d.height:,}/{c.height:,}", flush=True)
    return pl.concat(out)


def p_context(c: pl.DataFrame) -> pl.DataFrame:
    """Context of stage-1 probabilities within each S2/S3 record's S1 list and each S1's candidate list."""
    p = pl.col("p1")
    q = ["src", "c_rid"]
    c = c.with_columns(p.rank("ordinal", descending=True).over(q).cast(pl.UInt32).alias("pq_rank"))
    c = c.with_columns((p - p.max().over(q)).alias("pq_gap_best"))
    c = c.with_columns((p.sum().over(q) - p).alias("pq_other_sum"))
    c = c.with_columns(p.rank("ordinal", descending=True).over("s1_rid").cast(pl.UInt32).alias("ps_rank"))
    c = c.with_columns((p - p.max().over("s1_rid")).alias("ps_gap_best"))
    c = c.with_columns((p.sum().over("s1_rid") - p).alias("ps_other_sum"))
    c = c.with_columns((p > 0.5).sum().over("s1_rid").cast(pl.UInt32).alias("ps_n_confident"))
    c = c.with_columns((p > 0.5).sum().over(["s1_rid", "src"]).cast(pl.UInt32).alias("ps_n_conf_src"))
    c = c.with_columns(pl.len().over("s1_rid").cast(pl.UInt32).alias("ps_ncand"))
    c = c.with_columns(pl.len().over(q).cast(pl.UInt32).alias("pq_ncand"))
    return c.with_columns((p - p.filter(p < p.max()).max().over(q).fill_null(0)).alias("pq_gap_second"))


def build_features_spill(c: pl.DataFrame, recs: dict, tag: str) -> str:
    """pair_features in chunks, each spilled to Parquet (keeps only one chunk of joined strings in memory)."""
    import glob
    d = os.path.join(WORK_DIR, f"feat_{tag}")
    os.makedirs(d, exist_ok=True)
    for f in glob.glob(os.path.join(d, "*.parquet")):
        os.remove(f)
    for i, st in enumerate(range(0, c.height, CHUNK)):
        pair_features(c.slice(st, CHUNK), recs).write_parquet(os.path.join(d, f"{i:03d}.parquet"))
        print(f"    features {st + min(CHUNK, c.height - st):,}/{c.height:,}", flush=True)
    return d


def _cp(a, b, scorer):
    return process.cpdist(a, b, scorer=scorer, workers=-1).astype(np.float32)


def sibling_features(c: pl.DataFrame, recs: dict, n_chunks: int = 6) -> pl.DataFrame:
    """For each candidate pair (S1, c): how well c agrees with the other confident candidates ("siblings") of
    the same S1 — corroborates address-only or name-only matches."""
    c23 = pl.concat([recs[k].select("rid", "name_n", "addr_n", "hnum").with_columns(pl.lit(k, dtype=pl.UInt8).alias("src"))
                     for k in (2, 3)]).rename({"rid": "c_rid"})
    x = c.select("src", "c_rid", "s1_rid", "p1").join(c23, on=["src", "c_rid"], how="left")
    sib = (x.filter(pl.col("p1") >= SIB_PMIN)
           .with_columns(pl.col("p1").rank("ordinal", descending=True).over("s1_rid").alias("_r"))
           .filter(pl.col("_r") <= SIB_K)
           .select("s1_rid", pl.col("src").alias("sib_src"), pl.col("c_rid").alias("sib_rid"), pl.col("name_n").alias("sib_name"),
                   pl.col("addr_n").alias("sib_addr"), pl.col("hnum").alias("sib_hnum"), pl.col("p1").alias("sib_p1")))
    outs = []
    for i in range(n_chunks):
        xi = x.filter(pl.col("s1_rid") % n_chunks == i)
        j = xi.join(sib.filter(pl.col("s1_rid") % n_chunks == i), on="s1_rid", how="inner")
        j = j.filter(~((pl.col("src") == pl.col("sib_src")) & (pl.col("c_rid") == pl.col("sib_rid"))))
        if j.height == 0:
            continue
        j = j.with_columns(
            pl.Series("sn", _cp(j["name_n"].to_list(), j["sib_name"].to_list(), fuzz.token_set_ratio)),
            pl.Series("sa", _cp(j["addr_n"].to_list(), j["sib_addr"].to_list(), fuzz.token_set_ratio)),
            pl.Series("sr", _cp(j["name_n"].to_list(), j["sib_name"].to_list(), fuzz.ratio)),
            (pl.col("hnum") == pl.col("sib_hnum")).cast(pl.Int8).fill_null(0).alias("sh"),
        )
        outs.append(j.group_by("src", "c_rid", "s1_rid").agg(
            pl.col("sn").max().alias("sib_name_max"), pl.col("sa").max().alias("sib_addr_max"),
            pl.col("sr").max().alias("sib_ratio_max"), pl.col("sh").max().alias("sib_hn_eq_any"),
            (pl.col("sn") * pl.col("sib_p1")).max().alias("sib_name_wmax"),
            (pl.col("sa") * pl.col("sib_p1")).max().alias("sib_addr_wmax"),
            pl.col("sib_p1").max().alias("sib_p1_max"), pl.len().cast(pl.UInt8).alias("sib_n"),
            (pl.col("src") != pl.col("sib_src")).sum().cast(pl.UInt8).alias("sib_n_other_src"),
        ))
        print(f"    siblings chunk {i+1}/{n_chunks}: {j.height:,} pairs", flush=True)
    agg = pl.concat(outs)
    out = c.join(agg, on=["src", "c_rid", "s1_rid"], how="left")
    return out.with_columns([pl.col(k).fill_null(-1.0) for k in ("sib_name_max", "sib_addr_max", "sib_ratio_max", "sib_name_wmax", "sib_addr_wmax", "sib_p1_max")]
                            + [pl.col(k).fill_null(0) for k in ("sib_hn_eq_any", "sib_n", "sib_n_other_src")])


def _max_other_cols(f: pl.DataFrame, x: str, g, out: str) -> pl.DataFrame:
    """Same semantics as stage2._max_other but with plain (vectorised) window aggregations."""
    v = pl.col(x)
    f = f.with_columns(v.max().over(g).alias("_t1"))
    f = f.with_columns((v == pl.col("_t1")).sum().over(g).alias("_n1"),
                       pl.when(v < pl.col("_t1")).then(v).otherwise(None).max().over(g).alias("_t2"))
    f = f.with_columns(pl.when((v == pl.col("_t1")) & (pl.col("_n1") == 1)).then(pl.col("_t2")).otherwise(pl.col("_t1"))
                       .fill_null(-1).alias(out))
    return f.drop("_t1", "_n1", "_t2")


def competitor_context(f: pl.DataFrame) -> pl.DataFrame:
    q = ["src", "c_rid"]
    for x in ("n_ratio", "a_tset", "core_jacc", "addr_jacc", "c_tset", "hnum_eq", "sc_best"):
        f = _max_other_cols(f, x, q, f"qo_{x}")
        f = _max_other_cols(f, x, "s1_rid", f"so_{x}")
    f = f.with_columns((pl.col("hnum_eq") == 1).sum().over(q).cast(pl.UInt32).alias("q_n_hnum_eq"))
    f = f.with_columns((pl.col("hnum_eq") == 1).sum().over("s1_rid").cast(pl.UInt32).alias("s_n_hnum_eq"))
    f = f.with_columns(pl.col("h_absdiff").min().over(q).alias("q_min_habsdiff"))
    f = f.with_columns(pl.col("h_absdiff").min().over("s1_rid").alias("s_min_habsdiff"))
    return f.with_columns(
        (pl.col("n_ratio") - pl.col("qo_n_ratio")).alias("qd_n_ratio"),
        (pl.col("a_tset") - pl.col("qo_a_tset")).alias("qd_a_tset"),
        (pl.col("n_ratio") - pl.col("so_n_ratio")).alias("sd_n_ratio"),
        (pl.col("a_tset") - pl.col("so_a_tset")).alias("sd_a_tset"),
    )


