import os, sys, time, json
import numpy as np
import polars as pl
import lightgbm as lgb
from config import WORK_DIR, N_THREADS
from features import load_records, pair_features, context_features, feature_columns
from metrics import macro_f05
from decode import assign
from step1_prep import load_gt

NFOLD = 10
TRAIN_FOLDS = [int(x) for x in os.environ.get("ER_TRAIN_FOLDS", "0,1").split(",")]
VAL_FOLD = 9
CHUNK = 2_000_000
PRUNE_RANK = int(os.environ.get("ER_PRUNE_RANK", "99"))
MODEL_NAME = os.environ.get("ER_MODEL_NAME", "model_lgb.txt")
META_NAME = os.environ.get("ER_META_NAME", "train_meta.json")


def prep_cands(split: str, folds=None) -> pl.DataFrame:
    """Raw candidates + retrieval-score context, computed one window at a time to bound memory; optionally
    restricted to S1 folds afterwards (context is always computed over all candidates)."""
    path = os.path.join(WORK_DIR, f"cands_{split}.parquet")
    schema = pl.read_parquet_schema(path)
    sc = [x for x in schema if x.startswith("sc_")]
    rk = [x for x in schema if x.startswith("rk_")]
    c = pl.read_parquet(path, columns=["src", "c_rid", "s1_rid"] + sc + rk)
    c = c.with_columns([pl.col(x).fill_null(0.0) for x in sc] + [pl.col(x).fill_null(9) for x in rk])
    c = c.with_columns(pl.max_horizontal(sc).alias("sc_best"), pl.min_horizontal(rk).alias("rk_min"),
                       pl.sum_horizontal([pl.col(x).cast(pl.Float32) for x in sc]).alias("sc_sum"),
                       pl.sum_horizontal([(pl.col(x) < 9).cast(pl.UInt8) for x in rk]).alias("n_retrievers"))
    if PRUNE_RANK < 99:
        c = c.filter(pl.col("rk_min") <= PRUNE_RANK)
    q = ["src", "c_rid"]; s = pl.col("sc_best")
    c = c.with_columns(pl.len().over(q).cast(pl.UInt32).alias("q_ncand"))
    c = c.with_columns((s - s.max().over(q)).alias("q_gap_best"))
    c = c.with_columns(s.rank("ordinal", descending=True).over(q).cast(pl.UInt32).alias("q_rank"))
    c = c.with_columns(pl.len().over("s1_rid").cast(pl.UInt32).alias("s_ncand"))
    c = c.with_columns((s - s.max().over("s1_rid")).alias("s_gap_best"))
    c = c.with_columns(s.rank("ordinal", descending=True).over("s1_rid").cast(pl.UInt32).alias("s_rank"))
    c = c.with_columns(pl.len().over(["s1_rid", "src"]).cast(pl.UInt32).alias("s_ncand_src"))
    c = c.with_columns((s - s.filter(s < s.max()).max().over(q).fill_null(0)).alias("q_gap_second"))
    if folds is not None:
        c = c.filter((pl.col("s1_rid") % NFOLD).is_in(folds))
    return c


def add_labels(c: pl.DataFrame) -> pl.DataFrame:
    """y = pair is a true match (join against the 7.6M positive pairs, not a 100M-row label table)."""
    ids1 = pl.read_parquet(os.path.join(WORK_DIR, "norm_train_s1.parquet"), columns=["rid", "entity_id"])
    ids23 = pl.concat([pl.read_parquet(os.path.join(WORK_DIR, f"norm_train_s{k}.parquet"), columns=["rid", "entity_id"])
                       .with_columns(pl.lit(k, dtype=pl.UInt8).alias("src")) for k in (2, 3)])
    pos = (load_gt().explode("matched").drop_nulls("matched")
           .join(ids1.rename({"entity_id": "s1_id", "rid": "s1_rid"}), on="s1_id")
           .join(ids23.rename({"entity_id": "matched", "rid": "c_rid"}), on="matched")
           .select("src", "c_rid", "s1_rid").with_columns(pl.lit(True).alias("y")))
    return c.join(pos, on=["src", "c_rid", "s1_rid"], how="left").with_columns(pl.col("y").fill_null(False))


def build_features(c: pl.DataFrame, recs: dict) -> pl.DataFrame:
    out = []
    for st in range(0, c.height, CHUNK):
        out.append(pair_features(c.slice(st, CHUNK), recs))
    return pl.concat(out)


def to_xy(d: pl.DataFrame, cols):
    X = d.select([pl.col(x).cast(pl.Float32) for x in cols]).to_numpy()
    y = d["y"].cast(pl.Int8).to_numpy() if "y" in d.columns else None
    return X, y


def build_xy(c: pl.DataFrame, recs: dict, cols=None):
    """Chunked feature building straight into a preallocated float32 matrix (memory-safe for >10M pairs)."""
    X = None; y = np.empty(c.height, dtype=np.int8); pos = 0
    for st in range(0, c.height, CHUNK):
        d = pair_features(c.slice(st, CHUNK), recs)
        if cols is None:
            cols = feature_columns(d)
        if X is None:
            X = np.empty((c.height, len(cols)), dtype=np.float32)
        Xc, yc = to_xy(d, cols)
        X[pos:pos + d.height] = Xc; y[pos:pos + d.height] = yc; pos += d.height
        del d, Xc
    return X, y, cols


def fit(Xtr, ytr, cols, Xva, yva, rounds):
    params = dict(objective="binary", learning_rate=0.08, num_leaves=255, min_data_in_leaf=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=255,
                  num_threads=N_THREADS, verbose=-1, seed=0)
    dtr = lgb.Dataset(Xtr, ytr, feature_name=cols, free_raw_data=True).construct()
    dva = lgb.Dataset(Xva, yva, reference=dtr)
    return lgb.train(params, dtr, num_boost_round=rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)])


if __name__ == "__main__":
    t = time.time()
    c = add_labels(prep_cands("train", folds=TRAIN_FOLDS + [VAL_FOLD]))
    c = c.with_columns((pl.col("s1_rid") % NFOLD).alias("fold"))
    print("cands", c.height, "pos", c["y"].sum(), f"{time.time()-t:.0f}s", flush=True)
    recs = load_records("train")
    Xtr, ytr, cols = build_xy(c.filter(pl.col("fold").is_in(TRAIN_FOLDS)), recs)
    print("features", len(cols), "train", Xtr.shape, f"{time.time()-t:.0f}s", flush=True)
    va = build_features(c.filter(pl.col("fold") == VAL_FOLD), recs)
    del recs
    Xva, yva = to_xy(va, cols)
    model = fit(Xtr, ytr, cols, Xva, yva, int(os.environ.get("ER_ROUNDS", "800")))
    del Xtr, ytr
    model.save_model(os.path.join(WORK_DIR, MODEL_NAME))
    print("trained", model.best_iteration, f"{time.time()-t:.0f}s", flush=True)
    imp = sorted(zip(cols, model.feature_importance("gain")), key=lambda x: -x[1])
    print("top features:", [(a, int(b)) for a, b in imp[:25]], flush=True)

    va = va.with_columns(pl.Series("p", model.predict(Xva, num_iteration=model.best_iteration).astype(np.float32)))
    va.select("src", "c_rid", "s1_rid", "y", "p").write_parquet(os.path.join(WORK_DIR, f"val_preds_{MODEL_NAME}.parquet"))
    ids1 = pl.read_parquet(os.path.join(WORK_DIR, "norm_train_s1.parquet"), columns=["rid", "entity_id"])
    ids23 = pl.concat([pl.read_parquet(os.path.join(WORK_DIR, f"norm_train_s{k}.parquet"), columns=["rid", "entity_id"])
                       .with_columns(pl.lit(k, dtype=pl.UInt8).alias("src")) for k in (2, 3)])
    gt = load_gt().join(ids1.rename({"entity_id": "s1_id"}), on="s1_id").filter(pl.col("rid") % NFOLD == VAL_FOLD)
    res = {}
    for thr in [0.5, 0.6, 0.7, 0.75, 0.8]:
        a = assign(va, thr).join(ids1.rename({"rid": "s1_rid", "entity_id": "s1_id"}), on="s1_rid") \
            .join(ids23.rename({"rid": "c_rid", "entity_id": "c_id"}), on=["src", "c_rid"])
        res[thr] = macro_f05(a.select("s1_id", "c_id"), gt.select("s1_id", "matched"))
        print(f"thr={thr}: val macro F0.5={res[thr]:.4f} (pred pairs {a.height})", flush=True)
    json.dump({"best_iter": model.best_iteration, "val": res, "cols": cols, "train_folds": TRAIN_FOLDS},
              open(os.path.join(WORK_DIR, META_NAME), "w"))
    print(f"done {time.time()-t:.0f}s")
