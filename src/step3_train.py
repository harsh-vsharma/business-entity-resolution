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


def prep_cands(split: str) -> pl.DataFrame:
    c = pl.read_parquet(os.path.join(WORK_DIR, f"cands_{split}.parquet"))
    sc = [x for x in c.columns if x.startswith("sc_")]
    rk = [x for x in c.columns if x.startswith("rk_")]
    c = c.with_columns([pl.col(x).fill_null(0.0) for x in sc] + [pl.col(x).fill_null(9) for x in rk])
    c = c.with_columns(pl.max_horizontal(sc).alias("sc_best"), pl.min_horizontal(rk).alias("rk_min"),
                       pl.sum_horizontal([pl.col(x).cast(pl.Float32) for x in sc]).alias("sc_sum"))
    c = c.filter(pl.col("rk_min") <= PRUNE_RANK)
    return context_features(c)


def build_features(c: pl.DataFrame, recs: dict) -> pl.DataFrame:
    out = []
    for st in range(0, c.height, CHUNK):
        out.append(pair_features(c.slice(st, CHUNK), recs))
    return pl.concat(out)


def to_xy(d: pl.DataFrame, cols):
    X = d.select([pl.col(x).cast(pl.Float32) for x in cols]).to_numpy()
    y = d["y"].cast(pl.Int8).to_numpy() if "y" in d.columns else None
    return X, y


if __name__ == "__main__":
    t = time.time()
    c = prep_cands("train")
    lab = pl.read_parquet(os.path.join(WORK_DIR, "cands_train_labels.parquet"))
    c = c.join(lab, on=["src", "c_rid", "s1_rid"], how="left").with_columns(pl.col("y").fill_null(False))
    c = c.with_columns((pl.col("s1_rid") % NFOLD).alias("fold"))
    print("cands", c.height, "pos", c["y"].sum(), f"{time.time()-t:.0f}s", flush=True)
    recs = load_records("train")
    tr = build_features(c.filter(pl.col("fold").is_in(TRAIN_FOLDS)), recs)
    va = build_features(c.filter(pl.col("fold") == VAL_FOLD), recs)
    del recs
    cols = feature_columns(tr)
    print("features", len(cols), "train", tr.height, "val", va.height, f"{time.time()-t:.0f}s", flush=True)
    Xtr, ytr = to_xy(tr, cols); Xva, yva = to_xy(va, cols)
    params = dict(objective="binary", learning_rate=0.08, num_leaves=255, min_data_in_leaf=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=255,
                  num_threads=N_THREADS, verbose=-1, seed=0)
    dtr = lgb.Dataset(Xtr, ytr, feature_name=cols, free_raw_data=True)
    dva = lgb.Dataset(Xva, yva, reference=dtr)
    model = lgb.train(params, dtr, num_boost_round=int(os.environ.get("ER_ROUNDS", "800")), valid_sets=[dva],
                      callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)])
    model.save_model(os.path.join(WORK_DIR, "model_lgb.txt"))
    print("trained", model.best_iteration, f"{time.time()-t:.0f}s", flush=True)
    imp = sorted(zip(cols, model.feature_importance("gain")), key=lambda x: -x[1])
    print("top features:", [(a, int(b)) for a, b in imp[:25]], flush=True)

    va = va.with_columns(pl.Series("p", model.predict(Xva, num_iteration=model.best_iteration).astype(np.float32)))
    va.select("src", "c_rid", "s1_rid", "y", "p").write_parquet(os.path.join(WORK_DIR, "val_preds.parquet"))
    ids1 = pl.read_parquet(os.path.join(WORK_DIR, "norm_train_s1.parquet"), columns=["rid", "entity_id"])
    ids23 = pl.concat([pl.read_parquet(os.path.join(WORK_DIR, f"norm_train_s{k}.parquet"), columns=["rid", "entity_id"])
                       .with_columns(pl.lit(k, dtype=pl.UInt8).alias("src")) for k in (2, 3)])
    gt = load_gt().join(ids1.rename({"entity_id": "s1_id"}), on="s1_id").filter(pl.col("rid") % NFOLD == VAL_FOLD)
    res = {}
    for thr in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        a = assign(va, thr).join(ids1.rename({"rid": "s1_rid", "entity_id": "s1_id"}), on="s1_rid") \
            .join(ids23.rename({"rid": "c_rid", "entity_id": "c_id"}), on=["src", "c_rid"])
        res[thr] = macro_f05(a.select("s1_id", "c_id"), gt.select("s1_id", "matched"))
        print(f"thr={thr}: val macro F0.5={res[thr]:.4f} (pred pairs {a.height})", flush=True)
    json.dump({"best_iter": model.best_iteration, "val": res, "cols": cols},
              open(os.path.join(WORK_DIR, "train_meta.json"), "w"))
    print(f"done {time.time()-t:.0f}s")
