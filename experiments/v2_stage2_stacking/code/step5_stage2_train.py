import os, time, json
import numpy as np
import polars as pl
import lightgbm as lgb
from config import WORK_DIR
from features import load_records, feature_columns
from metrics import macro_f05
from decode import assign
from step1_prep import load_gt
from step3_train import prep_cands, build_features, to_xy, NFOLD, VAL_FOLD
from stage2 import LGB_PARAMS, P_PRUNE, score_stage1, p_context, to_x

S2_TRAIN_FOLDS = [int(x) for x in os.environ.get("ER_S2_FOLDS", "2,3").split(",")]


def fit(tr, va, cols, rounds):
    Xtr, ytr = to_xy(tr, cols); Xva, yva = to_xy(va, cols)
    dtr = lgb.Dataset(Xtr, ytr, feature_name=cols, free_raw_data=True)
    dva = lgb.Dataset(Xva, yva, reference=dtr)
    return lgb.train(LGB_PARAMS, dtr, num_boost_round=rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(50), lgb.log_evaluation(200)])


def evaluate(va, prob, split="train"):
    ids1 = pl.read_parquet(os.path.join(WORK_DIR, f"norm_{split}_s1.parquet"), columns=["rid", "entity_id"])
    ids23 = pl.concat([pl.read_parquet(os.path.join(WORK_DIR, f"norm_{split}_s{k}.parquet"), columns=["rid", "entity_id"])
                       .with_columns(pl.lit(k, dtype=pl.UInt8).alias("src")) for k in (2, 3)])
    gt = load_gt().join(ids1.rename({"entity_id": "s1_id"}), on="s1_id").filter(pl.col("rid") % NFOLD == VAL_FOLD)
    res = {}
    for thr in [0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85]:
        a = assign(va, thr, prob).join(ids1.rename({"rid": "s1_rid", "entity_id": "s1_id"}), on="s1_rid") \
            .join(ids23.rename({"rid": "c_rid", "entity_id": "c_id"}), on=["src", "c_rid"])
        res[thr] = macro_f05(a.select("s1_id", "c_id"), gt.select("s1_id", "matched"))
        print(f"  thr={thr}: val macro F0.5={res[thr]:.4f}", flush=True)
    return res


if __name__ == "__main__":
    t = time.time()
    meta = json.load(open(os.path.join(WORK_DIR, "train_meta.json")))
    cols1 = meta["cols"]
    c = prep_cands("train")
    lab = pl.read_parquet(os.path.join(WORK_DIR, "cands_train_labels.parquet"))
    c = c.join(lab, on=["src", "c_rid", "s1_rid"], how="left").with_columns(pl.col("y").fill_null(False))
    c = c.with_columns((pl.col("s1_rid") % NFOLD).alias("fold"))
    recs = load_records("train")
    mA = lgb.Booster(model_file=os.path.join(WORK_DIR, "model_lgb.txt"))
    pathB = os.path.join(WORK_DIR, "model_lgb_b.txt")
    if os.path.exists(pathB):
        mB = lgb.Booster(model_file=pathB)
    else:
        tr = build_features(c.filter(pl.col("fold") == 1), recs)
        va = build_features(c.filter(pl.col("fold") == VAL_FOLD), recs)
        mB = fit(tr, va, cols1, meta["best_iter"])
        mB.save_model(pathB)
        del tr, va
    print("model B ready", f"{time.time()-t:.0f}s", flush=True)

    p1_path = os.path.join(WORK_DIR, "train_p1.parquet")
    if not os.path.exists(p1_path):
        pick = lambda d: ((d["s1_rid"] % NFOLD).to_numpy() == 0).astype(int)
        score_stage1(c.drop("fold", "y"), recs, [mA, mB], cols1, pick=pick).write_parquet(p1_path)
    p1 = pl.read_parquet(p1_path)
    c = c.join(p1, on=["src", "c_rid", "s1_rid"], how="left")
    n_pos = c["y"].sum()
    kept = c.filter(pl.col("p1") >= P_PRUNE)
    print(f"prune p1>={P_PRUNE}: pairs {kept.height:,} ({kept.height/2206821:.2f}/S1), "
          f"pos kept {kept['y'].sum()/n_pos:.4f} of cand positives, {time.time()-t:.0f}s", flush=True)
    kept = p_context(kept)
    tr = build_features(kept.filter(pl.col("fold").is_in(S2_TRAIN_FOLDS)), recs)
    va = build_features(kept.filter(pl.col("fold") == VAL_FOLD), recs)
    del recs
    cols2 = feature_columns(tr)
    print("stage2 features", len(cols2), "train", tr.height, "val", va.height, f"{time.time()-t:.0f}s", flush=True)
    print("stage1 p1 on val:"); r1 = evaluate(va, "p1")
    m2 = fit(tr, va, cols2, int(os.environ.get("ER_ROUNDS2", "800")))
    m2.save_model(os.path.join(WORK_DIR, "model_stage2.txt"))
    imp = sorted(zip(cols2, m2.feature_importance("gain")), key=lambda x: -x[1])
    print("top features:", [(a, int(b)) for a, b in imp[:20]], flush=True)
    va = va.with_columns(pl.Series("p2", m2.predict(to_x(va, cols2), num_iteration=m2.best_iteration).astype(np.float32)))
    va.select("src", "c_rid", "s1_rid", "y", "p1", "p2").write_parquet(os.path.join(WORK_DIR, "val_preds2.parquet"))
    print("stage2 p2 on val:"); r2 = evaluate(va, "p2")
    json.dump({"cols1": cols1, "cols2": cols2, "best_iter2": m2.best_iteration, "p_prune": P_PRUNE,
               "val_stage1": r1, "val_stage2": r2}, open(os.path.join(WORK_DIR, "stage2_meta.json"), "w"))
    print(f"done {time.time()-t:.0f}s")
