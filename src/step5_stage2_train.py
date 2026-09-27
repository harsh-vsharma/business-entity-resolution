import os, time, json
import numpy as np
import polars as pl
import lightgbm as lgb
from config import WORK_DIR
from features import load_records, feature_columns
from metrics import macro_f05
from decode import assign
from step1_prep import load_gt
from step3_train import prep_cands, add_labels, build_features, to_xy, NFOLD, VAL_FOLD
from stage2 import LGB_PARAMS, P_PRUNE, score_stage1, p_context, sibling_features, competitor_context, build_features_spill, to_x

S2_TRAIN_FOLDS = [int(x) for x in os.environ.get("ER_S2_FOLDS", "4,5,6,7,8").split(",")]
USE_SIB = os.environ.get("ER_SIB", "1") == "1"


def fit(tr, va, cols, rounds):
    Xtr, ytr = to_xy(tr, cols); Xva, yva = to_xy(va, cols)
    dtr = lgb.Dataset(Xtr, ytr, feature_name=cols, free_raw_data=True)
    dva = lgb.Dataset(Xva, yva, reference=dtr)
    return lgb.train(LGB_PARAMS, dtr, num_boost_round=rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(50), lgb.log_evaluation(200)])


def evaluate(va, prob, taken_mask=None, split="train", thrs=(0.5, 0.6, 0.65, 0.7, 0.725, 0.75, 0.8, 0.85)):
    ids1 = pl.read_parquet(os.path.join(WORK_DIR, f"norm_{split}_s1.parquet"), columns=["rid", "entity_id", "country"])
    ids23 = pl.concat([pl.read_parquet(os.path.join(WORK_DIR, f"norm_{split}_s{k}.parquet"), columns=["rid", "entity_id"])
                       .with_columns(pl.lit(k, dtype=pl.UInt8).alias("src")) for k in (2, 3)])
    gt = load_gt().join(ids1.rename({"entity_id": "s1_id"}), on="s1_id").filter(pl.col("rid") % NFOLD == VAL_FOLD)
    d = va if taken_mask is None else va.filter(~taken_mask)
    res = {}
    for thr in thrs:
        a = assign(d, thr, prob).join(ids1.rename({"rid": "s1_rid", "entity_id": "s1_id"}), on="s1_rid") \
            .join(ids23.rename({"rid": "c_rid", "entity_id": "c_id"}), on=["src", "c_rid"])
        res[thr] = macro_f05(a.select("s1_id", "c_id"), gt.select("s1_id", "matched"))
        per = {c: round(macro_f05(a.filter(pl.col("country") == c).select("s1_id", "c_id"),
                                  gt.filter(pl.col("country") == c).select("s1_id", "matched")), 4)
               for c in gt["country"].unique().to_list()}
        print(f"  thr={thr}: val macro F0.5={res[thr]:.4f}  per-country {per}", flush=True)
    return res


if __name__ == "__main__":
    t = time.time()
    metaA = json.load(open(os.path.join(WORK_DIR, "train_meta.json")))
    metaB = json.load(open(os.path.join(WORK_DIR, "train_meta_b.json")))
    cols1 = metaA["cols"]
    assert cols1 == metaB["cols"]
    foldsA, foldsB = set(metaA["train_folds"]), set(metaB["train_folds"])
    c = prep_cands("train")
    recs = load_records("train")
    mA = lgb.Booster(model_file=os.path.join(WORK_DIR, "model_lgb.txt"))
    mB = lgb.Booster(model_file=os.path.join(WORK_DIR, "model_lgb_b.txt"))

    p1_path = os.path.join(WORK_DIR, "train_p1.parquet")
    if not os.path.exists(p1_path):
        def pick(d):  # out-of-fold: A's training folds are scored by B, B's by A, the rest by the average
            f = (d["s1_rid"] % NFOLD).to_numpy()
            return np.where(np.isin(f, list(foldsA)), 1, np.where(np.isin(f, list(foldsB)), 0, 2))
        score_stage1(c, recs, [mA, mB], cols1, pick=pick).write_parquet(p1_path)
    p1 = pl.read_parquet(p1_path)   # written in the row order of c -> attach positionally
    assert p1.height == c.height and (p1["c_rid"].head(1000) == c["c_rid"].head(1000)).all()
    c = c.with_columns(p1["p1"])
    del p1
    c = c.with_columns((pl.col("s1_rid") % NFOLD).alias("fold"))
    kept = add_labels(c.filter(pl.col("p1") >= P_PRUNE))
    n_pos = 7638365
    del c
    best = kept.sort("p1", descending=True).unique(["src", "c_rid"], keep="first").select("src", "c_rid", pl.col("s1_rid").alias("best_s1"))
    print(f"prune p1>={P_PRUNE}: pairs {kept.height:,} ({kept.height/2206821:.2f}/S1), "
          f"pos kept {kept['y'].sum()/n_pos:.4f} of ALL positives, {time.time()-t:.0f}s", flush=True)
    kept = p_context(kept)
    if USE_SIB:
        kept = sibling_features(kept, recs)
        print("sibling features done", f"{time.time()-t:.0f}s", flush=True)
    fdir = build_features_spill(kept, recs, "train")
    del recs, kept
    feat = competitor_context(pl.read_parquet(os.path.join(fdir, "*.parquet")))
    feat.write_parquet(os.path.join(WORK_DIR, "feat_train_ctx.parquet"))
    del feat
    tr = pl.scan_parquet(os.path.join(WORK_DIR, "feat_train_ctx.parquet")).filter(pl.col("fold").is_in(S2_TRAIN_FOLDS)).collect()
    va = pl.scan_parquet(os.path.join(WORK_DIR, "feat_train_ctx.parquet")).filter(pl.col("fold") == VAL_FOLD).collect()
    cols2 = feature_columns(tr)
    print("stage2 features", len(cols2), "train", tr.height, "val", va.height, f"{time.time()-t:.0f}s", flush=True)
    va = va.join(best, on=["src", "c_rid"], how="left")
    taken = (pl.col("best_s1") % NFOLD) != VAL_FOLD   # record's global argmax S1 lies in another fold (mimics full-test competition)
    print("stage1 p1 on val (competition-corrected):"); r1 = evaluate(va, "p1", taken)
    m2 = fit(tr, va, cols2, int(os.environ.get("ER_ROUNDS2", "1000")))
    m2.save_model(os.path.join(WORK_DIR, "model_stage2.txt"))
    imp = sorted(zip(cols2, m2.feature_importance("gain")), key=lambda x: -x[1])
    print("top features:", [(a, int(b)) for a, b in imp[:25]], flush=True)
    va = va.with_columns(pl.Series("p2", m2.predict(to_x(va, cols2), num_iteration=m2.best_iteration).astype(np.float32)))
    va.select("src", "c_rid", "s1_rid", "y", "p1", "p2", "best_s1").write_parquet(os.path.join(WORK_DIR, "val_preds2.parquet"))
    print("stage2 p2 on val (competition-corrected):"); r2 = evaluate(va, "p2", taken)
    print("stage2 p2 on val (fold-only, pessimistic):"); r2p = evaluate(va, "p2", None, thrs=(0.7, 0.725, 0.75))
    json.dump({"cols1": cols1, "cols2": cols2, "best_iter2": m2.best_iteration, "p_prune": P_PRUNE, "use_sib": USE_SIB,
               "val_stage1": r1, "val_stage2": r2, "val_stage2_pessimistic": r2p}, open(os.path.join(WORK_DIR, "stage2_meta.json"), "w"))
    print(f"done {time.time()-t:.0f}s")
