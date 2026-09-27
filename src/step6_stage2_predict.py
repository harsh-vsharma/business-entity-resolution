import os, sys, time, json
import numpy as np
import polars as pl
import lightgbm as lgb
from config import WORK_DIR, OUT_DIR
from features import load_records
from decode import assign
from step3_train import prep_cands, build_features
from step4_predict import write_lists
from stage2 import score_stage1, p_context, sibling_features, competitor_context, build_features_spill, to_x, CHUNK

THR2 = float(os.environ.get("ER_THR2", "0.725"))

if __name__ == "__main__":
    t = time.time()
    meta = json.load(open(os.path.join(WORK_DIR, "stage2_meta.json")))
    c = prep_cands("test")
    recs = load_records("test")
    p1_path = os.path.join(WORK_DIR, "test_p1.parquet")
    if not os.path.exists(p1_path):
        models = [lgb.Booster(model_file=os.path.join(WORK_DIR, "model_lgb.txt"))]
        if os.path.exists(os.path.join(WORK_DIR, "model_lgb_b.txt")):
            models.append(lgb.Booster(model_file=os.path.join(WORK_DIR, "model_lgb_b.txt")))
        score_stage1(c, recs, models, meta["cols1"]).write_parquet(p1_path)
    p1 = pl.read_parquet(p1_path)   # written in the row order of c -> attach positionally
    assert p1.height == c.height and (p1["c_rid"].head(1000) == c["c_rid"].head(1000)).all()
    c = c.with_columns(p1["p1"])
    del p1
    kept = p_context(c.filter(pl.col("p1") >= meta["p_prune"]))
    del c
    if meta.get("use_sib", False):
        kept = sibling_features(kept, recs)
    print(f"test kept {kept.height:,} pairs ({kept.height/1732544:.2f}/S1) {time.time()-t:.0f}s", flush=True)
    fdir = build_features_spill(kept, recs, "test")
    del recs, kept
    d = competitor_context(pl.read_parquet(os.path.join(fdir, "*.parquet")))
    m2 = lgb.Booster(model_file=os.path.join(WORK_DIR, "model_stage2.txt"))
    p2 = np.concatenate([m2.predict(to_x(d.slice(st, CHUNK), meta["cols2"]), num_iteration=meta["best_iter2"])
                         for st in range(0, d.height, CHUNK)]).astype(np.float32)
    pr = d.select("src", "c_rid", "s1_rid", "p1").with_columns(pl.Series("p2", p2))
    del d
    pr.write_parquet(os.path.join(WORK_DIR, "test_preds2.parquet"))
    ids1 = pl.read_parquet(os.path.join(WORK_DIR, "norm_test_s1.parquet"), columns=["rid", "entity_id"])
    ids23 = pl.concat([pl.read_parquet(os.path.join(WORK_DIR, f"norm_test_s{k}.parquet"), columns=["rid", "entity_id"])
                       .with_columns(pl.lit(k, dtype=pl.UInt8).alias("src")) for k in (2, 3)])

    def with_ids(df):
        return (df.join(ids1.rename({"rid": "s1_rid", "entity_id": "s1_id"}), on="s1_rid")
                .join(ids23.rename({"rid": "c_rid", "entity_id": "c_id"}), on=["src", "c_rid"]))

    s1_ids = ids1.select(pl.col("entity_id").alias("s1_id"))
    write_lists(s1_ids, with_ids(pr).select("s1_id", "c_id"), "candidate_entity_ids",
                os.path.join(OUT_DIR, "candidate_pairs.tsv"))
    m = with_ids(assign(pr, THR2, "p2"))
    write_lists(s1_ids, m.select("s1_id", "c_id"), "matched_entity_ids", os.path.join(OUT_DIR, "matching_results.tsv"))
    print(f"matches {m.height:,} for {m['s1_id'].n_unique():,} S1; done {time.time()-t:.0f}s", flush=True)
