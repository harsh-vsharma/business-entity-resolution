import os, sys, time, json
import numpy as np
import polars as pl
import lightgbm as lgb
from config import WORK_DIR, OUT_DIR
from features import load_records, pair_features
from decode import assign
from step3_train import prep_cands, to_xy, CHUNK

THR = float(os.environ.get("ER_THR", "0.5"))
CAND_P = float(os.environ.get("ER_CAND_P", "-1"))


def write_lists(s1_ids: pl.DataFrame, pairs: pl.DataFrame, col: str, path: str):
    g = pairs.group_by("s1_id").agg(pl.col("c_id").unique().sort().str.join(",").alias(col))
    out = s1_ids.join(g, on="s1_id", how="left").with_columns(pl.col(col).fill_null(""))
    out.rename({"s1_id": "source1_entity_id"}).write_csv(path, separator="\t", quote_style="never")


if __name__ == "__main__":
    t = time.time()
    meta = json.load(open(os.path.join(WORK_DIR, "train_meta.json")))
    model = lgb.Booster(model_file=os.path.join(WORK_DIR, "model_lgb.txt"))
    cols = meta["cols"]
    c = prep_cands("test")
    print("test cands", c.height, f"{time.time()-t:.0f}s", flush=True)
    recs = load_records("test")
    preds = []
    for st in range(0, c.height, CHUNK):
        d = pair_features(c.slice(st, CHUNK), recs)
        X, _ = to_xy(d, cols)
        p = model.predict(X, num_iteration=meta["best_iter"]).astype(np.float32)
        preds.append(d.select("src", "c_rid", "s1_rid").with_columns(pl.Series("p", p)))
        print(f"  scored {st + d.height:,}/{c.height:,} {time.time()-t:.0f}s", flush=True)
    del recs
    pr = pl.concat(preds)
    pr.write_parquet(os.path.join(WORK_DIR, "test_preds.parquet"))
    ids1 = pl.read_parquet(os.path.join(WORK_DIR, "norm_test_s1.parquet"), columns=["rid", "entity_id"])
    ids23 = pl.concat([pl.read_parquet(os.path.join(WORK_DIR, f"norm_test_s{k}.parquet"), columns=["rid", "entity_id"])
                       .with_columns(pl.lit(k, dtype=pl.UInt8).alias("src")) for k in (2, 3)])

    def with_ids(df):
        return (df.join(ids1.rename({"rid": "s1_rid", "entity_id": "s1_id"}), on="s1_rid")
                .join(ids23.rename({"rid": "c_rid", "entity_id": "c_id"}), on=["src", "c_rid"]))

    s1_ids = ids1.select(pl.col("entity_id").alias("s1_id"))
    cand = pr if CAND_P < 0 else pr.filter(pl.col("p") >= CAND_P)
    write_lists(s1_ids, with_ids(cand).select("s1_id", "c_id"), "candidate_entity_ids",
                os.path.join(OUT_DIR, "candidate_pairs.tsv"))
    m = with_ids(assign(pr, THR))
    write_lists(s1_ids, m.select("s1_id", "c_id"), "matched_entity_ids", os.path.join(OUT_DIR, "matching_results.tsv"))
    print(f"matches {m.height:,} for {m['s1_id'].n_unique():,} S1; done {time.time()-t:.0f}s", flush=True)
