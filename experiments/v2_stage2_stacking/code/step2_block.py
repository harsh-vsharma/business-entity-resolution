import os, sys, time
import polars as pl
from config import WORK_DIR
from blocking import run_blocking
from step1_prep import load_gt


def id_maps(split):
    m = {}
    for k in (1, 2, 3):
        m[k] = pl.read_parquet(os.path.join(WORK_DIR, f"norm_{split}_s{k}.parquet"), columns=["rid", "entity_id"])
    return m


def attach_ids(cands: pl.DataFrame, split: str) -> pl.DataFrame:
    m = id_maps(split)
    c23 = pl.concat([m[2].with_columns(pl.lit(2, dtype=pl.UInt8).alias("src")),
                     m[3].with_columns(pl.lit(3, dtype=pl.UInt8).alias("src"))]).rename({"rid": "c_rid", "entity_id": "c_id"})
    return (cands.join(m[1].rename({"rid": "s1_rid", "entity_id": "s1_id"}), on="s1_rid")
            .join(c23, on=["src", "c_rid"]))


def eval_recall(cands: pl.DataFrame):
    gt = load_gt()
    pos = gt.explode("matched").drop_nulls("matched").rename({"matched": "c_id"}).with_columns(pl.lit(True).alias("y"))
    n_pos, n_s1 = pos.height, gt.height
    c = cands.join(pos, on=["s1_id", "c_id"], how="left").with_columns(pl.col("y").fill_null(False))
    rks = [x for x in c.columns if x.startswith("rk_")]
    print(f"union: pairs={c.height:,} per_S1={c.height/n_s1:.2f} recall={c['y'].sum()/n_pos:.4f}", flush=True)
    for rk in rks:
        for r in range(1, int(c[rk].max()) + 1):
            f = c.filter(pl.col(rk) <= r)
            print(f"  {rk}<={r}: pairs={f.height:,} recall={f['y'].sum()/n_pos:.4f}", flush=True)
    best = pl.min_horizontal([pl.col(x).fill_null(99) for x in rks])
    for r in (1, 2):
        f = c.filter(best <= r)
        print(f"  any_rank<={r}: pairs={f.height:,} per_S1={f.height/n_s1:.2f} recall={f['y'].sum()/n_pos:.4f}", flush=True)
    c.select("src", "c_rid", "s1_rid", "y").write_parquet(os.path.join(WORK_DIR, "cands_train_labels.parquet"))


if __name__ == "__main__":
    split = sys.argv[1]
    t = time.time()
    c = run_blocking(split)
    c = attach_ids(c, split)
    c.write_parquet(os.path.join(WORK_DIR, f"cands_{split}.parquet"))
    print(f"blocking done {time.time()-t:.0f}s", flush=True)
    if split == "train":
        eval_recall(c)
