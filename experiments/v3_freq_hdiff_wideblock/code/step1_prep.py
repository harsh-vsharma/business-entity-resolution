import os, sys, time
import polars as pl
from config import WORK_DIR
from prep import load_split, normalize_records
from translit import build_dicts

SAMPLE = int(os.environ.get("ER_SAMPLE", "0"))


def dicts():
    nm, am = os.path.join(WORK_DIR, "indic_name_map.parquet"), os.path.join(WORK_DIR, "indic_addr_map.parquet")
    if not os.path.exists(nm):
        raw = load_split("train")
        gt = load_gt()
        pairs = gt.explode("matched").drop_nulls("matched")
        s1 = raw[1].rename({"entity_id": "s1_id", "business_name": "s1_name", "business_address": "s1_addr"})
        s23 = pl.concat([raw[2], raw[3]]).rename({"entity_id": "matched", "business_name": "c_name", "business_address": "c_addr"}).drop("country")
        pos = pairs.join(s1, on="s1_id").join(s23, on="matched")
        name_map, addr_map = build_dicts(pos.lazy())
        name_map.write_parquet(nm); addr_map.write_parquet(am)
    return pl.read_parquet(nm), pl.read_parquet(am)


def load_gt():
    from config import DATA_DIR
    gt = pl.read_csv(os.path.join(DATA_DIR, "train", "train_ground_truth.tsv"), separator="\t", quote_char=None,
                     infer_schema=False).with_columns(pl.col("matched_entity_ids").fill_null(""))
    return gt.select(pl.col("source1_entity_id").alias("s1_id"),
                     pl.col("matched_entity_ids").str.split(",").list.eval(pl.element().filter(pl.element() != "")).alias("matched"))


if __name__ == "__main__":
    t = time.time()
    name_map, addr_map = dicts()
    print("dicts", name_map.height, addr_map.height, f"{time.time()-t:.1f}s", flush=True)
    for split in sys.argv[1:] or ["train", "test"]:
        raw = load_split(split)
        for k, df in raw.items():
            if SAMPLE:
                df = df.sample(min(SAMPLE, df.height), seed=0)
            df = normalize_records(df.with_row_index("rid"), name_map, addr_map)
            out = os.path.join(WORK_DIR, f"norm_{split}_s{k}{'_sample' if SAMPLE else ''}.parquet")
            df.write_parquet(out)
            print(split, k, df.shape, f"{time.time()-t:.1f}s", flush=True)
