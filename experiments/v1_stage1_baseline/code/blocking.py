import os, time
import numpy as np
import polars as pl
import scipy.sparse as sp
from sparse_dot_topn import sp_matmul_topn
from config import WORK_DIR, N_THREADS
from prep import blocking_tokens

KINDS = [(k, int(m)) for k, m in (x.split(":") for x in os.environ.get("ER_KINDS", "all:3,name:3,addr:3").split(","))]
DF_CAP = int(os.environ.get("ER_DF_CAP", "3000"))
MIN_SCORE = float(os.environ.get("ER_MIN_SCORE", "0.05"))
Q_CHUNK = 1_000_000


def _csr(long: pl.DataFrame, n_rows: int, n_cols: int) -> sp.csr_matrix:
    m = sp.csr_matrix((long["w"].to_numpy().astype(np.float32),
                       (long["row"].to_numpy(), long["col"].to_numpy())), shape=(n_rows, n_cols))
    m.sum_duplicates()
    return m


def _weights(long: pl.DataFrame, vocab: pl.DataFrame) -> pl.DataFrame:
    """Join idf, L2-normalise per row over all known tokens, then drop capped (too common) tokens."""
    x = long.join(vocab, on="h", how="inner")
    x = x.with_columns((pl.col("idf") / (pl.col("idf") ** 2).sum().over("row").sqrt()).alias("w"))
    return x.filter(pl.col("keep")).select("row", "col", "w")


def block_country(s1: pl.DataFrame, queries: dict, kind: str, top_m: int) -> pl.DataFrame:
    s1 = s1.with_row_index("row")
    t1 = blocking_tokens(s1, kind).join(s1.select("rid", "row"), on="rid").select("row", "h")
    n1 = s1.height
    df = t1.group_by("h").len().rename({"len": "df"})
    df = df.with_columns(
        (np.log((n1 + 1) / (pl.col("df") + 1)) + 1.0).cast(pl.Float32).alias("idf"),
        (pl.col("df") <= DF_CAP).alias("keep"),
    ).with_row_index("col")
    ncol = df.height
    S1 = _csr(_weights(t1, df), n1, ncol)
    S1T = S1.T.tocsr()
    out = []
    for src, q in queries.items():
        q = q.with_row_index("row")
        tq = blocking_tokens(q, kind).join(q.select("rid", "row"), on="rid").select("row", "h")
        Wq = _weights(tq, df)
        Q = _csr(Wq, q.height, ncol)
        for st in range(0, q.height, Q_CHUNK):
            C = sp_matmul_topn(Q[st:st + Q_CHUNK], S1T, top_n=top_m, threshold=MIN_SCORE, sort=True, n_threads=N_THREADS)
            C = C.tocoo()
            if C.nnz == 0:
                continue
            res = pl.DataFrame({"qrow": (C.row + st).astype(np.uint32), "srow": C.col.astype(np.uint32),
                                "score": C.data.astype(np.float32)})
            res = res.with_columns(pl.col("score").rank("ordinal", descending=True).over("qrow").cast(pl.UInt8).alias("rank"))
            res = (res.join(q.select(pl.col("row").alias("qrow"), pl.col("rid").alias("c_rid")), on="qrow")
                   .join(s1.select(pl.col("row").alias("srow"), pl.col("rid").alias("s1_rid")), on="srow")
                   .select(pl.lit(src, dtype=pl.UInt8).alias("src"), "c_rid", "s1_rid", "score", "rank"))
            out.append(res)
    return pl.concat(out) if out else None


def run_blocking(split: str) -> pl.DataFrame:
    t = time.time()
    cols = ["rid", "country", "core_toks", "name_n", "addr_toks", "nums", "words", "hnum"]
    s1 = pl.read_parquet(os.path.join(WORK_DIR, f"norm_{split}_s1.parquet"), columns=cols)
    s2 = pl.read_parquet(os.path.join(WORK_DIR, f"norm_{split}_s2.parquet"), columns=cols)
    s3 = pl.read_parquet(os.path.join(WORK_DIR, f"norm_{split}_s3.parquet"), columns=cols)
    merged = None
    for kind, top_m in KINDS:
        res = []
        for c in s1["country"].unique().sort().to_list():
            r = block_country(s1.filter(pl.col("country") == c),
                              {2: s2.filter(pl.col("country") == c), 3: s3.filter(pl.col("country") == c)}, kind, top_m)
            if r is not None:
                res.append(r)
            print(f"  block {split} {kind} {c}: {0 if r is None else r.height} pairs, {time.time()-t:.0f}s", flush=True)
        r = pl.concat(res).rename({"score": f"sc_{kind}", "rank": f"rk_{kind}"})
        merged = r if merged is None else merged.join(r, on=["src", "c_rid", "s1_rid"], how="full", coalesce=True)
    cands = merged
    cands.write_parquet(os.path.join(WORK_DIR, f"cands_{split}.parquet"))
    return cands
