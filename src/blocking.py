import os, time
import numpy as np
import polars as pl
import scipy.sparse as sp
from sparse_dot_topn import sp_matmul_topn
from config import WORK_DIR, N_THREADS
from prep import blocking_tokens

# kind:top_m — all/name/addr: record -> top-m S1 in that token space; fwd: S1 -> top-m records per source in
# the combined space; cng: record -> top-m S1 by character trigrams of the core name (short/empty-address
# records only).
KINDS = [(k, int(m)) for k, m in (x.split(":") for x in os.environ.get("ER_KINDS", "all:4,name:3,addr:6,fwd:3,cng:5").split(","))]
DF_CAP = {"all": int(os.environ.get("ER_DF_CAP_ALL", "5000")), "name": int(os.environ.get("ER_DF_CAP_NAME", "10000")),
          "addr": int(os.environ.get("ER_DF_CAP_ADDR", "3000")), "fwd": int(os.environ.get("ER_DF_CAP_ALL", "5000"))}
CNG_DF_CAP = int(os.environ.get("ER_CNG_DF_CAP", "150000"))
MIN_SCORE = float(os.environ.get("ER_MIN_SCORE", "0.05"))
CNG_MAX_ADDR_TOKS = int(os.environ.get("ER_CNG_MAX_ADDR", "2"))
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


def _vocab(t1: pl.DataFrame, n1: int, cap: int) -> pl.DataFrame:
    """Unigram tokens with df > cap are dropped from the index and queries; composite tokens are never capped."""
    df = t1.group_by("h").agg(pl.len().alias("df"), pl.col("comp").any())
    return df.with_columns(
        (np.log((n1 + 1) / (pl.col("df") + 1)) + 1.0).cast(pl.Float32).alias("idf"),
        ((pl.col("df") <= cap) | pl.col("comp")).alias("keep"),
    ).with_row_index("col")


def char_tokens(df: pl.DataFrame, max_len: int = 40) -> pl.DataFrame:
    """Long table (rid, h) of character trigrams of the padded core name (spaces -> '_')."""
    padded = pl.lit("^") + pl.col("core_n").str.replace_all(" ", "_") + pl.lit("$")
    grams = pl.concat_list([padded.str.slice(i, 3) for i in range(max_len)])
    long = (df.filter(pl.col("core_n").str.len_chars() >= 2)
            .select("rid", grams.list.eval(pl.element().filter(pl.element().str.len_chars() == 3)).list.unique().alias("tok"))
            .explode("tok").drop_nulls("tok"))
    return long.select("rid", (pl.lit("g:") + pl.col("tok")).hash(seed=17).alias("h"), pl.lit(False).alias("comp"))


def _tokens(df: pl.DataFrame, kind: str) -> pl.DataFrame:
    if kind == "cng":
        return char_tokens(df)
    return blocking_tokens(df, "all" if kind == "fwd" else kind)


def _pairs(C, offset: int, q: pl.DataFrame, s1: pl.DataFrame, src: int, reverse: bool) -> pl.DataFrame:
    res = pl.DataFrame({"qrow": (C.row + offset).astype(np.uint32), "srow": C.col.astype(np.uint32),
                        "score": C.data.astype(np.float32)})
    res = res.with_columns(pl.col("score").rank("ordinal", descending=True).over("qrow").cast(pl.UInt8).alias("rank"))
    if reverse:  # query = S2/S3 record, index = S1
        res = (res.join(q.select(pl.col("row").alias("qrow"), pl.col("rid").alias("c_rid")), on="qrow")
               .join(s1.select(pl.col("row").alias("srow"), pl.col("rid").alias("s1_rid")), on="srow"))
    else:        # query = S1, index = S2/S3 record
        res = (res.join(s1.select(pl.col("row").alias("qrow"), pl.col("rid").alias("s1_rid")), on="qrow")
               .join(q.select(pl.col("row").alias("srow"), pl.col("rid").alias("c_rid")), on="srow"))
    return res.select(pl.lit(src, dtype=pl.UInt8).alias("src"), "c_rid", "s1_rid", "score", "rank")


def block_country(s1: pl.DataFrame, queries: dict, kind: str, top_m: int) -> pl.DataFrame:
    s1 = s1.with_row_index("row")
    t1 = _tokens(s1, kind).join(s1.select("rid", "row"), on="rid").select("row", "h", "comp")
    n1 = s1.height
    df = _vocab(t1, n1, CNG_DF_CAP if kind == "cng" else DF_CAP[kind])
    ncol = df.height
    S1 = _csr(_weights(t1, df), n1, ncol)
    S1T = S1.T.tocsr()
    out = []
    for src, q in queries.items():
        if kind == "cng":
            q = q.filter(pl.col("addr_toks").list.len() <= CNG_MAX_ADDR_TOKS)
        q = q.with_row_index("row")
        tq = _tokens(q, kind).join(q.select("rid", "row"), on="rid").select("row", "h")
        Q = _csr(_weights(tq, df), q.height, ncol)
        if kind == "fwd":
            QT = Q.T.tocsr()
            for st in range(0, n1, Q_CHUNK):
                C = sp_matmul_topn(S1[st:st + Q_CHUNK], QT, top_n=top_m, threshold=MIN_SCORE, sort=True,
                                   n_threads=N_THREADS).tocoo()
                if C.nnz:
                    out.append(_pairs(C, st, q, s1, src, reverse=False))
            continue
        for st in range(0, q.height, Q_CHUNK):
            C = sp_matmul_topn(Q[st:st + Q_CHUNK], S1T, top_n=top_m, threshold=MIN_SCORE, sort=True,
                               n_threads=N_THREADS).tocoo()
            if C.nnz:
                out.append(_pairs(C, st, q, s1, src, reverse=True))
    return pl.concat(out) if out else None


def run_blocking(split: str) -> pl.DataFrame:
    t = time.time()
    cols = ["rid", "country", "core_toks", "core_n", "name_n", "addr_toks", "nums", "words", "hnum", "postal"]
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
