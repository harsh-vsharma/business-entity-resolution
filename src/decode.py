import polars as pl


def assign(pairs: pl.DataFrame, thr: float, prob: str = "p") -> pl.DataFrame:
    """Many-to-one decoding: each S2/S3 record goes only to its highest-probability S1, if above threshold."""
    best = pairs.filter(pl.col(prob) >= thr).sort(prob, descending=True).unique(["src", "c_rid"], keep="first")
    return best


def expected_f_select(pairs: pl.DataFrame, prob: str = "p", floor: float = 0.05, scale: float = 1.0) -> pl.DataFrame:
    """Per-S1 set selection maximising approx. expected F0.5 = 1.25*E[TP_k] / (0.25*E[G] + k) over top-k prefixes,
    against E[F | empty] = prod(1-p). Each S2/S3 record is first restricted to its argmax S1."""
    best = pairs.filter(pl.col(prob) >= floor).sort(prob, descending=True).unique(["src", "c_rid"], keep="first")
    p = (pl.col(prob) * scale).clip(0, 1)
    d = best.with_columns(p.alias("_p")).sort(["s1_rid", "_p"], descending=[False, True])
    d = d.with_columns(
        pl.col("_p").cum_sum().over("s1_rid").alias("_ctp"),
        pl.int_range(1, pl.len() + 1).over("s1_rid").alias("_k"),
        pl.col("_p").sum().over("s1_rid").alias("_G"),
        (1 - pl.col("_p")).log().sum().over("s1_rid").exp().alias("_e0"),
    ).with_columns((1.25 * pl.col("_ctp") / (0.25 * pl.col("_G") + pl.col("_k"))).alias("_ef"))
    d = d.with_columns(pl.col("_ef").max().over("s1_rid").alias("_efmax"))
    kstar = pl.col("_k").filter(pl.col("_ef") == pl.col("_efmax")).min().over("s1_rid")
    d = d.with_columns(kstar.alias("_kstar"))
    keep = (pl.col("_k") <= pl.col("_kstar")) & (pl.col("_efmax") > pl.col("_e0"))
    return d.filter(keep).drop([c for c in d.columns if c.startswith("_")])


def assign_k(pairs: pl.DataFrame, thr_by_k: dict, prob: str = "p", conf: float = 0.9, floor: float = 0.3) -> pl.DataFrame:
    """Many-to-one decoding with a threshold that depends on k = number of OTHER confident (prob >= conf) records
    already pointing at the same S1 (buckets 0, 1, 2, 3+). Under F0.5 the marginal-inclusion odds rise with k."""
    best = pairs.filter(pl.col(prob) >= floor).sort(prob, descending=True).unique(["src", "c_rid"], keep="first")
    p = pl.col(prob)
    k = ((p >= conf).sum().over("s1_rid") - (p >= conf).cast(pl.UInt32)).clip(0, 3)
    thr = (pl.when(k == 0).then(thr_by_k[0]).when(k == 1).then(thr_by_k[1]).when(k == 2).then(thr_by_k[2]).otherwise(thr_by_k[3]))
    return best.filter(p >= thr)
