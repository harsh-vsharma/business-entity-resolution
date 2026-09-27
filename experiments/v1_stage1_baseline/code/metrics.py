import polars as pl


def macro_f05(pred: pl.DataFrame, gt: pl.DataFrame) -> float:
    """pred: (s1_id, c_id) predicted pairs; gt: (s1_id, matched: list[str]) over the evaluated S1 set."""
    pos = gt.explode("matched").drop_nulls("matched").rename({"matched": "c_id"})
    ng = gt.select("s1_id", pl.col("matched").list.len().alias("ng"))
    npred = pred.group_by("s1_id").len().rename({"len": "np"})
    tp = pred.join(pos, on=["s1_id", "c_id"], how="inner").group_by("s1_id").len().rename({"len": "tp"})
    d = ng.join(npred, on="s1_id", how="left").join(tp, on="s1_id", how="left").fill_null(0)
    p = pl.col("tp") / pl.col("np")
    r = pl.col("tp") / pl.col("ng")
    f = (pl.when((pl.col("np") == 0) & (pl.col("ng") == 0)).then(1.0)
         .when((pl.col("np") == 0) | (pl.col("ng") == 0) | (pl.col("tp") == 0)).then(0.0)
         .otherwise(1.25 * p * r / (0.25 * p + r)))
    return float(d.select(f.mean()).item())
