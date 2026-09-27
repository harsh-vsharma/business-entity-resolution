import polars as pl
from anyascii import anyascii
from normalize import clean_expr, INDIC_RE


def build_dicts(pos_pairs: pl.LazyFrame):
    p = (pos_pairs.filter(pl.col("country") == "India")
         .select("s1_name", "c_name", "s1_addr", "c_addr").collect())
    q = (p.filter(pl.col("c_name").str.contains(INDIC_RE))
         .select(clean_expr(pl.col("s1_name")).str.split(" ").alias("e"),
                 clean_expr(pl.col("c_name")).str.split(" ").alias("h"))
         .filter(pl.col("e").list.len() == pl.col("h").list.len())
         .explode(["e", "h"])
         .filter(pl.col("h").str.contains(INDIC_RE)))
    name_map = (q.group_by(["h", "e"]).len().sort("len", descending=True)
                .group_by("h").first().select("h", "e"))

    # Address: map a whole Indic comma-component to the S1 component absent from the candidate address.
    a = (p.filter(pl.col("c_addr").str.contains(INDIC_RE))
         .select(pl.col("s1_addr").str.split(",").list.eval(pl.element().str.strip_chars().str.to_lowercase()).alias("sc"),
                 pl.col("c_addr").str.split(",").list.eval(pl.element().str.strip_chars().str.to_lowercase()).alias("cc")))
    a = a.with_columns(
        pl.col("cc").list.eval(pl.element().filter(pl.element().str.contains(INDIC_RE))).alias("hi"),
        pl.col("sc").list.set_difference(pl.col("cc")).alias("miss"),
    ).filter((pl.col("hi").list.len() == 1) & (pl.col("miss").list.len() == 1))
    a = a.select(pl.col("hi").list.first().alias("h"), pl.col("miss").list.first().alias("e"))
    addr_map = (a.group_by(["h", "e"]).len().sort("len", descending=True)
                .group_by("h").first().filter(pl.col("len") >= 3).select("h", "e"))
    return name_map, addr_map


def _romanize(s: str) -> str:
    return anyascii(s).lower()


def apply_name_map(df: pl.DataFrame, name_map: pl.DataFrame, col="name_c") -> pl.DataFrame:
    """Replace Indic tokens in `col` by learned English tokens (fallback: anyascii romanization)."""
    has = df[col].str.contains(INDIC_RE)
    if not has.any():
        return df
    sub = df.with_row_index("_r").filter(has).select("_r", pl.col(col).str.split(" ").alias("_t"))
    ex = sub.explode("_t").with_columns(pl.int_range(pl.len()).over("_r").alias("_p"))
    ex = ex.join(name_map.rename({"h": "_t"}), on="_t", how="left")
    miss = ex.filter(pl.col("e").is_null() & pl.col("_t").str.contains(INDIC_RE))["_t"].unique()
    fb = pl.DataFrame({"_t": miss, "_fb": [_romanize(x) for x in miss.to_list()]}, schema={"_t": pl.Utf8, "_fb": pl.Utf8})
    ex = ex.join(fb, on="_t", how="left").with_columns(pl.coalesce("e", "_fb", "_t").alias("_o"))
    back = ex.sort(["_r", "_p"]).group_by("_r", maintain_order=True).agg(pl.col("_o").str.join(" ").alias("_new"))
    out = df.with_row_index("_r").join(back, on="_r", how="left").with_columns(
        pl.coalesce("_new", col).alias(col)).drop("_r", "_new")
    return out


def apply_addr_map(df: pl.DataFrame, addr_map: pl.DataFrame, raw_col="business_address") -> pl.DataFrame:
    """Replace Indic comma-components of the raw address by learned English components, then romanize leftovers."""
    has = df[raw_col].str.contains(INDIC_RE)
    if not has.any():
        return df
    keys = addr_map["h"].to_list(); vals = addr_map["e"].to_list()
    sub = df.with_row_index("_r").filter(has).select("_r", pl.col(raw_col).str.split(",").alias("_c"))
    ex = sub.explode("_c").with_columns(pl.int_range(pl.len()).over("_r").alias("_p"),
                                        pl.col("_c").str.strip_chars().str.to_lowercase().alias("_k"))
    ex = ex.join(addr_map.rename({"h": "_k"}), on="_k", how="left")
    miss = ex.filter(pl.col("e").is_null() & pl.col("_c").str.contains(INDIC_RE))["_c"].unique()
    fb = pl.DataFrame({"_c": miss, "_fb": [_romanize(x) for x in miss.to_list()]}, schema={"_c": pl.Utf8, "_fb": pl.Utf8})
    ex = ex.join(fb, on="_c", how="left").with_columns(pl.coalesce("e", "_fb", "_c").alias("_o"))
    back = ex.sort(["_r", "_p"]).group_by("_r", maintain_order=True).agg(pl.col("_o").str.join(",").alias("_new"))
    return df.with_row_index("_r").join(back, on="_r", how="left").with_columns(
        pl.coalesce("_new", raw_col).alias(raw_col)).drop("_r", "_new")
