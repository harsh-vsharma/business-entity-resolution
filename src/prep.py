import os
import polars as pl
from config import DATA_DIR, WORK_DIR
from normalize import (add_clean_columns, LEGAL_CANON, NAME_STOP, ADDR_CANON, ADDR_DROP, US_STATES)
from translit import apply_name_map, apply_addr_map

IN_STATES = {
    "andhra pradesh": "ap", "arunachal pradesh": "ar", "assam": "as", "bihar": "br", "chhattisgarh": "cg",
    "goa": "ga", "gujarat": "gj", "haryana": "hr", "himachal pradesh": "hp", "jharkhand": "jh",
    "karnataka": "ka", "kerala": "kl", "madhya pradesh": "mp", "maharashtra": "mh", "manipur": "mn",
    "meghalaya": "ml", "mizoram": "mz", "nagaland": "nl", "odisha": "od", "orissa": "od", "punjab": "pb",
    "rajasthan": "rj", "sikkim": "sk", "tamil nadu": "tn", "telangana": "tg", "tripura": "tr",
    "uttar pradesh": "up", "uttarakhand": "uk", "west bengal": "wb", "delhi": "dl", "chandigarh": "ch",
    "puducherry": "py", "pondicherry": "py", "jammu and kashmir": "jk", "ladakh": "la",
}
_STATE_SRC = [f" {k} " for k in list(US_STATES) + list(IN_STATES)]
_STATE_DST = [f" {v} " for v in list(US_STATES.values()) + list(IN_STATES.values())]

_LEG_K = list(LEGAL_CANON); _LEG_V = list(LEGAL_CANON.values())
_ADR_K = list(ADDR_CANON); _ADR_V = list(ADDR_CANON.values())
_LEGAL_SET = sorted(set(_LEG_V)); _NAME_STOP = sorted(NAME_STOP); _ADDR_DROP = sorted(ADDR_DROP)


def load_split(split: str) -> dict:
    out = {}
    for k in (1, 2, 3):
        cache = os.path.join(WORK_DIR, f"raw_{split}_s{k}.parquet")
        if os.path.exists(cache):
            df = pl.read_parquet(cache)
        else:
            df = pl.read_csv(os.path.join(DATA_DIR, split, f"{split}_source{k}.tsv"), separator="\t",
                             quote_char=None, infer_schema=False)
            df = df.with_columns(pl.col("business_name").fill_null(""), pl.col("business_address").fill_null(""),
                                 pl.col("country").fill_null(""))
            df.write_parquet(cache)
        out[k] = df
    return out


def normalize_records(df: pl.DataFrame, name_map: pl.DataFrame, addr_map: pl.DataFrame) -> pl.DataFrame:
    df = apply_addr_map(df, addr_map)
    df = add_clean_columns(df)
    df = apply_name_map(df, name_map)
    leet = pl.when(pl.element().str.contains(r"\d") & (pl.element().str.count_matches(r"\p{L}") >= 2)).then(
        pl.element().str.replace_many(["0", "1", "5", "3"], ["o", "l", "s", "e"])).otherwise(pl.element())
    tok = pl.col("name_c").str.split(" ").list.eval(leet).list.eval(pl.element().replace(_LEG_K, _LEG_V))
    df = df.with_columns(tok.alias("name_toks"))
    df = df.with_columns(
        pl.col("name_toks").list.eval(pl.element().filter(
            ~pl.element().is_in(_LEGAL_SET) & ~pl.element().is_in(_NAME_STOP) & (pl.element() != ""))).alias("core_toks"),
        pl.col("name_toks").list.eval(pl.element().filter(pl.element().is_in(_LEGAL_SET))).alias("legal_toks"),
    )
    addr = (pl.lit(" ") + pl.col("addr_c") + pl.lit(" ")).str.replace_many(_STATE_SRC, _STATE_DST)
    atok = addr.str.strip_chars().str.split(" ").list.eval(pl.element().replace(_ADR_K, _ADR_V))
    df = df.with_columns(atok.alias("addr_all"))
    df = df.with_columns(
        pl.col("addr_all").list.eval(pl.element().filter(
            ~pl.element().is_in(_ADDR_DROP) & (pl.element().str.len_chars() > 0))).alias("addr_toks"),
    )
    df = df.with_columns(
        pl.col("name_toks").list.join(" ").alias("name_n"),
        pl.col("core_toks").list.join(" ").alias("core_n"),
        pl.col("addr_toks").list.join(" ").alias("addr_n"),
        pl.col("addr_toks").list.eval(pl.element().filter(pl.element().str.contains(r"^\d+$"))
                                      .str.strip_chars_start("0").replace("", "0")).alias("nums"),
        pl.col("addr_toks").list.eval(pl.element().filter(~pl.element().str.contains(r"\d"))).alias("words"),
    )
    df = df.with_columns(
        pl.col("nums").list.eval(pl.element().filter(pl.element().str.len_chars().is_in([5, 6]))).list.last().alias("postal"),
        pl.col("nums").list.eval(pl.element().filter(pl.element().str.len_chars() <= 5)).list.first().alias("hnum"),
    )
    return df.drop("name_c", "addr_c", "name_toks", "addr_all")


STREET_TYPES = ["st", "rd", "ave", "dr", "ln", "ct", "cir", "blvd", "pl", "pkwy", "hwy", "trl", "ter", "sq", "way",
                "r", "rte", "che", "imp", "all", "qu", "crs", "fbg", "mrg", "n", "s", "e", "w", "ne", "nw", "se", "sw",
                "no", "nr", "flr", "bldg", "expy", "fwy"]


def blocking_tokens(df: pl.DataFrame, kind: str = "all") -> pl.DataFrame:
    """Long table (rid, h, comp) of hashed blocking tokens. kind in {name, addr, all}. comp marks composite
    tokens (never df-capped): concatenated name c:, name bigram b:, number+word h:/h2:, postal+name-token p:."""
    parts = []
    if kind in ("name", "all"):
        name_t = pl.when(pl.col("core_toks").list.len() > 0).then(pl.col("core_toks")).otherwise(
            pl.col("name_n").str.split(" "))
        nm = df.select("rid", name_t.alias("t"))
        parts.append(nm.select("rid", pl.col("t").list.eval(pl.lit("n:") + pl.element()).alias("tok")))
        parts.append(nm.filter(pl.col("t").list.len() > 1).select(
            "rid", pl.concat_list([pl.lit("c:") + pl.col("t").list.join("")]).alias("tok")))
        parts.append(nm.filter(pl.col("t").list.len() > 1).select(
            "rid", pl.concat_list([pl.lit("b:") + pl.col("t").list.get(0) + pl.lit("_") + pl.col("t").list.get(1)]).alias("tok")))
    if kind in ("addr", "all"):
        parts.append(df.select("rid", pl.col("addr_toks").list.eval(pl.lit("a:") + pl.element()).alias("tok")))
        ex = df.select("rid", "addr_toks").explode("addr_toks").drop_nulls("addr_toks").with_columns(
            pl.int_range(pl.len(), dtype=pl.Int32).over("rid").alias("p")).rename({"addr_toks": "t"})
        num = ex.filter(pl.col("t").str.contains(r"^\d+$"))
        nxt = ex.filter(~pl.col("t").str.contains(r"^\d+$") & ~pl.col("t").is_in(STREET_TYPES))
        comp = []
        for off in (1, 2):
            j = num.with_columns((pl.col("p") + off).alias("p")).join(nxt, on=["rid", "p"], suffix="_n")
            comp.append(j.select("rid", (pl.lit("h:") + pl.col("t") + pl.lit("_") + pl.col("t_n")).alias("tok")))
            if off == 1:
                comp.append(j.filter(pl.col("t").str.len_chars() >= 3).select(
                    "rid", (pl.lit("h2:") + pl.col("t").str.slice(0, 2) + pl.lit("_") + pl.col("t_n")).alias("tok")))
        parts.append(pl.concat(comp).group_by("rid").agg(pl.col("tok")))
        parts.append(df.filter(pl.col("postal").is_not_null()).select(
            "rid", pl.col("core_toks").list.eval(pl.lit("p:") + pl.lit("") + pl.element()).alias("tok"), "postal")
            .explode("tok").drop_nulls("tok").select("rid", (pl.col("tok") + pl.lit("_") + pl.col("postal")).alias("tok")))
    long = pl.concat([p.explode("tok") if p.schema["tok"] == pl.List(pl.Utf8) else p for p in parts])
    long = long.drop_nulls("tok").unique(["rid", "tok"])
    return long.select("rid", pl.col("tok").hash(seed=17).alias("h"),
                       (~(pl.col("tok").str.starts_with("n:") | pl.col("tok").str.starts_with("a:"))).alias("comp"))
