import os
import numpy as np
import polars as pl
from rapidfuzz import process, fuzz
from rapidfuzz.distance import JaroWinkler, Levenshtein
from config import WORK_DIR
from prep import US_STATES, IN_STATES

REC_COLS = ["rid", "country", "name_n", "core_n", "core_toks", "legal_toks", "addr_n", "addr_toks", "nums", "words", "hnum",
            "postal", "name_indic", "business_address"]
STATE_CODES = sorted(set(US_STATES.values()) | set(IN_STATES.values()))


def load_records(split: str):
    """Normalised records + ambiguity counts: how many S1 share the core name / house-number+street key."""
    recs = {}
    for k in (1, 2, 3):
        recs[k] = pl.read_parquet(os.path.join(WORK_DIR, f"norm_{split}_s{k}.parquet"), columns=REC_COLS).with_columns(
            (pl.col("hnum") + pl.lit("_") + pl.col("words").list.first()).alias("akey"))
    nf = recs[1].group_by(["country", "core_n"]).len().rename({"len": "name_freq"})
    af = recs[1].drop_nulls("akey").group_by(["country", "akey"]).len().rename({"len": "addr_freq"})
    for k in (1, 2, 3):
        recs[k] = (recs[k].join(nf, on=["country", "core_n"], how="left").join(af, on=["country", "akey"], how="left")
                   .with_columns(pl.col("name_freq").fill_null(0).cast(pl.UInt32),
                                 pl.col("addr_freq").fill_null(0).cast(pl.UInt32)).drop("akey", "country"))
    return recs


def _cp(a, b, scorer):
    return process.cpdist(a, b, scorer=scorer, workers=-1).astype(np.float32)


def _jacc(a: str, b: str) -> pl.Expr:
    inter = pl.col(a).list.set_intersection(pl.col(b)).list.len()
    uni = pl.col(a).list.set_union(pl.col(b)).list.len()
    return pl.when(uni > 0).then(inter / uni).otherwise(None).cast(pl.Float32)


def context_features(c: pl.DataFrame) -> pl.DataFrame:
    """Rank/gap features within each query's S1 list and each S1's candidate list (by combined retrieval score)."""
    s = pl.col("sc_best")
    return c.with_columns(
        pl.len().over(["src", "c_rid"]).cast(pl.UInt32).alias("q_ncand"),
        (s - s.max().over(["src", "c_rid"])).alias("q_gap_best"),
        s.rank("ordinal", descending=True).over(["src", "c_rid"]).cast(pl.UInt32).alias("q_rank"),
        pl.len().over("s1_rid").cast(pl.UInt32).alias("s_ncand"),
        (s - s.max().over("s1_rid")).alias("s_gap_best"),
        s.rank("ordinal", descending=True).over("s1_rid").cast(pl.UInt32).alias("s_rank"),
        pl.len().over(["s1_rid", "src"]).cast(pl.UInt32).alias("s_ncand_src"),
    ).with_columns(
        (s - s.filter(s < s.max()).max().over(["src", "c_rid"]).fill_null(0)).alias("q_gap_second"),
    )


def pair_features(c: pl.DataFrame, recs: dict) -> pl.DataFrame:
    """c: candidate pairs with src, c_rid, s1_rid, sc_* and rk_* columns (+ context features)."""
    s1 = recs[1].rename(lambda x: "s_" + x)
    c23 = pl.concat([recs[2].with_columns(pl.lit(2, dtype=pl.UInt8).alias("src")),
                     recs[3].with_columns(pl.lit(3, dtype=pl.UInt8).alias("src"))])
    c23 = c23.rename(lambda x: x if x == "src" else "c_" + x)
    d = c.join(s1, left_on="s1_rid", right_on="s_rid", how="left").join(c23, left_on=["src", "c_rid"],
                                                                          right_on=["src", "c_rid"], how="left")
    sn, cn = d["s_name_n"].to_list(), d["c_name_n"].to_list()
    sc, cc = d["s_core_n"].to_list(), d["c_core_n"].to_list()
    sa, ca = d["s_addr_n"].to_list(), d["c_addr_n"].to_list()
    f = {
        "n_ratio": _cp(sn, cn, fuzz.ratio),
        "n_tset": _cp(sn, cn, fuzz.token_set_ratio),
        "c_ratio": _cp(sc, cc, fuzz.ratio),
        "c_tsort": _cp(sc, cc, fuzz.token_sort_ratio),
        "c_tset": _cp(sc, cc, fuzz.token_set_ratio),
        "c_partial": _cp(sc, cc, fuzz.partial_ratio),
        "c_jw": _cp(sc, cc, JaroWinkler.normalized_similarity),
        "c_lev": _cp(sc, cc, Levenshtein.distance),
        "a_ratio": _cp(sa, ca, fuzz.ratio),
        "a_tset": _cp(sa, ca, fuzz.token_set_ratio),
        "a_tsort": _cp(sa, ca, fuzz.token_sort_ratio),
        "a_partial": _cp(sa, ca, fuzz.partial_ratio),
    }
    hs, hc = d["s_hnum"].fill_null("").to_list(), d["c_hnum"].fill_null("").to_list()
    f["h_lev"] = _cp(hs, hc, Levenshtein.distance)
    d = d.with_columns(**{k: pl.Series(v) for k, v in f.items()})
    stc = pl.lit(STATE_CODES)
    d = d.with_columns(
        _jacc("s_core_toks", "c_core_toks").alias("core_jacc"),
        pl.col("s_core_toks").list.set_intersection(pl.col("c_core_toks")).list.len().cast(pl.UInt8).alias("core_inter"),
        _jacc("s_addr_toks", "c_addr_toks").alias("addr_jacc"),
        _jacc("s_words", "c_words").alias("words_jacc"),
        _jacc("s_nums", "c_nums").alias("nums_jacc"),
        pl.col("s_addr_toks").list.set_intersection(pl.col("c_addr_toks")).list.len().cast(pl.UInt8).alias("addr_inter"),
        (pl.col("s_core_toks").list.first() == pl.col("c_core_toks").list.first()).cast(pl.Int8).alias("first_eq"),
        pl.when(pl.col("s_legal_toks").list.len().eq(0) | pl.col("c_legal_toks").list.len().eq(0)).then(-1)
        .otherwise((pl.col("s_legal_toks").list.sort() == pl.col("c_legal_toks").list.sort()).cast(pl.Int8))
        .cast(pl.Int8).alias("legal_eq"),
        pl.when(pl.col("s_hnum").is_null() | pl.col("c_hnum").is_null()).then(-1)
        .otherwise((pl.col("s_hnum") == pl.col("c_hnum")).cast(pl.Int8)).cast(pl.Int8).alias("hnum_eq"),
        pl.when(pl.col("s_postal").is_null() | pl.col("c_postal").is_null()).then(-1)
        .otherwise((pl.col("s_postal") == pl.col("c_postal")).cast(pl.Int8)).cast(pl.Int8).alias("postal_eq"),
        pl.col("s_nums").list.set_intersection(pl.col("c_nums")).list.len().cast(pl.UInt8).alias("nums_inter"),
        pl.col("c_addr_toks").list.len().cast(pl.UInt8).alias("c_addr_len"),
        pl.col("s_addr_toks").list.len().cast(pl.UInt8).alias("s_addr_len"),
        pl.col("c_core_toks").list.len().cast(pl.UInt8).alias("c_core_len"),
        pl.col("s_core_toks").list.len().cast(pl.UInt8).alias("s_core_len"),
        pl.col("c_core_n").str.len_chars().cast(pl.UInt32).alias("c_core_chars"),
        pl.col("s_core_n").str.len_chars().cast(pl.UInt32).alias("s_core_chars"),
        pl.col("c_name_indic").cast(pl.Int8).alias("c_indic"),
        pl.col("c_business_address").str.contains(r"[ऀ-ൿ]").cast(pl.Int8).alias("c_addr_indic"),
        pl.col("s_addr_toks").list.set_intersection(stc).list.set_intersection(
            pl.col("c_addr_toks").list.set_intersection(stc)).list.len().cast(pl.Int8).alias("state_inter"),
        pl.col("c_addr_toks").list.set_intersection(stc).list.len().cast(pl.Int8).alias("c_has_state"),
        (pl.col("s_hnum").cast(pl.Int64, strict=False) - pl.col("c_hnum").cast(pl.Int64, strict=False)).abs()
        .cast(pl.Float32).alias("h_absdiff"),
        pl.when(pl.col("s_hnum").is_null() | pl.col("c_hnum").is_null()).then(-1).otherwise(
            (pl.col("s_hnum").str.starts_with(pl.col("c_hnum")) | pl.col("c_hnum").str.starts_with(pl.col("s_hnum"))).cast(pl.Int8)
        ).cast(pl.Int8).alias("h_prefix"),
        pl.when(pl.col("s_hnum").is_null() | pl.col("c_hnum").is_null()).then(-1).otherwise(
            (pl.col("s_hnum").str.ends_with(pl.col("c_hnum")) | pl.col("c_hnum").str.ends_with(pl.col("s_hnum"))).cast(pl.Int8)
        ).cast(pl.Int8).alias("h_suffix"),
        (pl.col("s_hnum").str.len_chars().cast(pl.Int16) - pl.col("c_hnum").str.len_chars().cast(pl.Int16)).alias("h_lendiff"),
        pl.col("s_nums").list.len().cast(pl.UInt8).alias("s_nnums"), pl.col("c_nums").list.len().cast(pl.UInt8).alias("c_nnums"),
        pl.col("s_name_freq").alias("sf_name"), pl.col("c_name_freq").alias("cf_name"),
        pl.col("s_addr_freq").alias("sf_addr"), pl.col("c_addr_freq").alias("cf_addr"),
    ).with_columns(
        (pl.col("h_absdiff") / pl.max_horizontal(pl.col("s_hnum").cast(pl.Float32, strict=False), pl.lit(1.0)))
        .alias("h_reldiff"),
    )
    drop = [x for x in d.columns if x.startswith("s_") and x not in ("s_ncand", "s_gap_best", "s_rank", "s_ncand_src",
                                                                     "s_addr_len", "s_core_len", "s_core_chars", "s_nnums")]
    drop += [x for x in d.columns if x.startswith("c_") and x not in ("c_rid", "c_addr_len", "c_core_len",
                                                                     "c_core_chars", "c_indic", "c_addr_indic",
                                                                     "c_has_state", "c_nnums", "c_ratio", "c_tsort", "c_tset",
                                                                     "c_partial", "c_jw", "c_lev")]
    return d.drop(drop)


def feature_columns(df: pl.DataFrame):
    excl = {"src_id", "c_rid", "s1_rid", "y", "s1_id", "c_id", "fold"}
    return [c for c in df.columns if c not in excl]
