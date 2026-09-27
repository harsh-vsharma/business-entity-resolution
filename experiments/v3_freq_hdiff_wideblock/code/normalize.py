import unicodedata
import polars as pl

INDIC_RE = r"[ऀ-ൿ]"

def _latin_fold_map():
    src, dst = [], []
    for cp in range(0x00C0, 0x0250):
        ch = chr(cp)
        base = "".join(c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c))
        if base != ch and base.isascii() and base:
            src.append(ch); dst.append(base)
    for a, b in [("ß", "ss"), ("æ", "ae"), ("Æ", "AE"), ("œ", "oe"), ("Œ", "OE"), ("ø", "o"), ("Ø", "O"),
                 ("đ", "d"), ("Đ", "D"), ("ł", "l"), ("Ł", "L"), ("’", "'"), ("‘", "'"), ("`", "'")]:
        src.append(a); dst.append(b)
    return src, dst

FOLD_SRC, FOLD_DST = _latin_fold_map()

LEGAL_CANON = {
    "incorporated": "inc", "inc": "inc", "corporation": "corp", "corp": "corp", "company": "co", "co": "co",
    "limited": "ltd", "ltd": "ltd", "private": "pvt", "pvt": "pvt", "llc": "llc", "pllc": "pllc", "llp": "llp",
    "lp": "lp", "plc": "plc", "pc": "pc", "pa": "pa", "ltda": "ltd", "gmbh": "gmbh",
    "sarl": "sarl", "sas": "sas", "sasu": "sasu", "sa": "sa", "sci": "sci", "eurl": "eurl", "ei": "ei",
    "snc": "snc", "cie": "cie", "public": "public", "scop": "scop", "selarl": "selarl", "scm": "scm",
}
NAME_STOP = {"the", "and", "of", "a", "an", "et", "de", "des", "du", "la", "le", "les", "l", "d", "f", "k", "fka", "dba", "aka", "www", "com", "net", "org", "http", "https"}

ADDR_CANON = {
    "street": "st", "str": "st", "saint": "st", "road": "rd", "avenue": "ave", "av": "ave", "drive": "dr",
    "lane": "ln", "court": "ct", "circle": "cir", "boulevard": "blvd", "bd": "blvd", "bvd": "blvd", "place": "pl",
    "parkway": "pkwy", "highway": "hwy", "suite": "ste", "sainte": "ste", "apartment": "apt", "north": "n",
    "south": "s", "east": "e", "west": "w", "northeast": "ne", "northwest": "nw", "southeast": "se",
    "southwest": "sw", "trail": "trl", "terrace": "ter", "square": "sq", "mount": "mt", "fort": "ft",
    "marg": "mrg", "near": "nr", "opposite": "opp", "opp": "opp", "sector": "sec", "floor": "flr",
    "building": "bldg", "nagar": "ngr", "route": "rte", "chemin": "che", "ch": "che", "impasse": "imp",
    "allee": "all", "quai": "qu", "cours": "crs", "faubourg": "fbg", "rue": "r", "expressway": "expy",
    "freeway": "fwy", "point": "pt", "crossing": "xing", "heights": "hts", "junction": "jct", "center": "ctr",
    "centre": "ctr", "plaza": "plz", "unit": "unit", "number": "no", "num": "no",
}
ADDR_DROP = {"none", "null", "nan", "na", "n", "unknown", "no", "unit", "apt", "ste", "flr", "the", "of", "de", "du",
             "des", "la", "le", "les", "d", "l", "and", "c", "o"}

US_STATES = {
    "alabama": "al", "alaska": "ak", "arizona": "az", "arkansas": "ar", "california": "ca", "colorado": "co",
    "connecticut": "ct", "delaware": "de", "district of columbia": "dc", "florida": "fl", "georgia": "ga",
    "hawaii": "hi", "idaho": "id", "illinois": "il", "indiana": "in", "iowa": "ia", "kansas": "ks",
    "kentucky": "ky", "louisiana": "la", "maine": "me", "maryland": "md", "massachusetts": "ma",
    "michigan": "mi", "minnesota": "mn", "mississippi": "ms", "missouri": "mo", "montana": "mt",
    "nebraska": "ne", "nevada": "nv", "new hampshire": "nh", "new jersey": "nj", "new mexico": "nm",
    "new york": "ny", "north carolina": "nc", "north dakota": "nd", "ohio": "oh", "oklahoma": "ok",
    "oregon": "or", "pennsylvania": "pa", "rhode island": "ri", "south carolina": "sc", "south dakota": "sd",
    "tennessee": "tn", "texas": "tx", "utah": "ut", "vermont": "vt", "virginia": "va", "washington": "wa",
    "west virginia": "wv", "wisconsin": "wi", "wyoming": "wy", "puerto rico": "pr",
}


def fold_expr(col: pl.Expr) -> pl.Expr:
    return col.str.replace_many(FOLD_SRC, FOLD_DST).str.to_lowercase()


def clean_expr(col: pl.Expr) -> pl.Expr:
    return (fold_expr(col)
            .str.replace_all(r"\b(\p{L})\.", "$1")
            .str.replace_all(r"&", " and ")
            .str.replace_all(r"'", "")
            .str.replace_all(r"[^\p{L}\p{N}\p{M}]+", " ")
            .str.strip_chars())


def add_clean_columns(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        clean_expr(pl.col("business_name")).alias("name_c"),
        clean_expr(pl.col("business_address")).alias("addr_c"),
        pl.col("business_name").str.contains(INDIC_RE).alias("name_indic"),
    )
