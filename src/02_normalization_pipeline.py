import argparse
import csv
import html
import json
import math
import os
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
except ImportError:  # pragma: no cover - fallback when PySastrawi is absent
    StemmerFactory = None  # type: ignore[assignment]
    StopWordRemoverFactory = None  # type: ignore[assignment]


SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"

DEFAULT_V1_CSV = RAW_DIR / "raw_youtube_comments.csv"
DEFAULT_V2_CSV = RAW_DIR / "raw_youtube_comments_v2_extra.csv"
DEFAULT_OUTPUT_CSV = INTERIM_DIR / "dataset_normalized_4layer.csv"
DEFAULT_SUMMARY_JSON = METRICS_DIR / "normalization_summary.json"

VALID_PROFILES = frozenset({"neural", "lexical"})

ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u2060\u00ad]")
CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
REGIONAL_INDICATOR_RUN_RE = re.compile(r"[\U0001F1E6-\U0001F1FF]{3,}")
URL_RE = re.compile(
    r"(?:https?://|www\.)[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+",
    re.IGNORECASE,
)
HANDLE_RE = re.compile(r"(?<![A-Za-z0-9_.-])@[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*")
SINGLE_SEP_RUN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Za-z0-9][/._|]){3,}"
    r"(?:[A-Za-z0-9]|777|888|999|4[dD]|138|303|168|855)(?![A-Za-z0-9])"
)
CAMELCASE_BOUNDARY_RE = re.compile(r"(?<=[a-z])(?=[A-Z])")
SCORE_TOKEN_RE = re.compile(r"(?<!\w)\d+(?:-\d+)+(?!\w)")
ELONGATION_RE = re.compile(r"([a-z])\1{2,}")

SMALL_CAPS_MAP = {
    "\u1d00": "a",
    "\u1d04": "c",
    "\u1d05": "d",
    "\u1d07": "e",
    "\u1d0a": "j",
    "\u1d0b": "k",
    "\u1d0c": "l",
    "\u1d0d": "m",
    "\u1d0f": "o",
    "\u1d18": "p",
    "\u1d1b": "t",
    "\u1d1c": "u",
    "\u1d20": "v",
    "\u1d21": "w",
    "\u1d22": "z",
    "\u0262": "g",
    "\u0299": "b",
    "\u029c": "h",
    "\u026a": "i",
    "\u0274": "n",
    "\u0280": "r",
    "\u028f": "y",
    "\u029f": "l",
    "\ua730": "f",
    "\ua731": "s",
    "\ua7af": "q",
}

NON_NFKD_DIGIT_MAP = {
    **{chr(0x2460 + i): str(i + 1) for i in range(9)},
    "\u24ea": "0",
    "\u24ff": "0",
    **{chr(0x24F5 + i): str(i + 1) for i in range(9)},
    **{chr(0x2776 + i): str(i + 1) for i in range(9)},
    **{chr(0x2780 + i): str(i + 1) for i in range(9)},
    **{chr(0x278A + i): str(i + 1) for i in range(9)},
}

LETTERLIKE_MAP = {
    "\U0001d50c": "I",
    "\u2111": "I",
    "\u2102": "C",
    "\u210d": "H",
    "\u2115": "N",
    "\u2119": "P",
    "\u211a": "Q",
    "\u211d": "R",
    "\u2124": "Z",
    "\u212c": "B",
    "\u2130": "E",
    "\u2131": "F",
    "\u210b": "H",
    "\u2110": "I",
    "\u2112": "L",
    "\u2133": "M",
    "\u211b": "R",
    "\u212f": "e",
    "\u210a": "g",
    "\u2134": "o",
    "\u2113": "l",
    "\U00010297": "T",
}

HOMOGLYPH_MAP = {
    "\u0430": "a",
    "\u0432": "b",
    "\u0435": "e",
    "\u0451": "e",
    "\u043a": "k",
    "\u043c": "m",
    "\u043d": "h",
    "\u043e": "o",
    "\u0440": "p",
    "\u0441": "c",
    "\u0442": "t",
    "\u0443": "y",
    "\u04af": "y",
    "\u0445": "x",
    "\u044f": "r",
    "\u0455": "s",
    "\u0456": "i",
    "\u0457": "i",
    "\u04cf": "i",
    "\u0458": "j",
    "\u0501": "d",
    "\u050d": "g",
    "\u051b": "q",
    "\u051d": "w",
    "\u0410": "A",
    "\u0412": "B",
    "\u0415": "E",
    "\u0401": "E",
    "\u041a": "K",
    "\u041c": "M",
    "\u041d": "H",
    "\u041e": "O",
    "\u0420": "P",
    "\u0421": "C",
    "\u0422": "T",
    "\u0423": "Y",
    "\u04ae": "Y",
    "\u0425": "X",
    "\u042f": "R",
    "\u0405": "S",
    "\u0406": "I",
    "\u0407": "I",
    "\u04c0": "I",
    "\u0408": "J",
    "\u03b1": "a",
    "\u03b2": "b",
    "\u03b3": "y",
    "\u03b5": "e",
    "\u03b7": "n",
    "\u03b9": "i",
    "\u03ba": "k",
    "\u03bc": "u",
    "\u03bd": "v",
    "\u03bf": "o",
    "\u03c1": "p",
    "\u03c2": "s",
    "\u03c3": "s",
    "\u03c4": "t",
    "\u03c5": "u",
    "\u03c7": "x",
    "\u03c9": "w",
    "\u0391": "A",
    "\u0392": "B",
    "\u0395": "E",
    "\u0396": "Z",
    "\u0397": "H",
    "\u0399": "I",
    "\u039a": "K",
    "\u039b": "A",
    "\u039c": "M",
    "\u039d": "N",
    "\u039f": "O",
    "\u03a1": "P",
    "\u03a4": "T",
    "\u03a5": "Y",
    "\u03a7": "X",
    "\u0418": "I",
}

LEET_MAP = {
    "0": "o",
    "4": "a",
    "3": "e",
    "1": "i",
    "5": "s",
    "7": "t",
}

SITE_WHITELIST = frozenset(
    {
        "sport77",
        "sports77",
        "liga1",
        "ps4",
        "ps5",
        "mp3",
        "mp4",
        "4k",
        "rtx303",
        "office365",
        "cr7",
        "lm10",
        "u17",
        "u19",
        "u20",
        "u23",
        "mpl14",
        "mpl15",
        "m5",
        "m6",
        "m7",
        "day365",
        "hari365",
        "level99",
        "lvl99",
        "ep138",
        "part77",
        "menit77",
        "nomor77",
        "season77",
        "top10",
        "top50",
        "ep20",
        "eps20",
        "eps27",
        "part2",
        "codmw4",
        "s16",
        "s17",
        "s18",
        "win10",
        "win11",
        "pekan10",
        "menit10",
        "hari2",
        "tahun2025",
        "tahun2026",
        "salat24434",
        "sholat24434",
        "gelora10",
    }
)

WHITELIST_ENCLITICS = ("nya", "ku", "mu", "pun", "lah", "kah")

NON_SITE_PREFIX_STEMS = frozenset(
    {
        "pekan",
        "menit",
        "detik",
        "jam",
        "hari",
        "day",
        "minggu",
        "bulan",
        "tahun",
        "part",
        "ep",
        "eps",
        "episode",
        "bab",
        "pasal",
        "ayat",
        "nomor",
        "no",
        "kode",
        "level",
        "lvl",
        "season",
        "top",
        "rank",
        "win",
        "iphone",
        "redmi",
        "poco",
        "oppo",
        "vivo",
        "realme",
        "samsung",
        "android",
        "codmw",
        "fifa",
        "pes",
        "gta",
        "mpl",
        "msc",
        "euro",
        "piala",
        "salat",
        "sholat",
        "usia",
        "umur",
        "rtx",
        "office",
        "seson",
        "lv",
        "s",
        "main",
        "maen",
        "udah",
        "sudah",
        "ampe",
        "sampe",
        "lawan",
        "ber",
        "player",
        "scene",
        "bang",
        "skylar",
        "coblos",
    }
)

PROMO_PREFIXES = (
    ("maindi", ("main", "di")),
    ("maendi", ("maen", "di")),
    ("bareng", ("bareng",)),
    ("punya", ("punya",)),
    ("sama", ("sama",)),
    ("bandar", ("bandar",)),
    ("mantapp", ("mantapp",)),
    ("mantap", ("mantap",)),
    ("situs", ("situs",)),
    ("google", ("google",)),
    ("daftar", ("daftar",)),
    ("ketik", ("ketik",)),
    ("login", ("login",)),
    ("pakai", ("pakai",)),
    ("main", ("main",)),
    ("maen", ("maen",)),
    ("agen", ("agen",)),
    ("link", ("link",)),
    ("cari", ("cari",)),
    ("coba", ("coba",)),
    ("pake", ("pake",)),
    ("join", ("join",)),
    ("dari", ("dari",)),
    ("klik", ("klik",)),
    ("cek", ("cek",)),
    ("gas", ("gas",)),
    ("di", ("di",)),
    ("ke", ("ke",)),
)

PROTECTED_2LETTER_WORDS = frozenset(
    {
        "di",
        "ke",
        "yg",
        "ga",
        "gk",
        "ya",
        "lu",
        "lo",
        "ni",
        "tu",
        "ku",
        "mu",
        "se",
        "si",
        "eh",
        "oh",
        "ok",
        "bg",
        "om",
        "gw",
        "sy",
        "sd",
        "tp",
        "jd",
        "dg",
        "lg",
        "dr",
        "sm",
        "bs",
        "jg",
        "aj",
        "bu",
        "no",
        "to",
        "in",
        "on",
        "of",
        "at",
        "is",
        "it",
        "my",
        "we",
        "he",
        "me",
        "tv",
        "ig",
        "fb",
        "wa",
        "yt",
        "ml",
        "ff",
        "gg",
        "ez",
        "op",
        "id",
        "am",
        "im",
        "ae",
        "ko",
        "go",
        "up",
        "by",
        "ii",
        "ss",
        "jp",
        "wd",
        "fc",
        "sc",
        "cf",
        "rc",
        "la",
        "el",
        "da",
        "fy",
        "xg",
        "hp",
        "pc",
        "ac",
        "rt",
        "rw",
        "pt",
        "cv",
        "rp",
        "jt",
        "rb",
    }
)

KNOWN_COMPLETE_SITE_STEMS = frozenset(
    {
        "pulau",
        "berkah",
        "siap",
        "mona",
        "dora",
        "probet",
        "wbtoto",
        "alexis",
        "aero",
        "garuda",
        "dewa",
        "koislot",
        "topslot",
        "hokibos",
        "agustoto",
        "mandalika",
        "suges",
        "bowo",
        "suhu",
        "zara",
        "playbook",
        "udintogel",
    }
)

SITE_SUFFIX_CORE = (
    r"(?:777|888|999|77|88|99|4d|46|138|303|168|855|"
    r"188|288|388|588|688|788|868|988|118|328|898)"
)
SITE_SUFFIX_RE = re.compile(rf"{SITE_SUFFIX_CORE}$")
SITE_SUFFIX_PROTECT_RE = re.compile(rf"{SITE_SUFFIX_CORE}(?:nya|ku|mu)?$")
STRONG_SITE_RE = re.compile(rf"(?<![a-z])([a-z]{{3,20}}{SITE_SUFFIX_CORE})(?![0-9])")
GENERAL_SITE_RE = re.compile(r"(?<![a-z])([a-z]{3,16}(?:[1-9][0-9]|[1-9][0-9]{2}))(?![0-9])")
FOUR_PLUS_DIGIT_SITE_RE = re.compile(r"^[a-z]+\d{4,}$")
YEAR_RANGE_SET = frozenset(str(y) for y in range(1990, 2031))

NON_NUMERIC_BRANDS = frozenset(
    {
        "pulauwin",
        "pulauuin",
        "dewadora",
        "koislot",
        "agustoto",
        "garudahoki",
        "topslot",
        "hokibos",
        "bandarpulau",
    }
)

COMPOUND_BRAND_RE = re.compile(
    r"(?<![a-z])((?:pulau|dewa|raja|sultan|garuda|koi|hoki|naga|zeus|mahjong|top|mega|super|bos|indo|jago|cuan|gacor)"
    r"(?:win|slot|toto|togel|hoki|bet|play|vip|jp|dora|bos))(?![a-z])"
)

MERGED_KEYWORD_HINTS = frozenset(
    {
        "slot",
        "gacor",
        "gacir",
        "gachor",
        "maxwin",
        "mekswin",
        "togel",
        "judol",
        "scatter",
        "pulau",
        "mona",
        "dora",
        "pasti",
        "menang",
        "cuan",
        "bonus",
        "bandar",
        "rungkad",
        "situs",
        "pulauwin",
        "dewadora",
        "koislot",
        "siap46",
        "depo",
        "jepe",
        "wede",
        "jakpot",
    }
)

TWO_TOKEN_DOMAIN_MERGES = frozenset(
    {
        "depo",
        "slot",
        "cuan",
        "hoki",
        "toto",
        "agen",
        "link",
        "live",
        "spin",
        "main",
        "maen",
        "cair",
        "paus",
        "pola",
        "auto",
        "wd",
        "jp",
        "gacor",
        "gacir",
        "maxwin",
        "togel",
        "judol",
        "bonus",
        "promo",
        "modal",
        "daftar",
        "saldo",
        "bandar",
        "situs",
        "jepe",
        "wede",
    }
)

DOMAIN_SLANG_MAP = {
    "gacir": "gacor",
    "gachor": "gacor",
    "jepe": "jp",
    "jepey": "jp",
    "wede": "wd",
    "mekswin": "maxwin",
    "makswin": "maxwin",
    "jakpot": "jackpot",
    "jekpot": "jackpot",
    "dftr": "daftar",
}

LEXICAL_SLANG_MAP = {
    "gk": "tidak",
    "gak": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "ngga": "tidak",
    "enggak": "tidak",
    "kagak": "tidak",
    "tdk": "tidak",
    "yg": "yang",
    "dgn": "dengan",
    "utk": "untuk",
    "krn": "karena",
    "sdh": "sudah",
    "udh": "sudah",
    "blm": "belum",
    "tp": "tetapi",
    "klo": "kalau",
}

LEXICAL_KEEP_WORDS = frozenset(
    {
        "stop",
        "berhenti",
        "jangan",
        "bukan",
        "anti",
        "blokir",
        "korban",
        "bot",
        "tidak",
    }
)

FALLBACK_STOPWORDS = frozenset(
    {
        "yang",
        "di",
        "ke",
        "dari",
        "dan",
        "atau",
        "ini",
        "itu",
        "untuk",
        "dengan",
        "pada",
        "adalah",
        "sebagai",
        "akan",
        "sudah",
        "telah",
        "juga",
        "karena",
        "kalau",
        "tetapi",
        "tapi",
        "bisa",
        "ada",
        "lagi",
        "saja",
        "aja",
        "ya",
        "nya",
        "sih",
        "nih",
        "kok",
        "deh",
        "dong",
    }
)

_SASTRAWI_STEMMER: Any | None = None
_SASTRAWI_STOPWORDS: frozenset[str] | None = None
_STEM_CACHE: dict[str, str] = {}

_USER_SENTINEL = "\x01user\x01"
_URL_SENTINEL = "\x01url\x01"
_CAMEL_SEP_SENTINEL = "\x03"


def _get_sastrawi_tools() -> tuple[Any | None, frozenset[str]]:
    global _SASTRAWI_STEMMER, _SASTRAWI_STOPWORDS
    if _SASTRAWI_STOPWORDS is None:
        if StopWordRemoverFactory is not None:
            sw = set(StopWordRemoverFactory().get_stop_words())
        else:
            sw = set(FALLBACK_STOPWORDS)
        sw.update({"yg", "dgn", "utk", "krn", "sdh", "udh", "blm", "tp", "klo", "di", "ke", "ya"})
        _SASTRAWI_STOPWORDS = frozenset(sw - LEXICAL_KEEP_WORDS)
    if _SASTRAWI_STEMMER is None and StemmerFactory is not None:
        _SASTRAWI_STEMMER = StemmerFactory().create_stemmer()
    return _SASTRAWI_STEMMER, _SASTRAWI_STOPWORDS


def _stem_cached(token: str) -> str:
    stemmer, _ = _get_sastrawi_tools()
    if stemmer is None:
        return token
    cached = _STEM_CACHE.get(token)
    if cached is not None:
        return cached
    cur = token
    for _ in range(3):
        nxt = stemmer.stem(cur)
        if nxt == cur:
            break
        cur = nxt
    _STEM_CACHE[token] = cur
    return cur


def _coerce_text(text: Any) -> str:
    if text is None:
        return ""
    if isinstance(text, float) and math.isnan(text):
        return ""
    if isinstance(text, str):
        return text
    return str(text)


def normalize_raw_minimal(text: str) -> str:
    """Collapse control chars and whitespace only, preserving obfuscation intact."""
    text_str = _coerce_text(text)
    if not text_str:
        return ""
    cleaned = CTRL_CHARS_RE.sub(" ", text_str)
    return re.sub(r"\s+", " ", cleaned).strip()


def _is_styled_or_latin(ch: str) -> bool:
    cp = ord(ch)
    return (
        (ch.isascii() and ch.isalnum())
        or 0x1D400 <= cp <= 0x1D7FF
        or 0x2460 <= cp <= 0x24FF
        or 0x2776 <= cp <= 0x2793
        or 0x1F110 <= cp <= 0x1F189
        or 0xFF01 <= cp <= 0xFF5E
        or ch in SMALL_CAPS_MAP
        or ch in NON_NFKD_DIGIT_MAP
        or ch in LETTERLIKE_MAP
        or ch in HOMOGLYPH_MAP
    )


def _layer1_unicode_and_marks(text_no_zw: str) -> tuple[str, int, int]:
    unicode_styled_count = 0
    combining_mark_count = 0

    ri_matches = list(REGIONAL_INDICATOR_RUN_RE.finditer(text_no_zw))
    ri_indices: set[int] = set()
    for match in ri_matches:
        unicode_styled_count += match.end() - match.start()
        ri_indices.update(range(match.start(), match.end()))

    prev_latin_or_comb = False
    for idx, ch in enumerate(text_no_zw):
        cp = ord(ch)
        if 0x0300 <= cp <= 0x036F:
            if prev_latin_or_comb:
                combining_mark_count += 1
        else:
            prev_latin_or_comb = _is_styled_or_latin(ch)

        if idx in ri_indices:
            continue
        if (
            0x1D400 <= cp <= 0x1D7FF
            or 0x249C <= cp <= 0x24E9
            or 0x1F110 <= cp <= 0x1F189
            or 0xFF01 <= cp <= 0xFF5E
            or ch in SMALL_CAPS_MAP
            or ch in NON_NFKD_DIGIT_MAP
            or ch in LETTERLIKE_MAP
        ):
            unicode_styled_count += 1

    def _ri_to_ascii(match: re.Match[str]) -> str:
        return "".join(chr(ord("A") + (ord(c) - 0x1F1E6)) for c in match.group(0))

    text = REGIONAL_INDICATOR_RUN_RE.sub(_ri_to_ascii, text_no_zw)

    mapped_chars: list[str] = []
    for ch in text:
        cp = ord(ch)
        if 0x1F170 <= cp <= 0x1F189:
            mapped_chars.append(chr(ord("A") + (cp - 0x1F170)))
        elif 0x1F150 <= cp <= 0x1F169:
            mapped_chars.append(chr(ord("A") + (cp - 0x1F150)))
        elif 0x1F130 <= cp <= 0x1F149:
            mapped_chars.append(chr(ord("A") + (cp - 0x1F130)))
        elif 0x1F110 <= cp <= 0x1F129:
            mapped_chars.append(chr(ord("A") + (cp - 0x1F110)))
        elif 0x24B6 <= cp <= 0x24CF:
            mapped_chars.append(chr(ord("A") + (cp - 0x24B6)))
        elif 0x24D0 <= cp <= 0x24E9:
            mapped_chars.append(chr(ord("a") + (cp - 0x24D0)))
        elif 0x249C <= cp <= 0x24B5:
            mapped_chars.append(chr(ord("a") + (cp - 0x249C)))
        elif ch in SMALL_CAPS_MAP:
            mapped_chars.append(SMALL_CAPS_MAP[ch])
        elif ch in NON_NFKD_DIGIT_MAP:
            mapped_chars.append(NON_NFKD_DIGIT_MAP[ch])
        elif ch in LETTERLIKE_MAP:
            mapped_chars.append(LETTERLIKE_MAP[ch])
        else:
            mapped_chars.append(ch)

    nfkd = unicodedata.normalize("NFKD", "".join(mapped_chars))
    no_marks = "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn")
    return no_marks, unicode_styled_count, combining_mark_count


def _layer2_homoglyphs(text: str) -> tuple[str, int]:
    homoglyph_count = 0
    out: list[str] = []
    for ch in text:
        mapped = HOMOGLYPH_MAP.get(ch)
        if mapped is not None:
            homoglyph_count += 1
            out.append(mapped)
        else:
            out.append(ch)
    return "".join(out), homoglyph_count


def _mask_urls_and_handles(text: str, profile: str) -> str:
    def _url_repl(match: re.Match[str]) -> str:
        raw = match.group(0)
        trimmed = raw.rstrip(".,!?;:)]}>\"'")
        suffix = raw[len(trimmed) :]
        return f" {_URL_SENTINEL} {suffix}"

    masked = URL_RE.sub(_url_repl, text)
    masked = re.sub(r"<url>", f" {_URL_SENTINEL} ", masked, flags=re.IGNORECASE)

    user_token = f" {_USER_SENTINEL} " if profile == "neural" else " "
    masked = HANDLE_RE.sub(user_token, masked)
    masked = re.sub(r"<user>", user_token, masked, flags=re.IGNORECASE)
    return masked


def _collapse_separator_splits(text: str) -> tuple[str, int]:
    sep_count = 0

    def _repl(match: re.Match[str]) -> str:
        nonlocal sep_count
        matched = match.group(0)
        if not any(ch.isalpha() for ch in matched):
            return matched
        sep_count += 1
        return re.sub(r"[/._|]", "", matched)

    collapsed = SINGLE_SEP_RUN_RE.sub(_repl, text)
    return collapsed, sep_count


def _is_whitelisted_token(tok: str) -> bool:
    if tok in SITE_WHITELIST:
        return True
    for base in SITE_WHITELIST:
        if tok.startswith(base) and tok[len(base) :] in WHITELIST_ENCLITICS:
            return True
    return False


def _matches_known_site_or_brand(token: str, allow_general: bool = True) -> bool:
    if _is_whitelisted_token(token) or FOUR_PLUS_DIGIT_SITE_RE.match(token):
        return False
    if token in NON_NUMERIC_BRANDS or COMPOUND_BRAND_RE.fullmatch(token):
        return True
    if STRONG_SITE_RE.fullmatch(token):
        return True
    if allow_general and GENERAL_SITE_RE.fullmatch(token):
        stem = re.sub(r"\d+$", "", token)
        digits = token[len(stem) :]
        if stem not in NON_SITE_PREFIX_STEMS and digits not in YEAR_RANGE_SET:
            return True
    return False


def _is_fragment_token(tok: str) -> bool:
    if _is_whitelisted_token(tok) or tok in {_USER_SENTINEL, _URL_SENTINEL}:
        return False
    return bool(re.fullmatch(r"[a-z]{1,2}|[a-z]{1,2}\d{1,4}|\d{1,3}", tok))


def _should_merge_run(run: list[str]) -> bool:
    if len(run) < 2:
        return False
    letter_tokens = [t for t in run if re.search(r"[a-z]", t)]
    if len(letter_tokens) < 2:
        return False

    single_char_letters = sum(1 for t in run if re.fullmatch(r"[a-z]", t))
    joined = "".join(run)

    if len(run) >= 3:
        if single_char_letters >= 2:
            return True
        last = run[-1]
        has_tail_digits = bool(re.fullmatch(r"[a-z]{1,2}\d{2,4}", last)) or bool(
            re.fullmatch(r"\d{1,3}", last) and re.search(r"[a-z]\d*$", run[-2])
        )
        non_stopword_2char = sum(
            1 for t in run if re.fullmatch(r"[a-z]{2}", t) and t not in PROTECTED_2LETTER_WORDS
        )
        if has_tail_digits and (single_char_letters >= 1 or non_stopword_2char >= 1):
            return True
        if single_char_letters >= 1 and (
            SITE_SUFFIX_RE.search(joined) or any(kw in joined for kw in MERGED_KEYWORD_HINTS)
        ):
            return True
        if all(len(t) <= 2 for t in run) and (
            joined in TWO_TOKEN_DOMAIN_MERGES or _matches_known_site_or_brand(joined)
        ):
            return True

    if len(run) == 2:
        if run[0] in PROTECTED_2LETTER_WORDS or run[1] in PROTECTED_2LETTER_WORDS:
            return False
        if re.fullmatch(r"[a-z]{1,2}", run[0]) and re.fullmatch(r"[a-z]{1,2}\d{2,4}", run[1]):
            return True
        if joined in TWO_TOKEN_DOMAIN_MERGES or _matches_known_site_or_brand(joined):
            return True

    return False


def _can_merge_pair(cur: str, nxt: str) -> bool:
    cand_pair = cur + nxt
    if cand_pair in NON_NUMERIC_BRANDS:
        return True
    nxt_stem = re.sub(r"\d+$", "", nxt)
    if nxt_stem in KNOWN_COMPLETE_SITE_STEMS:
        return False
    if len(nxt_stem) >= 5 and _matches_known_site_or_brand(nxt, allow_general=False):
        return False
    if len(cur) >= 3 and nxt in {
        "jp", "wd", "bet", "win", "slot", "toto", "togel",
        "hoki", "play", "vip", "bos", "dora", "gacor",
    }:
        return False
    return _matches_known_site_or_brand(cand_pair, allow_general=False)


def _merge_site_digits_pass(
    tokens: list[str],
    camel_flags: list[bool],
) -> tuple[list[str], list[bool], int]:
    """Merge [a-z]{3,16} stems with separated strong site digits (e.g., lau 777 -> lau777)."""
    out_tokens: list[str] = []
    out_flags: list[bool] = []
    merges = 0
    idx = 0
    m = len(tokens)
    while idx < m:
        cur = tokens[idx]
        if (
            idx + 1 < m
            and cur
            and tokens[idx + 1]
            and cur not in (_USER_SENTINEL, _URL_SENTINEL)
            and tokens[idx + 1] not in (_USER_SENTINEL, _URL_SENTINEL)
            and re.fullmatch(r"[a-z]{3,16}", cur)
            and cur not in NON_SITE_PREFIX_STEMS
        ):
            nxt = tokens[idx + 1]
            from_camel = camel_flags[idx]
            if re.fullmatch(r"\d", nxt):
                d_end = idx + 1
                digit_parts: list[str] = []
                while d_end < m and re.fullmatch(r"\d", tokens[d_end]):
                    digit_parts.append(tokens[d_end])
                    d_end += 1
                digits_joined = "".join(digit_parts)
                if len(digit_parts) >= 2 and len(digits_joined) in (2, 3):
                    cand = cur + digits_joined
                    if _matches_known_site_or_brand(cand, allow_general=False):
                        out_tokens.append(cand)
                        out_flags.append(from_camel)
                        if not from_camel:
                            merges += 1
                        idx = d_end
                        continue
            elif re.fullmatch(SITE_SUFFIX_CORE, nxt):
                cand = cur + nxt
                if _matches_known_site_or_brand(cand, allow_general=False):
                    out_tokens.append(cand)
                    out_flags.append(from_camel)
                    if not from_camel:
                        merges += 1
                    idx += 2
                    continue
        out_tokens.append(cur)
        out_flags.append(camel_flags[idx])
        idx += 1
    return out_tokens, out_flags, merges


def _space_merge_tokens(normal_lower: str) -> tuple[str, int]:
    # Punctuation was already normalized to spaces; keep camel sentinel intact for attribution.
    bounded = normal_lower.replace(_CAMEL_SEP_SENTINEL, f" {_CAMEL_SEP_SENTINEL} ")
    raw_tokens = bounded.split()
    if not raw_tokens:
        return "", 0

    stripped_tokens = [
        "" if t in (_CAMEL_SEP_SENTINEL, "\x00") else t
        for t in raw_tokens
    ]

    merged_out: list[str] = []
    camel_flags: list[bool] = []
    space_split_count = 0
    i = 0
    n = len(stripped_tokens)

    while i < n:
        if raw_tokens[i] == _CAMEL_SEP_SENTINEL:
            if camel_flags:
                camel_flags[-1] = True
            i += 1
            continue

        tok = stripped_tokens[i]
        if tok and _is_fragment_token(tok):
            j = i
            saw_camel = False
            while j < n:
                if raw_tokens[j] == _CAMEL_SEP_SENTINEL:
                    saw_camel = True
                    j += 1
                    continue
                if stripped_tokens[j] and _is_fragment_token(stripped_tokens[j]):
                    j += 1
                else:
                    break

            run = [stripped_tokens[k] for k in range(i, j) if raw_tokens[k] != _CAMEL_SEP_SENTINEL]
            run_indices = [k for k in range(i, j) if raw_tokens[k] != _CAMEL_SEP_SENTINEL]

            # Protect leading 2-letter Indonesian words when the suffix forms a valid merge itself.
            pop_idx = 0
            while pop_idx < len(run) and run[pop_idx] in PROTECTED_2LETTER_WORDS and len(run) - pop_idx > 2:
                sub_run = run[pop_idx + 1 :]
                if _should_merge_run(sub_run):
                    merged_out.append(raw_tokens[run_indices[pop_idx]])
                    camel_flags.append(False)
                    pop_idx += 1
                else:
                    break

            rem_run = run[pop_idx:]
            if _should_merge_run(rem_run):
                merged_tok = "".join(rem_run)
                if not _is_whitelisted_token(merged_tok) and not saw_camel:
                    space_split_count += 1
                merged_out.append(merged_tok)
                camel_flags.append(False)
                i = j
                continue

            start_k = run_indices[pop_idx] if pop_idx < len(run_indices) else i
            merged_out.append(raw_tokens[start_k])
            camel_flags.append(False)
            i = start_k + 1
            continue

        merged_out.append(raw_tokens[i])
        camel_flags.append(False)
        i += 1

    # Pass A: merge stem + separated site digits before fragment-pair merges (e.g. pu + lau + 777).
    pass_a_tokens, pass_a_flags, digit_merges = _merge_site_digits_pass(merged_out, camel_flags)
    space_split_count += digit_merges

    # Pass B: merge split halves of a site/brand (e.g. pula + uwin, pu + lau777).
    final_tokens: list[str] = []
    idx = 0
    m = len(pass_a_tokens)

    while idx < m:
        cur = pass_a_tokens[idx]
        if (
            idx + 1 < m
            and cur
            and pass_a_tokens[idx + 1]
            and cur not in (_USER_SENTINEL, _URL_SENTINEL)
            and pass_a_tokens[idx + 1] not in (_USER_SENTINEL, _URL_SENTINEL)
        ):
            nxt = pass_a_tokens[idx + 1]
            from_camel = pass_a_flags[idx]
            if (
                re.fullmatch(r"[a-z]{1,6}", cur)
                and re.fullmatch(r"[a-z]{2,12}\d{0,4}", nxt)
                and cur not in PROTECTED_2LETTER_WORDS
                and cur not in {"yang", "dan", "atau", "ini", "itu", "ada", "untuk", "dari"}
                and not _is_whitelisted_token(nxt)
                and not nxt.endswith("bet")
            ):
                cand_pair = cur + nxt
                nxt_already_site = len(cur) >= 3 and _matches_known_site_or_brand(nxt, allow_general=False)
                if not nxt_already_site and _can_merge_pair(cur, nxt):
                    final_tokens.append(cand_pair)
                    if not from_camel:
                        space_split_count += 1
                    idx += 2
                    continue

        final_tokens.append(cur)
        idx += 1

    space_merged = " ".join(final_tokens)

    def _multi_space_site_repl(match: re.Match[str]) -> str:
        nonlocal space_split_count
        stem, digits = match.group(1), match.group(2)
        cand = stem + digits
        if stem in NON_SITE_PREFIX_STEMS or _is_whitelisted_token(cand):
            return match.group(0)
        space_split_count += 1
        return cand

    space_merged = re.sub(
        rf"\b([a-z]{{3,16}})\s{{2,}}({SITE_SUFFIX_CORE})\b",
        _multi_space_site_repl,
        space_merged,
    )
    return space_merged, space_split_count


def _apply_context_leetspeak(text: str) -> tuple[str, int]:
    leet_count = 0

    def _replace_token(match: re.Match[str]) -> str:
        nonlocal leet_count
        tok = match.group(0)
        if _is_whitelisted_token(tok) or tok.isalpha() or tok.isdigit():
            return tok

        suffix_match = SITE_SUFFIX_PROTECT_RE.search(tok)
        protected_start = suffix_match.start() if suffix_match else len(tok)

        chars = list(tok)
        for idx in range(1, min(protected_start, len(chars) - 1)):
            ch = chars[idx]
            if ch in LEET_MAP:
                left_is_alpha = chars[idx - 1].isascii() and chars[idx - 1].isalpha()
                right_is_alpha = chars[idx + 1].isascii() and chars[idx + 1].isalpha()
                if left_is_alpha and right_is_alpha:
                    chars[idx] = LEET_MAP[ch]
                    leet_count += 1
        return "".join(chars)

    def _skip_sentinels_and_scores(segment: str) -> str:
        return re.sub(r"[a-z0-9]+", _replace_token, segment)

    parts = re.split(r"(\x01(?:user|url)\x01)", text)
    rebuilt = [
        part if part in (_USER_SENTINEL, _URL_SENTINEL) else _skip_sentinels_and_scores(part)
        for part in parts
    ]
    return "".join(rebuilt), leet_count


def _split_attached_prefixes(text: str) -> tuple[str, int]:
    prefix_splits = 0

    def _split_token(match: re.Match[str]) -> str:
        nonlocal prefix_splits
        tok = match.group(0)
        if _is_whitelisted_token(tok) or len(tok) < 7:
            return tok
        for prefix, expanded in PROMO_PREFIXES:
            if tok.startswith(prefix):
                rem = tok[len(prefix) :]
                if len(rem) >= 5 and _matches_known_site_or_brand(rem, allow_general=False):
                    prefix_splits += 1
                    return " ".join((*expanded, rem))
                if len(rem) >= 6 and _matches_known_site_or_brand(rem, allow_general=True):
                    prefix_splits += 1
                    return " ".join((*expanded, rem))
        return tok

    parts = re.split(r"(\x01(?:user|url)\x01)", text)
    rebuilt = [
        part if part in (_USER_SENTINEL, _URL_SENTINEL) else re.sub(r"[a-z0-9]+", _split_token, part)
        for part in parts
    ]
    return "".join(rebuilt), prefix_splits


_SCORE_SENTINEL_RE = re.compile(r"\x02\d+\x02")


def _stash_scores_and_clean_punct(text: str) -> tuple[str, list[str]]:
    text = html.unescape(text).lower()
    protected_scores: list[str] = []

    def _stash_score(match: re.Match[str]) -> str:
        idx = len(protected_scores)
        protected_scores.append(match.group(0))
        return f" \x02{idx}\x02 "

    text = SCORE_TOKEN_RE.sub(_stash_score, text)
    text = re.sub(r"[^a-z0-9\s\x01\x02\x03]", " ", text)
    return text, protected_scores


def _layer4_cleanup_and_profile(
    text: str,
    protected_scores: list[str],
    profile: str,
) -> str:
    tokens = text.split()
    out_tokens: list[str] = []
    _, lexical_stopwords = _get_sastrawi_tools()

    for tok in tokens:
        if tok == _USER_SENTINEL:
            if profile == "neural":
                out_tokens.append("<user>")
            continue
        if tok == _URL_SENTINEL:
            out_tokens.append("<url>")
            continue
        if _SCORE_SENTINEL_RE.fullmatch(tok):
            idx = int(tok[1:-1])
            if idx < len(protected_scores):
                out_tokens.append(protected_scores[idx])
            continue

        tok = ELONGATION_RE.sub(r"\1", tok)
        tok = DOMAIN_SLANG_MAP.get(tok, tok)

        if profile == "lexical":
            tok = LEXICAL_SLANG_MAP.get(tok, tok)
            if tok in lexical_stopwords and tok not in LEXICAL_KEEP_WORDS:
                continue
            if tok.isalpha() and tok not in LEXICAL_KEEP_WORDS:
                tok = _stem_cached(tok)
                if tok in lexical_stopwords and tok not in LEXICAL_KEEP_WORDS:
                    continue

        if tok:
            out_tokens.append(tok)

    return " ".join(out_tokens)


def normalize_4layer(
    text: str,
    profile: str = "neural",
    return_meta: bool = False,
) -> str | dict[str, Any]:
    """Apply strict 4-layer Unicode-morphology normalization with optional obfuscation meta-features."""
    if profile not in VALID_PROFILES:
        raise ValueError(f"Unsupported profile {profile!r}. Expected one of {sorted(VALID_PROFILES)}.")

    text_str = _coerce_text(text)
    if not text_str.strip():
        empty_meta: dict[str, Any] = {
            "normalized_text": "",
            "zero_width_count": len(ZERO_WIDTH_RE.findall(text_str)),
            "unicode_styled_count": 0,
            "combining_mark_count": 0,
            "homoglyph_count": 0,
            "separator_split_count": 0,
            "space_split_count": 0,
            "camelcase_split_count": 0,
            "leetspeak_count": 0,
            "has_obfuscation": False,
            "obfuscation_types": [],
        }
        return empty_meta if return_meta else ""

    zero_width_count = len(ZERO_WIDTH_RE.findall(text_str))
    text_no_zw = CTRL_CHARS_RE.sub(" ", ZERO_WIDTH_RE.sub("", text_str))

    # Layer 1: Unicode styling, enclosed/small-caps/letterlike mapping, NFKD, Mn removal
    layer1_text, unicode_styled_count, combining_mark_count = _layer1_unicode_and_marks(text_no_zw)

    # Layer 2: Cross-alphabet homoglyphs (Cyrillic & Greek -> ASCII Latin)
    layer2_text, homoglyph_count = _layer2_homoglyphs(layer1_text)

    # Mask URLs and @handles before Layer 3 morphological transforms so they are not split/corrupted.
    masked_text = _mask_urls_and_handles(layer2_text, profile=profile)

    # Layer 3: Separator collapse, CamelCase split, Space-merge, Leetspeak, prefix split
    sep_collapsed, separator_split_count = _collapse_separator_splits(masked_text)

    camel_split_count = 0

    def _camel_repl(_match: re.Match[str]) -> str:
        nonlocal camel_split_count
        camel_split_count += 1
        return f" {_CAMEL_SEP_SENTINEL} "

    camel_split = CAMELCASE_BOUNDARY_RE.sub(_camel_repl, sep_collapsed)
    punct_cleaned, protected_scores = _stash_scores_and_clean_punct(camel_split)
    punct_cleaned = ELONGATION_RE.sub(r"\1", punct_cleaned)
    pre_leet, pre_leet_count = _apply_context_leetspeak(punct_cleaned)
    space_merged, space_split_count = _space_merge_tokens(pre_leet)
    leet_fixed, post_leet_count = _apply_context_leetspeak(space_merged)
    leetspeak_count = pre_leet_count + post_leet_count
    prefix_fixed, prefix_split_count = _split_attached_prefixes(leet_fixed)
    camelcase_split_count = camel_split_count + prefix_split_count

    # Layer 4: Elongation reduction, domain slang, casefolding, punctuation cleanup, profile policy
    normalized_text = _layer4_cleanup_and_profile(
        prefix_fixed,
        protected_scores=protected_scores,
        profile=profile,
    )

    has_unicode_styling = unicode_styled_count > 0
    has_homoglyph = homoglyph_count > 0
    has_combining_marks = combining_mark_count >= 3
    has_separator_split = separator_split_count > 0
    has_space_split = space_split_count > 0
    has_camelcase_merge = camelcase_split_count > 0
    has_leetspeak = leetspeak_count > 0

    obfuscation_types: list[str] = []
    if has_unicode_styling:
        obfuscation_types.append("unicode_styling")
    if has_homoglyph:
        obfuscation_types.append("homoglyph")
    if has_combining_marks:
        obfuscation_types.append("combining_marks")
    if has_separator_split:
        obfuscation_types.append("separator_split")
    if has_space_split:
        obfuscation_types.append("space_split")
    if has_camelcase_merge:
        obfuscation_types.append("camelcase_merge")
    if has_leetspeak:
        obfuscation_types.append("leetspeak")

    has_obfuscation = bool(obfuscation_types)

    if not return_meta:
        return normalized_text

    return {
        "normalized_text": normalized_text,
        "zero_width_count": zero_width_count,
        "unicode_styled_count": unicode_styled_count,
        "combining_mark_count": combining_mark_count,
        "homoglyph_count": homoglyph_count,
        "separator_split_count": separator_split_count,
        "space_split_count": space_split_count,
        "camelcase_split_count": camelcase_split_count,
        "leetspeak_count": leetspeak_count,
        "has_obfuscation": has_obfuscation,
        "obfuscation_types": obfuscation_types,
    }


def _read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")
    csv.field_size_limit(min(sys.maxsize, 10_000_000))
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv_atomic(csv_path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = csv_path.with_name(csv_path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            lineterminator="\n",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, csv_path)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def batch_normalize_csv(
    input_csv: Path | str | None = None,
    output_csv: Path | str = DEFAULT_OUTPUT_CSV,
    summary_json: Path | str | None = DEFAULT_SUMMARY_JSON,
    use_combined: bool = False,
    v1_csv: Path | str = DEFAULT_V1_CSV,
    v2_csv: Path | str = DEFAULT_V2_CSV,
) -> dict[str, Any]:
    """Batch-normalize raw comments CSV into 4-layer normalized output and meta-features."""
    if use_combined:
        combined: list[dict[str, str]] = []
        seen_cids: set[str] = set()
        for batch_name, path in (("v1", Path(v1_csv)), ("v2_extra", Path(v2_csv))):
            for row in _read_csv_rows(path):
                cid = str(row.get("comment_id") or "")
                if cid and cid in seen_cids:
                    continue
                if cid:
                    seen_cids.add(cid)
                combined.append({**row, "source_batch": batch_name})
        raw_rows = combined
        source_desc = f"{v1_csv} + {v2_csv}"
    else:
        src_path = Path(input_csv) if input_csv is not None else DEFAULT_V2_CSV
        raw_rows = _read_csv_rows(src_path)
        source_desc = str(src_path)

    total_rows = len(raw_rows)
    dropped_empty_rows = 0
    processed_rows: list[dict[str, Any]] = []
    obf_type_counts: Counter[str] = Counter()
    obfuscated_rows = 0

    base_fields = list(raw_rows[0].keys()) if raw_rows else ["comment_id", "raw_text"]
    extra_fields = [
        "text_raw_minimal",
        "text_norm_neural",
        "text_norm_lexical",
        "zero_width_count",
        "unicode_styled_count",
        "combining_mark_count",
        "homoglyph_count",
        "separator_split_count",
        "space_split_count",
        "camelcase_split_count",
        "leetspeak_count",
        "has_obfuscation",
        "obfuscation_types",
    ]
    fieldnames = base_fields + [col for col in extra_fields if col not in base_fields]

    for row in raw_rows:
        raw_text = _coerce_text(row.get("raw_text", ""))
        if not raw_text.strip():
            dropped_empty_rows += 1
            continue

        raw_min = normalize_raw_minimal(raw_text)
        neural_meta = normalize_4layer(raw_text, profile="neural", return_meta=True)
        lexical_text = normalize_4layer(raw_text, profile="lexical", return_meta=False)
        assert isinstance(neural_meta, dict)
        assert isinstance(lexical_text, str)

        if neural_meta["has_obfuscation"]:
            obfuscated_rows += 1
            obf_type_counts.update(neural_meta["obfuscation_types"])

        out_row = dict(row)
        out_row.update(
            {
                "text_raw_minimal": raw_min,
                "text_norm_neural": neural_meta["normalized_text"],
                "text_norm_lexical": lexical_text,
                "zero_width_count": neural_meta["zero_width_count"],
                "unicode_styled_count": neural_meta["unicode_styled_count"],
                "combining_mark_count": neural_meta["combining_mark_count"],
                "homoglyph_count": neural_meta["homoglyph_count"],
                "separator_split_count": neural_meta["separator_split_count"],
                "space_split_count": neural_meta["space_split_count"],
                "camelcase_split_count": neural_meta["camelcase_split_count"],
                "leetspeak_count": neural_meta["leetspeak_count"],
                "has_obfuscation": neural_meta["has_obfuscation"],
                "obfuscation_types": "|".join(neural_meta["obfuscation_types"]),
            }
        )
        processed_rows.append(out_row)

    out_path = Path(output_csv)
    _write_csv_atomic(out_path, fieldnames, processed_rows)

    summary = {
        "source": source_desc,
        "output_csv": str(out_path),
        "total_input_rows": total_rows,
        "dropped_empty_rows": dropped_empty_rows,
        "normalized_rows": len(processed_rows),
        "obfuscated_rows": obfuscated_rows,
        "obfuscation_type_counts": dict(sorted(obf_type_counts.items())),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    if summary_json is not None:
        _write_json_atomic(Path(summary_json), summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="4-Layer Unicode-Morphology Normalization Pipeline for Indonesian YouTube comments."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=DEFAULT_V2_CSV,
        help="Input raw comments CSV (default: data/raw/raw_youtube_comments_v2_extra.csv)",
    )
    parser.add_argument(
        "--use-combined",
        action="store_true",
        help="Combine v1 + v2_extra raw comments deduplicated by comment_id.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Output normalized CSV path (default: data/interim/dataset_normalized_4layer.csv)",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=DEFAULT_SUMMARY_JSON,
        help="Output normalization audit summary JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = batch_normalize_csv(
        input_csv=args.input_csv,
        output_csv=args.output_csv,
        summary_json=args.summary_json,
        use_combined=args.use_combined,
    )
    print(
        f"Normalized {summary['normalized_rows']}/{summary['total_input_rows']} rows "
        f"(dropped_empty={summary['dropped_empty_rows']}, "
        f"obfuscated={summary['obfuscated_rows']}) -> {summary['output_csv']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
