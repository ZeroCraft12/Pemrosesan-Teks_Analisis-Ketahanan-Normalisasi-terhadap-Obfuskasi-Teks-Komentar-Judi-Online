import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from tqdm import tqdm
import yt_dlp
from youtube_comment_downloader import SORT_BY_RECENT, YoutubeCommentDownloader


SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"

RAW_COMMENTS_CSV = RAW_DIR / "raw_youtube_comments.csv"
SOURCE_VIDEOS_CSV = RAW_DIR / "source_videos_log.csv"
CHECKPOINT_JSON = RAW_DIR / "scraping_checkpoint.json"
SUMMARY_JSON = METRICS_DIR / "scraping_summary.json"
SUMMARY_XLSX = METRICS_DIR / "scraping_summary_report.xlsx"

RAW_COMMENTS_COLUMNS = [
    "comment_id",
    "video_id",
    "video_url",
    "channel_name",
    "domain_category",
    "author_name",
    "published_time_text",
    "likes_count",
    "is_reply",
    "raw_text",
    "scraped_at",
]

SOURCE_VIDEOS_COLUMNS = [
    "video_id",
    "video_url",
    "video_title",
    "channel_name",
    "domain_category",
    "discovery_source",
    "publish_date",
    "view_count",
    "comments_scraped",
    "estimated_judol_hits",
    "estimated_unicode_obfuscation_hits",
    "scraped_at",
]

SEED_VIDEOS = [
    {"url": "https://youtu.be/3hHWZArseh4?si=jPiV60efyccOeSIz", "domain_category": "Gaming Esports", "channel_hint": "Oura"},
    {"url": "https://youtu.be/y5DaCw0yzgI?si=pI68e51f4m3y0Xza", "domain_category": "Gaming Esports", "channel_hint": "Oura"},
    {"url": "https://youtu.be/13u5NlbCUa4?si=QhZiX8IYk2U9q2pO", "domain_category": "Gaming Esports", "channel_hint": "Oura"},
    {"url": "https://youtu.be/Feh8K8AYT-8?si=rQT6wHmE_BWPKYIj", "domain_category": "Gaming Esports", "channel_hint": "Oura"},
    {"url": "https://youtu.be/gvPc-oXXXOU", "domain_category": "Gaming Esports", "channel_hint": "Oura"},
    {"url": "https://youtu.be/8uHRP57Fd8E", "domain_category": "Gaming Esports", "channel_hint": "Donkey BAR BAR"},
    {"url": "https://youtu.be/WCSW1IzvqIA", "domain_category": "Gaming Esports", "channel_hint": "Donkey BAR BAR"},
    {"url": "https://youtu.be/TTu4yz7tDYY", "domain_category": "Gaming Esports", "channel_hint": "LUKE"},
    {"url": "https://youtu.be/XZsmHiU-v4c", "domain_category": "Gaming Esports", "channel_hint": "Skylar"},
    {"url": "https://youtu.be/IdiDaY7Ty6Y", "domain_category": "Gaming Esports", "channel_hint": "Skylar"},
    {"url": "https://youtu.be/goG0w9UQNkI", "domain_category": "Gaming Esports", "channel_hint": "Skylar"},
    {"url": "https://youtu.be/7j9f6VoiaRU", "domain_category": "Gaming Esports", "channel_hint": "RRQ Skylar"},
    {"url": "https://youtu.be/aeDfVx9TgJQ", "domain_category": "Sepak Bola & Podcast Olahraga", "channel_hint": "Tirta PengPengPeng"},
    {"url": "https://youtu.be/HLoKYOC0PlE", "domain_category": "Sepak Bola & Podcast Olahraga", "channel_hint": "Ruang Bola"},
    {"url": "https://youtu.be/_dmuFhISokI", "domain_category": "Sepak Bola & Podcast Olahraga", "channel_hint": "Gianluigich"},
    {"url": "https://www.youtube.com/live/qlFdJIFXXc8?si=moEaPwgW596Cr05B", "domain_category": "Politik & Debat Live", "channel_hint": "Narasi Newsroom"},
    {"url": "https://youtu.be/sMnU51EBA6Q", "domain_category": "Kuliner & Hiburan Umum", "channel_hint": "Mamank Kuliner"},
]

BUCKET2_QUERIES_WAVE1 = [
    ("highlight liga 1 persib persija terbaru", "Sepak Bola & Podcast Olahraga"),
    ("podcast timnas indonesia coach justin", "Sepak Bola & Podcast Olahraga"),
    ("debat politik tvone narasi terbaru", "Politik & Debat Live"),
    ("mamank kuliner review makanan viral", "Kuliner & Hiburan Umum"),
    ("live mobile legends mpl indonesia", "Gaming Esports"),
    ("game roblox indonesia viral", "Gaming Esports"),
]

BUCKET2_QUERIES_WAVE2 = [
    ("persib bandung highlight liga 1 terbaru", "Sepak Bola & Podcast Olahraga"),
    ("mata najwa narasi debat terbaru", "Politik & Debat Live"),
    ("kuliner viral indonesia review", "Kuliner & Hiburan Umum"),
    ("oura gaming mobile legends terbaru", "Gaming Esports"),
]

FALLBACK_SNOWBALL_SITES = [
    "PULAUWIN",
    "PULAU777",
    "MONA4D",
    "SIAP46",
    "DEWADORA",
    "AERO88",
    "KOISLOT",
]

SNOWBALL_EXCLUDED_TOKENS = frozenset(
    {
        "BERKAH99",
        "SALAT24434",
        "SPORT77",
        "SPORTS77",
        "REZEKI99",
        "AMAL99",
        "SYUKUR99",
        "DAY365",
        "HARI365",
    }
)

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u2060\u00ad]")
REGIONAL_INDICATOR_RUN_RE = re.compile(r"[\U0001F1E6-\U0001F1FF]{3,}")
EXCEL_ILLEGAL_CHARS_RE = re.compile(r"[\x00-\x08\x0b-\x0c\x0e-\x1f]")
PLAIN_HANDLE_RE = re.compile(r"(?<![A-Za-z0-9_.-])@[A-Za-z0-9_.-]+")
SEPARATOR_SPLIT_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z0-9])(?:([/._|])([A-Za-z0-9])){3,}(?![A-Za-z0-9])"
)
SINGLE_SEP_RUN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Za-z0-9][/._|]){3,}[A-Za-z0-9](?![A-Za-z0-9])"
)
TIMESTAMP_LEAD_RE = re.compile(r"^\s*\d{1,2}:\d{2}\s+")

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
    "\ua730": "f",
    "\ua731": "s",
    "\ua7af": "q",
}

NON_NFKD_DIGIT_MAP = {
    **{chr(0x2460 + i): str(i + 1) for i in range(9)},
    "\u24ea": "0",
    "\u24ff": "0",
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
}

HOMOGLYPH_MAP = {
    "\u0430": "a",
    "\u0432": "b",
    "\u0435": "e",
    "\u043a": "k",
    "\u043c": "m",
    "\u043d": "h",
    "\u043e": "o",
    "\u0440": "p",
    "\u0441": "c",
    "\u0442": "t",
    "\u0443": "y",
    "\u0445": "x",
    "\u044f": "r",
    "\u0455": "s",
    "\u0456": "i",
    "\u0458": "j",
    "\u0501": "d",
    "\u050d": "g",
    "\u051b": "q",
    "\u051d": "w",
    "\u0410": "A",
    "\u0412": "B",
    "\u0415": "E",
    "\u041a": "K",
    "\u041c": "M",
    "\u041d": "H",
    "\u041e": "O",
    "\u0420": "P",
    "\u0421": "C",
    "\u0422": "T",
    "\u0423": "Y",
    "\u0425": "X",
    "\u042f": "R",
    "\u0405": "S",
    "\u0406": "I",
    "\u0408": "J",
    "\u03b1": "a",
    "\u03b2": "b",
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
    "\u039c": "M",
    "\u039d": "N",
    "\u039f": "O",
    "\u03a1": "P",
    "\u03a4": "T",
    "\u03a5": "Y",
    "\u03a7": "X",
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
    "maindi",
    "maendi",
    "bareng",
    "punya",
    "sama",
    "bandar",
    "mantapp",
    "mantap",
    "situs",
    "google",
    "daftar",
    "ketik",
    "login",
    "pakai",
    "main",
    "maen",
    "agen",
    "link",
    "cari",
    "coba",
    "pake",
    "join",
    "dari",
    "klik",
    "cek",
    "gas",
    "di",
    "ke",
)

TWO_LETTER_STOPWORDS = frozenset(
    {
        "di",
        "ke",
        "yg",
        "ya",
        "ga",
        "gk",
        "ku",
        "mu",
        "lu",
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
        "om",
        "bu",
        "eh",
        "ok",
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
    }
)

SITE_SUFFIX_RE = re.compile(
    r"(777|888|999|77|88|99|4d|138|303|168|188|288|388|588|688|788|868|988|118|328|898)$"
)
STRONG_SITE_RE = re.compile(
    r"(?<![a-z])([a-z]{3,20}(?:777|888|999|77|88|99|4d|138|303|168|188|288|388|588|688|788|868|988|118|328|898))(?![0-9])"
)
GENERAL_SITE_RE = re.compile(
    r"(?<![a-z])([a-z]{3,16}(?:[1-9][0-9]|[1-9][0-9]{2}))(?![0-9])"
)
FOUR_PLUS_DIGIT_SITE_RE = re.compile(r"^[a-z]+\d{4,}$")
YEAR_RANGE_SET = frozenset(str(y) for y in range(1990, 2030))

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

SNOWBALL_SITE_RE = re.compile(
    r"^[A-Z]{3,12}(?:77|88|99|4D|46|138|303|777|888|168|365|118|328|898|WIN|SLOT|TOTO|HOKI|DORA)$"
)

UNAMBIGUOUS_PHRASES = (
    "slot gacor",
    "slot gachor",
    "situs gacor",
    "situs gachor",
    "situs slot",
    "slot online",
    "maxwin",
    "mekswin",
    "scatter",
    "pragmatic",
    "pg soft",
    "pgsoft",
    "mahjong ways",
    "mahjongways",
    "anti rungkad",
    "rungkad",
    "pola gacor",
    "rtp live",
    "rtp slot",
    "wd lancar",
    "wd cepat",
    "auto wd",
    "auto jp",
    "jp paus",
    "jackpot paus",
    "jepe",
    "jepey",
    "gampang jp",
    "gampang wd",
    "gampang maxwin",
    "bonus new member",
    "link alternatif",
    "togel",
    "bandar togel",
    "bandar slot",
    "agen slot",
    "modal receh",
    "bru dftr",
)

UNAMBIGUOUS_PHRASE_PATTERNS = [
    (phrase, re.compile(rf"\b{re.escape(phrase)}\b"))
    for phrase in UNAMBIGUOUS_PHRASES
]
DEPO_WD_RE = re.compile(r"\b(?:depo|deposit)\b.{0,40}\bwd\b|\bwd\b.{0,40}\b(?:depo|deposit)\b")

ANTI_JUDOL_RE = re.compile(
    r"\b(?:bot judol|spam judol|blokir judol|berantas judol|korban judol|stop judol|anti judol|basmi judol|lawan judol|komen judol|komentar judol)\b"
)

HOMOGLYPH_CUE_WORDS = frozenset(
    {
        "pasti",
        "gacor",
        "gacir",
        "menang",
        "cuan",
        "bonus",
        "auto",
        "gampang",
        "amanah",
        "terpercaya",
        "resmi",
        "jp",
        "wd",
        "wede",
        "depo",
        "slot",
        "togel",
        "bandar",
        "situs",
        "link",
        "daftar",
        "dftr",
        "saldo",
        "maxwin",
        "mekswin",
        "jakpot",
        "rungkad",
        "modal",
        "receh",
        "jackpot",
        "scatter",
        "pola",
        "rtp",
        "cair",
        "spin",
    }
)

OBFUSCATION_CTA_PHRASES = (
    "gampang menang",
    "pasti cuan",
    "gampang cuan",
    "auto cuan",
    "pasti cair",
    "dijamin cair",
    "dijamin wd",
    "dijamin jp",
    "pasti jp",
    "pasti wd",
    "modal receh",
    "cuan terus",
    "link bio",
    "cek bio",
    "cek profil",
    "daftar sekarang",
    "mekswin",
    "jakpot",
    "bru dftr",
    "gacir",
    "wede",
)

OBFUSCATION_CTA_PATTERNS = [
    (phrase, re.compile(rf"\b{re.escape(phrase)}\b"))
    for phrase in OBFUSCATION_CTA_PHRASES
]

PROMO_CONTEXT_TERMS = (
    "situs",
    "web",
    "google",
    "goole",
    "ketik",
    "cari",
    "main di",
    "maen di",
    "bareng",
    "hanya di",
    "modal",
    "depo",
    "wd",
    "wede",
    "cuan",
    "rezeki",
    "hoki",
    "jakpot",
    "jackpot",
    "mekswin",
    "maxwin",
    "gacir",
    "gacor",
    "profit",
    "saldo",
    "dftr",
    "daftar",
    "login",
    "member",
    "bonus",
    "royal",
    "zonk",
    "loyal",
    "share ke",
    "bru dftr",
)

PROMO_CONTEXT_PATTERNS = [
    re.compile(rf"\b{re.escape(term)}\b") for term in PROMO_CONTEXT_TERMS
]

MERGED_KEYWORD_HINTS = frozenset(
    {
        "slot",
        "gacor",
        "gacir",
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
    }
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def configure_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def extract_video_id(url: str) -> str:
    cleaned = str(url or "").strip()
    if VIDEO_ID_RE.match(cleaned):
        return cleaned

    parsed = urlparse(cleaned)
    host = parsed.netloc.lower()
    path_parts = [p for p in parsed.path.split("/") if p]

    candidate = ""
    if "youtu.be" in host and path_parts:
        candidate = path_parts[0]
    elif "youtube.com" in host or "youtube-nocookie.com" in host:
        if parsed.path.startswith("/watch"):
            qs = parse_qs(parsed.query)
            candidate = qs.get("v", [""])[0]
        elif len(path_parts) >= 2 and path_parts[0] in {"live", "shorts", "embed", "v"}:
            candidate = path_parts[1]
        elif path_parts:
            qs = parse_qs(parsed.query)
            candidate = qs.get("v", [""])[0]

    if VIDEO_ID_RE.match(candidate):
        return candidate
    raise ValueError(f"Unable to extract 11-char YouTube video ID from URL: {url!r}")


def canonical_video_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def parse_likes_count(votes: Any) -> int:
    if votes is None:
        return 0
    if isinstance(votes, bool):
        return 0
    if isinstance(votes, (int, float)):
        return max(0, int(votes))

    text = str(votes).replace("\xa0", " ").strip().lower()
    if not text:
        return 0

    suffix_multipliers = [
        ("miliar", 1_000_000_000),
        ("juta", 1_000_000),
        ("ribu", 1_000),
        ("jt", 1_000_000),
        ("rb", 1_000),
        ("m", 1_000_000),
        ("k", 1_000),
        ("b", 1_000_000_000),
    ]
    for suffix, mult in suffix_multipliers:
        if text.endswith(suffix):
            num_part = text[: -len(suffix)].strip().replace(",", ".")
            try:
                return max(0, int(float(num_part) * mult))
            except ValueError:
                return 0

    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", text):
        return int(text.replace(",", "").replace(".", ""))

    cleaned = text.replace(",", "")
    try:
        return max(0, int(float(cleaned)))
    except ValueError:
        digits = re.sub(r"\D+", "", text)
        return int(digits) if digits else 0


def _detect_pre_nfkd_flags(text_no_zw: str) -> tuple[bool, bool, bool]:
    has_unicode_styling = False
    has_homoglyph = False
    combining_on_latin_count = 0

    if REGIONAL_INDICATOR_RUN_RE.search(text_no_zw):
        has_unicode_styling = True

    prev_latin_or_comb = False
    for ch in text_no_zw:
        cp = ord(ch)
        if 0x0300 <= cp <= 0x036F:
            if prev_latin_or_comb:
                combining_on_latin_count += 1
        else:
            prev_latin_or_comb = ch.isascii() and ch.isalpha()

        if not has_homoglyph and (0x0400 <= cp <= 0x04FF or 0x0370 <= cp <= 0x03FF):
            has_homoglyph = True

        if not has_unicode_styling:
            if (
                0x1D400 <= cp <= 0x1D7FF
                or 0x249C <= cp <= 0x24E9
                or 0x1F110 <= cp <= 0x1F189
                or 0xFF01 <= cp <= 0xFF5E
                or ch in SMALL_CAPS_MAP
                or ch in NON_NFKD_DIGIT_MAP
                or ch in LETTERLIKE_MAP
            ):
                has_unicode_styling = True

    has_combining_marks = combining_on_latin_count >= 3
    return has_unicode_styling, has_homoglyph, has_combining_marks


def _map_non_nfkd_and_homoglyphs(text_no_zw: str) -> str:
    def _ri_to_ascii(match: re.Match[str]) -> str:
        return "".join(chr(ord("A") + (ord(ch) - 0x1F1E6)) for ch in match.group(0))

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
    return "".join(HOMOGLYPH_MAP.get(ch, ch) for ch in no_marks)


def _collapse_separator_splits(text: str) -> tuple[str, bool]:
    has_sep_split = False

    def _repl(match: re.Match[str]) -> str:
        nonlocal has_sep_split
        has_sep_split = True
        return re.sub(r"[/._|]", "", match.group(0))

    collapsed = SINGLE_SEP_RUN_RE.sub(_repl, text)
    return collapsed, has_sep_split


def _is_fragment_token(tok: str) -> bool:
    if tok in SITE_WHITELIST:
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

    if single_char_letters >= 2 and len(run) >= 3:
        return True

    if len(run) >= 3:
        last = run[-1]
        has_tail_digits = bool(re.fullmatch(r"[a-z]{1,2}\d{2,4}", last)) or bool(
            re.fullmatch(r"\d{1,3}", last) and re.search(r"[a-z]\d*$", run[-2])
        )
        non_stopword_2char = sum(
            1 for t in run if re.fullmatch(r"[a-z]{2}", t) and t not in TWO_LETTER_STOPWORDS
        )
        if has_tail_digits and (single_char_letters >= 1 or non_stopword_2char >= 1):
            return True
        if single_char_letters >= 1 and (
            SITE_SUFFIX_RE.search(joined)
            or any(kw in joined for kw in MERGED_KEYWORD_HINTS)
        ):
            return True

    if (
        len(run) == 2
        and re.fullmatch(r"[a-z]{1,2}", run[0])
        and run[0] not in TWO_LETTER_STOPWORDS
        and re.fullmatch(r"[a-z]{1,2}\d{2,4}", run[1])
    ):
        return True

    return False


def _matches_known_site_or_brand(token: str, allow_general: bool = True) -> bool:
    if token in SITE_WHITELIST or FOUR_PLUS_DIGIT_SITE_RE.match(token):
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


def _build_space_merged(normal_lower: str) -> tuple[str, bool]:
    bounded = re.sub(r"[!?,;\"'()\[\]{}]+", " \x00 ", normal_lower)
    raw_tokens = bounded.split()
    if not raw_tokens:
        return "", False

    stripped_tokens = [
        "" if t == "\x00" else re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", t)
        for t in raw_tokens
    ]
    merged_out: list[str] = []
    has_space_split = False
    i = 0
    n = len(stripped_tokens)

    while i < n:
        tok = stripped_tokens[i]
        if tok and _is_fragment_token(tok):
            j = i
            while j < n and stripped_tokens[j] and _is_fragment_token(stripped_tokens[j]):
                j += 1
            run = stripped_tokens[i:j]

            while run and run[0] in TWO_LETTER_STOPWORDS and len(run) > 2:
                next_is_single = len(run[1]) == 1 and run[1].isalpha()
                next_non_stop = len(run[1]) == 2 and run[1] not in TWO_LETTER_STOPWORDS
                if next_is_single or next_non_stop:
                    merged_out.append(raw_tokens[i])
                    i += 1
                    run = stripped_tokens[i:j]
                else:
                    break

            if _should_merge_run(run):
                merged_tok = "".join(run)
                if merged_tok not in SITE_WHITELIST:
                    has_space_split = True
                merged_out.append(merged_tok)
                i = j
                continue

            merged_out.append(raw_tokens[i])
            i += 1
        else:
            merged_out.append(raw_tokens[i])
            i += 1

    collapsed_tokens = list(merged_out)
    clean_collapsed = [re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", t) for t in collapsed_tokens]
    final_tokens: list[str] = []
    idx = 0
    m = len(clean_collapsed)

    while idx < m:
        cur = clean_collapsed[idx]
        if idx + 1 < m and cur and clean_collapsed[idx + 1] and "\x00" not in (collapsed_tokens[idx], collapsed_tokens[idx + 1]):
            nxt = clean_collapsed[idx + 1]
            if re.fullmatch(r"[a-z]{3,16}", cur) and cur not in NON_SITE_PREFIX_STEMS:
                if re.fullmatch(r"(?:\d)", nxt):
                    d_end = idx + 1
                    digit_parts: list[str] = []
                    while d_end < m and re.fullmatch(r"\d", clean_collapsed[d_end]):
                        digit_parts.append(clean_collapsed[d_end])
                        d_end += 1
                    digits_joined = "".join(digit_parts)
                    if len(digit_parts) >= 2 and len(digits_joined) in (2, 3):
                        cand = cur + digits_joined
                        if _matches_known_site_or_brand(cand):
                            final_tokens.append(cand)
                            has_space_split = True
                            idx = d_end
                            continue
                elif re.fullmatch(
                    r"(?:777|888|999|4d|138|303|168|188|288|388|588|688|788|868|988|118|328|898)",
                    nxt,
                ):
                    cand = cur + nxt
                    if _matches_known_site_or_brand(cand):
                        final_tokens.append(cand)
                        has_space_split = True
                        idx += 2
                        continue

            if (
                re.fullmatch(r"[a-z]{1,6}", cur)
                and re.fullmatch(r"[a-z]{2,12}\d{0,4}", nxt)
                and cur not in TWO_LETTER_STOPWORDS
                and cur not in {"si", "yang", "dan", "atau", "ini", "itu", "ada", "untuk", "dari"}
                and nxt not in SITE_WHITELIST
                and not nxt.endswith("bet")
            ):
                cand_pair = cur + nxt
                nxt_already_site = len(cur) >= 3 and _matches_known_site_or_brand(
                    nxt, allow_general=True
                )
                if not nxt_already_site and _matches_known_site_or_brand(
                    cand_pair, allow_general=(len(cur) <= 2)
                ):
                    final_tokens.append(cand_pair)
                    has_space_split = True
                    idx += 2
                    continue

        final_tokens.append(collapsed_tokens[idx])
        idx += 1

    space_merged = " ".join(t for t in final_tokens if t != "\x00")

    def _multi_space_site_repl(match: re.Match[str]) -> str:
        nonlocal has_space_split
        stem, digits = match.group(1), match.group(2)
        if stem in NON_SITE_PREFIX_STEMS or (stem + digits) in SITE_WHITELIST:
            return match.group(0)
        has_space_split = True
        return stem + digits

    space_merged = re.sub(
        r"\b([a-z]{3,16})\s{2,}(777|888|999|77|88|99|4d|138|303|168|188|288|388|588|688|788|868|988|118|328|898)\b",
        _multi_space_site_repl,
        space_merged,
    )
    return space_merged, has_space_split


def _apply_context_leetspeak(text: str) -> tuple[str, bool]:
    changed = False

    def _replace_token(match: re.Match[str]) -> str:
        nonlocal changed
        tok = match.group(0)
        if tok in SITE_WHITELIST or tok.isalpha() or tok.isdigit():
            return tok

        suffix_match = SITE_SUFFIX_RE.search(tok)
        protected_start = suffix_match.start() if suffix_match else len(tok)

        chars = list(tok)
        for idx in range(1, min(protected_start, len(chars) - 1)):
            ch = chars[idx]
            if ch in LEET_MAP:
                left_is_alpha = chars[idx - 1].isascii() and chars[idx - 1].isalpha()
                right_is_alpha = chars[idx + 1].isascii() and chars[idx + 1].isalpha()
                if left_is_alpha and right_is_alpha:
                    chars[idx] = LEET_MAP[ch]
                    changed = True
        return "".join(chars)

    result = re.sub(r"[a-z0-9]+", _replace_token, text)
    return result, changed


def _strip_promo_prefixes(site_token_lower: str) -> str:
    suffix_match = SITE_SUFFIX_RE.search(site_token_lower)
    if not suffix_match:
        return site_token_lower.upper()

    stem = site_token_lower[: suffix_match.start()]
    suffix = suffix_match.group(0)

    changed = True
    while changed:
        changed = False
        for prefix in PROMO_PREFIXES:
            if stem.startswith(prefix):
                rem = stem[len(prefix) :]
                min_len = 4 if len(prefix) <= 2 else 3
                if len(rem) >= min_len:
                    stem = rem
                    changed = True
                    break

    return (stem + suffix).upper()


def _is_whitelisted_or_invalid_site(raw_tok: str) -> bool:
    if raw_tok in SITE_WHITELIST:
        return True
    if FOUR_PLUS_DIGIT_SITE_RE.match(raw_tok):
        return True
    stem = re.sub(r"\d+$", "", raw_tok)
    digits = raw_tok[len(stem) :]
    if digits in YEAR_RANGE_SET:
        return True
    if stem in NON_SITE_PREFIX_STEMS and raw_tok not in NON_NUMERIC_BRANDS:
        return True
    return False


def _extract_sites_from_views(views: list[str], allow_general_numeric: bool) -> list[str]:
    sites: list[str] = []
    seen: set[str] = set()

    def _add_site(token_upper: str) -> None:
        if token_upper not in seen:
            seen.add(token_upper)
            sites.append(token_upper)

    for view in views:
        for match in STRONG_SITE_RE.finditer(view):
            raw_tok = match.group(1)
            if _is_whitelisted_or_invalid_site(raw_tok):
                continue
            cleaned_upper = _strip_promo_prefixes(raw_tok)
            if _is_whitelisted_or_invalid_site(cleaned_upper.lower()):
                continue
            _add_site(cleaned_upper)

        for brand in NON_NUMERIC_BRANDS:
            if re.search(rf"(?<![a-z]){re.escape(brand)}", view):
                _add_site(brand.upper())

        for match in COMPOUND_BRAND_RE.finditer(view):
            tok = match.group(1)
            if not _is_whitelisted_or_invalid_site(tok):
                _add_site(tok.upper())

        if allow_general_numeric:
            for match in GENERAL_SITE_RE.finditer(view):
                raw_tok = match.group(1)
                if _is_whitelisted_or_invalid_site(raw_tok):
                    continue
                cleaned_upper = _strip_promo_prefixes(raw_tok)
                if _is_whitelisted_or_invalid_site(cleaned_upper.lower()):
                    continue
                _add_site(cleaned_upper)

    return sites


def analyze_comment_in_memory(raw_text: str) -> dict[str, Any]:
    text_str = raw_text if isinstance(raw_text, str) else str(raw_text or "")
    text_no_zw = ZERO_WIDTH_RE.sub("", text_str)

    has_unicode_styling, has_homoglyph, has_combining_marks = _detect_pre_nfkd_flags(
        text_no_zw
    )

    masked_for_sites = PLAIN_HANDLE_RE.sub(" ", text_no_zw)

    norm_cased = _map_non_nfkd_and_homoglyphs(text_no_zw)
    norm_cased_sites = _map_non_nfkd_and_homoglyphs(masked_for_sites)

    norm_sep_collapsed, has_separator_split = _collapse_separator_splits(norm_cased)
    norm_sep_sites, _ = _collapse_separator_splits(norm_cased_sites)

    has_camelcase_merge = bool(re.search(r"[a-z][A-Z]", norm_sep_collapsed))

    normal_lower = re.sub(r"\s+", " ", norm_sep_collapsed).strip().lower()
    camel_split_lower = re.sub(
        r"\s+", " ", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", norm_sep_collapsed)
    ).strip().lower()
    space_merged_raw, has_space_split = _build_space_merged(normal_lower)

    sites_normal_lower = re.sub(r"\s+", " ", norm_sep_sites).strip().lower()
    sites_camel_lower = re.sub(
        r"\s+", " ", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", norm_sep_sites)
    ).strip().lower()
    sites_space_merged, _ = _build_space_merged(sites_normal_lower)

    norm_leet, leet_1 = _apply_context_leetspeak(normal_lower)
    camel_leet, leet_2 = _apply_context_leetspeak(camel_split_lower)
    merged_leet, leet_3 = _apply_context_leetspeak(space_merged_raw)
    has_leetspeak = leet_1 or leet_2 or leet_3

    sites_norm_leet, _ = _apply_context_leetspeak(sites_normal_lower)
    sites_camel_leet, _ = _apply_context_leetspeak(sites_camel_lower)
    sites_merged_leet, _ = _apply_context_leetspeak(sites_space_merged)

    views = [norm_leet, camel_leet, merged_leet]
    site_views = [sites_norm_leet, sites_camel_leet, sites_merged_leet]

    has_promo_context = bool(TIMESTAMP_LEAD_RE.search(text_no_zw)) or any(
        pat.search(v) for pat in PROMO_CONTEXT_PATTERNS for v in views
    )
    allow_general_numeric = bool(
        has_unicode_styling
        or has_homoglyph
        or has_combining_marks
        or has_separator_split
        or has_space_split
        or has_promo_context
    )
    matched_sites = _extract_sites_from_views(site_views, allow_general_numeric=allow_general_numeric)

    matched_phrases: list[str] = []
    seen_phrases: set[str] = set()
    for phrase, pat in UNAMBIGUOUS_PHRASE_PATTERNS:
        if any(pat.search(v) for v in views):
            if phrase not in seen_phrases:
                seen_phrases.add(phrase)
                matched_phrases.append(phrase)
    if any(DEPO_WD_RE.search(v) for v in views):
        matched_phrases.append("depo..wd")

    matched_ctas: list[str] = []
    for phrase, pat in OBFUSCATION_CTA_PATTERNS:
        if any(pat.search(v) for v in views):
            matched_ctas.append(phrase)

    has_obfuscation = (
        has_unicode_styling
        or has_homoglyph
        or has_combining_marks
        or has_separator_split
        or has_space_split
        or has_camelcase_merge
        or has_leetspeak
    )

    is_anti_judol = any(ANTI_JUDOL_RE.search(v) for v in views)
    homoglyph_cue_hit = False
    if has_homoglyph:
        tokens_norm = set(re.findall(r"[a-z0-9]+", norm_leet))
        tokens_merged = set(re.findall(r"[a-z0-9]+", merged_leet))
        if (tokens_norm | tokens_merged) & HOMOGLYPH_CUE_WORDS:
            homoglyph_cue_hit = True

    cta_combo_hit = bool(has_obfuscation and matched_ctas)
    strong_signal = bool(matched_sites or matched_phrases or homoglyph_cue_hit or cta_combo_hit)

    if is_anti_judol and not (matched_sites or matched_phrases or cta_combo_hit):
        is_judol_candidate = False
    else:
        is_judol_candidate = strong_signal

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

    is_obfuscated_judol = bool(is_judol_candidate and has_obfuscation)

    return {
        "is_judol_candidate": is_judol_candidate,
        "has_unicode_styling": has_unicode_styling,
        "has_homoglyph": has_homoglyph,
        "has_combining_marks": has_combining_marks,
        "has_separator_split": has_separator_split,
        "has_space_split": has_space_split,
        "has_camelcase_merge": has_camelcase_merge,
        "has_leetspeak": has_leetspeak,
        "has_obfuscation": has_obfuscation,
        "is_obfuscated_judol": is_obfuscated_judol,
        "obfuscation_types": obfuscation_types,
        "matched_sites": matched_sites,
        "matched_phrases": matched_phrases,
        "normalized_text": norm_leet,
        "normalized_space_merged": merged_leet,
    }


def load_seen_comment_ids(csv_path: Path) -> set[str]:
    seen: set[str] = set()
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return seen
    csv.field_size_limit(min(sys.maxsize, 10_000_000))
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = row.get("comment_id", "")
            if cid:
                seen.add(cid)
    return seen


def append_comments_to_csv(
    csv_path: Path,
    rows: list[dict[str, Any]],
    seen_comment_ids: set[str],
) -> list[dict[str, Any]]:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_rows: list[dict[str, Any]] = []
    for row in rows:
        cid = str(row.get("comment_id") or "")
        if not cid or cid in seen_comment_ids:
            continue
        seen_comment_ids.add(cid)
        new_rows.append(row)

    if not new_rows:
        return []

    file_exists_nonempty = csv_path.exists() and csv_path.stat().st_size > 0
    with csv_path.open("a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=RAW_COMMENTS_COLUMNS,
            lineterminator="\n",
            extrasaction="ignore",
        )
        if not file_exists_nonempty:
            writer.writeheader()
        writer.writerows(new_rows)
        f.flush()
    return new_rows


def append_video_log_to_csv(csv_path: Path, row: dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists_nonempty = csv_path.exists() and csv_path.stat().st_size > 0
    with csv_path.open("a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=SOURCE_VIDEOS_COLUMNS,
            lineterminator="\n",
            extrasaction="ignore",
        )
        if not file_exists_nonempty:
            writer.writeheader()
        writer.writerow(row)
        f.flush()


def save_checkpoint_atomic(checkpoint_path: Path, state: dict[str, Any]) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
    payload = dict(state)
    payload["last_updated_at"] = utc_now_iso()
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, checkpoint_path)


def load_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    default_state: dict[str, Any] = {
        "phase": "phase_1_seeds",
        "completed_video_ids": [],
        "skipped_or_failed_videos": {},
        "seed_channel_urls": [],
        "seed_channel_domains": {},
        "total_unique_comments": 0,
        "total_estimated_judol_hits": 0,
        "total_estimated_obfuscation_hits": 0,
        "discovered_site_counts": {},
        "last_updated_at": "",
    }
    if not checkpoint_path.exists() or checkpoint_path.stat().st_size == 0:
        return default_state
    with checkpoint_path.open("r", encoding="utf-8") as f:
        loaded = json.load(f)
    for key, val in default_state.items():
        loaded.setdefault(key, val)
    return loaded


def _build_ydl_options(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "ignoreerrors": True,
        "socket_timeout": 30,
    }
    if extra:
        opts.update(extra)
    return opts


def fetch_video_metadata(video_url: str) -> dict[str, Any] | None:
    opts = _build_ydl_options()
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(video_url, download=False)
    if not info or not isinstance(info, dict):
        return None
    raw_date = str(info.get("upload_date") or "")
    if len(raw_date) == 8 and raw_date.isdigit():
        publish_date = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:]}"
    else:
        publish_date = raw_date
    live_status = str(info.get("live_status") or "")
    return {
        "video_title": str(info.get("title") or ""),
        "channel_name": str(info.get("channel") or info.get("uploader") or ""),
        "channel_url": str(info.get("channel_url") or info.get("uploader_url") or ""),
        "publish_date": publish_date,
        "view_count": int(info.get("view_count") or 0),
        "comment_count": info.get("comment_count"),
        "duration": info.get("duration"),
        "is_upcoming": bool(info.get("is_upcoming") or live_status == "is_upcoming"),
    }


def _create_timeout_downloader() -> YoutubeCommentDownloader:
    downloader = YoutubeCommentDownloader()
    if hasattr(downloader, "session") and hasattr(downloader.session, "request"):
        original_request = downloader.session.request

        def _request_with_timeout(method: str, url: str, **kwargs: Any) -> Any:
            kwargs.setdefault("timeout", (10, 30))
            return original_request(method, url, **kwargs)

        downloader.session.request = _request_with_timeout
    return downloader


def _normalize_comment_dict(
    video_id: str,
    video_url: str,
    channel_name: str,
    domain_category: str,
    scraped_at: str,
    comment_id: str,
    author_name: str,
    published_time_text: str,
    likes_count: int,
    is_reply: bool,
    raw_text: str,
) -> dict[str, Any]:
    cid = comment_id.strip()
    if not cid:
        digest = hashlib.sha1(
            f"{video_id}|{author_name}|{published_time_text}|{raw_text}".encode("utf-8")
        ).hexdigest()[:24]
        cid = f"gen_{video_id}_{digest}"
    return {
        "comment_id": cid,
        "video_id": video_id,
        "video_url": video_url,
        "channel_name": channel_name,
        "domain_category": domain_category,
        "author_name": author_name,
        "published_time_text": published_time_text,
        "likes_count": likes_count,
        "is_reply": is_reply,
        "raw_text": raw_text,
        "scraped_at": scraped_at,
    }


def _fetch_comments_primary(
    video_id: str,
    video_url: str,
    channel_name: str,
    domain_category: str,
    max_comments: int,
) -> list[dict[str, Any]]:
    backoffs = [3, 6, 12]
    last_exc: Exception | None = None
    collected: dict[str, dict[str, Any]] = {}

    for attempt in range(len(backoffs) + 1):
        try:
            downloader = _create_timeout_downloader()
            gen = downloader.get_comments(video_id, sort_by=SORT_BY_RECENT)
            scraped_at = utc_now_iso()
            for item in islice(gen, max_comments):
                cid = str(item.get("cid") or "")
                raw_text_val = item.get("text")
                raw_text = raw_text_val if isinstance(raw_text_val, str) else str(raw_text_val or "")
                row = _normalize_comment_dict(
                    video_id=video_id,
                    video_url=video_url,
                    channel_name=channel_name,
                    domain_category=domain_category,
                    scraped_at=scraped_at,
                    comment_id=cid,
                    author_name=str(item.get("author") or ""),
                    published_time_text=str(item.get("time") or ""),
                    likes_count=parse_likes_count(item.get("votes")),
                    is_reply=bool(item.get("reply", "." in cid)),
                    raw_text=raw_text,
                )
                collected[row["comment_id"]] = row
                if len(collected) >= max_comments:
                    break
            return list(collected.values())
        except Exception as exc:
            last_exc = exc
            if attempt < len(backoffs):
                delay = backoffs[attempt]
                print(
                    f"[retry] primary fetcher failed for {video_id} "
                    f"(attempt {attempt + 1}/4): {exc}; sleeping {delay}s"
                )
                time.sleep(delay)

    if last_exc is not None:
        raise last_exc
    return list(collected.values())


def _fetch_comments_ytdlp_fallback(
    video_id: str,
    video_url: str,
    channel_name: str,
    domain_category: str,
    max_comments: int,
) -> list[dict[str, Any]]:
    opts = _build_ydl_options(
        {
            "getcomments": True,
            "extractor_args": {
                "youtube": {
                    "comment_sort": ["new"],
                    "max_comments": [str(max_comments), "all", "all", "all"],
                }
            },
        }
    )
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(video_url, download=False)
    if not info or not isinstance(info, dict):
        return []
    comments = info.get("comments") or []
    scraped_at = utc_now_iso()
    rows: list[dict[str, Any]] = []
    for item in comments[:max_comments]:
        cid = str(item.get("id") or "")
        raw_text_val = item.get("text")
        raw_text = raw_text_val if isinstance(raw_text_val, str) else str(raw_text_val or "")
        parent = item.get("parent")
        rows.append(
            _normalize_comment_dict(
                video_id=video_id,
                video_url=video_url,
                channel_name=channel_name,
                domain_category=domain_category,
                scraped_at=scraped_at,
                comment_id=cid,
                author_name=str(item.get("author") or ""),
                published_time_text=str(item.get("_time_text") or item.get("time_text") or ""),
                likes_count=parse_likes_count(item.get("like_count")),
                is_reply=bool(parent and parent != "root"),
                raw_text=raw_text,
            )
        )
    return rows


def fetch_video_comments(
    video_id: str,
    video_url: str,
    channel_name: str,
    domain_category: str,
    max_comments: int,
    expected_comment_count: int | None,
) -> tuple[list[dict[str, Any]], str | None]:
    primary_failed = False
    rows: list[dict[str, Any]] = []
    try:
        rows = _fetch_comments_primary(
            video_id=video_id,
            video_url=video_url,
            channel_name=channel_name,
            domain_category=domain_category,
            max_comments=max_comments,
        )
    except Exception as exc:
        primary_failed = True
        print(f"[fallback] primary failed for {video_id}: {exc}; trying yt-dlp fallback")

    should_fallback = primary_failed or (
        len(rows) == 0 and expected_comment_count is not None and expected_comment_count > 0
    )
    if should_fallback:
        try:
            fallback_rows = _fetch_comments_ytdlp_fallback(
                video_id=video_id,
                video_url=video_url,
                channel_name=channel_name,
                domain_category=domain_category,
                max_comments=max_comments,
            )
            if fallback_rows or primary_failed:
                return fallback_rows, None
        except Exception as exc:
            if primary_failed:
                return [], f"primary_and_fallback_failed: {exc}"
            print(f"[warn] yt-dlp fallback failed for {video_id}: {exc}")

    return rows, None


def _extract_flat_entries(target: str, playlist_end: int) -> list[dict[str, str]]:
    opts = _build_ydl_options(
        {
            "extract_flat": "in_playlist",
            "playlistend": playlist_end,
        }
    )
    entries: list[dict[str, str]] = []
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(target, download=False)
        if not info or not isinstance(info, dict):
            return entries
        for entry in info.get("entries") or []:
            if not isinstance(entry, dict):
                continue
            vid = str(entry.get("id") or "")
            url = str(entry.get("url") or entry.get("webpage_url") or "")
            if "/shorts/" in url.lower():
                continue
            if not VIDEO_ID_RE.match(vid) and url:
                try:
                    vid = extract_video_id(url)
                except ValueError:
                    continue
            if VIDEO_ID_RE.match(vid):
                entries.append(
                    {
                        "video_id": vid,
                        "video_url": canonical_video_url(vid),
                        "title": str(entry.get("title") or ""),
                        "channel": str(entry.get("channel") or entry.get("uploader") or ""),
                    }
                )
    except Exception as exc:
        print(f"[warn] discovery failed for {target}: {exc}")
    return entries


def _assign_snowball_domain(title: str, channel: str) -> str:
    combined = f"{title} {channel}".lower()
    if any(
        kw in combined
        for kw in (
            "mlbb",
            "mobile legends",
            "mpl",
            "esports",
            "roblox",
            "free fire",
            "pubg",
            "valorant",
            "gaming",
            "game",
            "oura",
            "donkey",
            "skylar",
            "rrq",
            "evos",
            "onic",
        )
    ):
        return "Gaming Esports"
    if any(
        kw in combined
        for kw in (
            "bola",
            "liga",
            "timnas",
            "persib",
            "persija",
            "persebaya",
            "arema",
            "coach",
            "justin",
            "futsal",
            "olahraga",
            "afc",
            "fifa",
            "piala",
        )
    ):
        return "Sepak Bola & Podcast Olahraga"
    if any(
        kw in combined
        for kw in (
            "politik",
            "debat",
            "dpr",
            "presiden",
            "menteri",
            "pilkada",
            "pemilu",
            "korupsi",
            "berita",
            "news",
            "narasi",
            "kpk",
            "hukum",
        )
    ):
        return "Politik & Debat Live"
    if any(
        kw in combined
        for kw in (
            "kuliner",
            "makan",
            "mukbang",
            "review",
            "masak",
            "warung",
            "bakso",
            "mie",
            "sate",
            "hiburan",
            "vlog",
        )
    ):
        return "Kuliner & Hiburan Umum"
    return "Umum / Snowball"


def _select_snowball_tokens(site_counts: dict[str, int], limit: int = 7) -> list[str]:
    candidates = [
        (site, cnt)
        for site, cnt in site_counts.items()
        if (SNOWBALL_SITE_RE.match(site) or site.lower() in NON_NUMERIC_BRANDS)
        and site.lower() not in SITE_WHITELIST
        and site.upper() not in SNOWBALL_EXCLUDED_TOKENS
    ]
    candidates.sort(key=lambda pair: (-pair[1], pair[0]))
    tokens = [site for site, _ in candidates[:limit]]
    return tokens if tokens else list(FALLBACK_SNOWBALL_SITES)


def _round_robin_flatten(lists: list[list[dict[str, str]]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    max_len = max((len(lst) for lst in lists), default=0)
    for idx in range(max_len):
        for lst in lists:
            if idx < len(lst):
                out.append(lst[idx])
    return out


def _build_wave_candidates(
    seed_channel_domains: dict[str, str],
    queries: list[tuple[str, str]],
    snowball_sites: list[str],
    playlist_end: int,
    already_seen_ids: set[str],
) -> list[dict[str, str]]:
    per_channel_lists: list[list[dict[str, str]]] = []
    channel_items = list(reversed(list(seed_channel_domains.items())))
    for channel_url, domain in channel_items:
        base = channel_url.rstrip("/")
        chan_cands: list[dict[str, str]] = []
        for tab in ("/videos", "/streams"):
            for item in _extract_flat_entries(base + tab, playlist_end=playlist_end):
                chan_cands.append(
                    {
                        "video_id": item["video_id"],
                        "video_url": item["video_url"],
                        "domain_category": domain,
                        "discovery_source": "auto_expansion",
                        "bucket": "seed_channel",
                        "channel_hint": item.get("channel", ""),
                    }
                )
        per_channel_lists.append(chan_cands)
    bucket1 = _round_robin_flatten(per_channel_lists)

    per_query_lists: list[list[dict[str, str]]] = []
    for query, domain in queries:
        q_cands: list[dict[str, str]] = []
        for item in _extract_flat_entries(f"ytsearch15:{query}", playlist_end=15):
            q_cands.append(
                {
                    "video_id": item["video_id"],
                    "video_url": item["video_url"],
                    "domain_category": domain,
                    "discovery_source": "auto_expansion",
                    "bucket": "topic_search",
                    "channel_hint": item.get("channel", ""),
                }
            )
        per_query_lists.append(q_cands)
    bucket2 = _round_robin_flatten(per_query_lists)

    per_site_lists: list[list[dict[str, str]]] = []
    for site in snowball_sites:
        s_cands: list[dict[str, str]] = []
        for item in _extract_flat_entries(f"ytsearch10:{site}", playlist_end=10):
            domain = _assign_snowball_domain(item.get("title", ""), item.get("channel", ""))
            s_cands.append(
                {
                    "video_id": item["video_id"],
                    "video_url": item["video_url"],
                    "domain_category": domain,
                    "discovery_source": "auto_expansion",
                    "bucket": "snowball",
                    "channel_hint": item.get("channel", ""),
                }
            )
        per_site_lists.append(s_cands)
    bucket3 = _round_robin_flatten(per_site_lists)

    interleaved: list[dict[str, str]] = []
    queued_ids = set(already_seen_ids)
    for cand in _round_robin_flatten([bucket1, bucket2, bucket3]):
        vid = cand["video_id"]
        if vid not in queued_ids:
            queued_ids.add(vid)
            interleaved.append(cand)
    return interleaved


def _rehydrate_state(
    comments_csv: Path,
    videos_csv: Path,
    checkpoint_path: Path,
) -> tuple[set[str], dict[str, Any]]:
    seen_comment_ids: set[str] = set()
    state = load_checkpoint(checkpoint_path)

    completed_from_log: list[str] = []
    seen_log_vids: set[str] = set()
    if videos_csv.exists() and videos_csv.stat().st_size > 0:
        with videos_csv.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                vid = row.get("video_id", "")
                if vid and vid not in seen_log_vids:
                    seen_log_vids.add(vid)
                    completed_from_log.append(vid)

    if completed_from_log:
        state["completed_video_ids"] = completed_from_log

    if comments_csv.exists() and comments_csv.stat().st_size > 0:
        site_counter: Counter[str] = Counter()
        total_judol = 0
        total_obf = 0
        csv.field_size_limit(min(sys.maxsize, 10_000_000))
        with comments_csv.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cid = row.get("comment_id", "")
                if cid:
                    seen_comment_ids.add(cid)
                analysis = analyze_comment_in_memory(row.get("raw_text", ""))
                if analysis["is_judol_candidate"]:
                    total_judol += 1
                    site_counter.update(analysis["matched_sites"])
                    if analysis["has_obfuscation"]:
                        total_obf += 1

        state["total_unique_comments"] = len(seen_comment_ids)
        state["total_estimated_judol_hits"] = total_judol
        state["total_estimated_obfuscation_hits"] = total_obf
        state["discovered_site_counts"] = dict(site_counter)

    return seen_comment_ids, state


def _ensure_seed_channel_domains(state: dict[str, Any]) -> None:
    if len(state.get("seed_channel_domains", {})) >= 10:
        return
    for seed_info in SEED_VIDEOS:
        vid = extract_video_id(seed_info["url"])
        vurl = canonical_video_url(vid)
        meta = fetch_video_metadata(vurl)
        if meta and meta.get("channel_url"):
            ch_url = meta["channel_url"]
            if ch_url not in state["seed_channel_urls"]:
                state["seed_channel_urls"].append(ch_url)
            state["seed_channel_domains"][ch_url] = seed_info["domain_category"]


def _scrape_and_record_video(
    video_id: str,
    video_url: str,
    domain_category: str,
    discovery_source: str,
    channel_hint: str,
    max_comments_per_video: int,
    seen_comment_ids: set[str],
    state: dict[str, Any],
    comments_csv: Path,
    videos_csv: Path,
    checkpoint_path: Path,
    filter_shorts_and_empty: bool,
    min_comments_phase2: int = 100,
    bucket: str = "",
) -> bool:
    meta = fetch_video_metadata(video_url)
    if meta is None:
        if filter_shorts_and_empty:
            state["skipped_or_failed_videos"][video_id] = {
                "video_url": video_url,
                "reason": "unavailable_or_no_metadata",
                "discovery_source": discovery_source,
                "domain_category": domain_category,
                "timestamp": utc_now_iso(),
            }
            save_checkpoint_atomic(checkpoint_path, state)
            return False
        meta = {
            "video_title": "",
            "channel_name": channel_hint,
            "channel_url": "",
            "publish_date": "",
            "view_count": 0,
            "comment_count": None,
            "duration": None,
            "is_upcoming": False,
        }

    duration = meta.get("duration")
    comment_count = meta.get("comment_count")
    view_count = int(meta.get("view_count") or 0)

    if filter_shorts_and_empty:
        skip_reason = ""
        if meta.get("is_upcoming"):
            skip_reason = "upcoming_stream"
        elif duration is not None and duration < 60:
            skip_reason = f"short_duration_{duration}s"
        elif comment_count == 0:
            skip_reason = "comment_count_zero"
        elif bucket == "snowball" and view_count < 10000:
            skip_reason = f"snowball_low_views_{view_count}"
        elif bucket == "snowball" and comment_count is not None and comment_count < max(100, min_comments_phase2):
            skip_reason = f"snowball_low_comments_{comment_count}"
        elif comment_count is not None and comment_count < min_comments_phase2:
            skip_reason = f"low_comment_count_{comment_count}"
        elif comment_count is None and view_count < 50000:
            skip_reason = f"unknown_comments_low_views_{view_count}"

        if skip_reason:
            state["skipped_or_failed_videos"][video_id] = {
                "video_url": video_url,
                "reason": skip_reason,
                "discovery_source": discovery_source,
                "domain_category": domain_category,
                "timestamp": utc_now_iso(),
            }
            save_checkpoint_atomic(checkpoint_path, state)
            return False

    channel_name = meta.get("channel_name") or channel_hint
    channel_url = meta.get("channel_url") or ""
    if discovery_source == "seed" and channel_url:
        if channel_url not in state["seed_channel_urls"]:
            state["seed_channel_urls"].append(channel_url)
        state["seed_channel_domains"][channel_url] = domain_category

    fetched_rows, err = fetch_video_comments(
        video_id=video_id,
        video_url=video_url,
        channel_name=channel_name,
        domain_category=domain_category,
        max_comments=max_comments_per_video,
        expected_comment_count=comment_count,
    )
    if err is not None:
        state["skipped_or_failed_videos"][video_id] = {
            "video_url": video_url,
            "reason": err,
            "discovery_source": discovery_source,
            "domain_category": domain_category,
            "timestamp": utc_now_iso(),
        }
        save_checkpoint_atomic(checkpoint_path, state)
        return False

    written_rows = append_comments_to_csv(comments_csv, fetched_rows, seen_comment_ids)
    judol_hits = 0
    obf_hits = 0
    site_counts = state["discovered_site_counts"]

    for row in written_rows:
        analysis = analyze_comment_in_memory(row["raw_text"])
        if analysis["is_judol_candidate"]:
            judol_hits += 1
            for site in analysis["matched_sites"]:
                site_counts[site] = int(site_counts.get(site, 0)) + 1
            if analysis["has_obfuscation"]:
                obf_hits += 1

    video_log_row = {
        "video_id": video_id,
        "video_url": video_url,
        "video_title": meta.get("video_title", ""),
        "channel_name": channel_name,
        "domain_category": domain_category,
        "discovery_source": discovery_source,
        "publish_date": meta.get("publish_date", ""),
        "view_count": view_count,
        "comments_scraped": len(written_rows),
        "estimated_judol_hits": judol_hits,
        "estimated_unicode_obfuscation_hits": obf_hits,
        "scraped_at": utc_now_iso(),
    }
    append_video_log_to_csv(videos_csv, video_log_row)

    if video_id not in state["completed_video_ids"]:
        state["completed_video_ids"].append(video_id)
    state["total_unique_comments"] = len(seen_comment_ids)
    state["total_estimated_judol_hits"] = int(state["total_estimated_judol_hits"]) + judol_hits
    state["total_estimated_obfuscation_hits"] = (
        int(state["total_estimated_obfuscation_hits"]) + obf_hits
    )
    save_checkpoint_atomic(checkpoint_path, state)

    print(
        f"[video {len(state['completed_video_ids'])}] {video_id} ({discovery_source} | {domain_category}) "
        f"+{len(written_rows)} comments (total={state['total_unique_comments']}, "
        f"judol+={judol_hits}, total_judol={state['total_estimated_judol_hits']}, obf+={obf_hits})"
    )
    return True


def _quota_reached(
    state: dict[str, Any],
    target_comments: int,
    target_judol: int,
    max_videos: int,
) -> bool:
    comments_ok = int(state["total_unique_comments"]) >= target_comments
    judol_ok = int(state["total_estimated_judol_hits"]) >= target_judol
    cap_hit = len(state["completed_video_ids"]) >= max_videos
    return (comments_ok and judol_ok) or cap_hit


def _select_unique_obfuscated_samples(
    candidates: list[dict[str, Any]],
    limit: int = 10,
) -> list[dict[str, Any]]:
    ranked = sorted(
        candidates,
        key=lambda item: (-len(item["obfuscation_types"]), -len(item["matched_sites"]), item["comment_id"]),
    )
    selected: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    seen_type_site_keys: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()

    for item in ranked:
        if item["raw_text"] in seen_texts:
            continue
        key = (tuple(item["obfuscation_types"]), tuple(item["matched_sites"]))
        if key not in seen_type_site_keys:
            seen_type_site_keys.add(key)
            seen_texts.add(item["raw_text"])
            selected.append(item)
            if len(selected) >= limit:
                return selected

    for item in ranked:
        if item["raw_text"] in seen_texts:
            continue
        seen_texts.add(item["raw_text"])
        selected.append(item)
        if len(selected) >= limit:
            break

    return selected


def _sanitize_excel_value(val: Any) -> Any:
    if isinstance(val, str):
        return EXCEL_ILLEGAL_CHARS_RE.sub("", val)
    return val


def _write_styled_workbook(
    summary: dict[str, Any],
    videos_rows: list[dict[str, Any]],
    xlsx_path: Path,
) -> None:
    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()

    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    sub_fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    section_font = Font(name="Calibri", size=11, bold=True, color="1F4E78")
    body_font = Font(name="Calibri", size=10)
    thin_side = Side(style="thin", color="D0D7DE")
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    def _style_table(
        ws: Any,
        start_row: int,
        headers: list[str],
        rows: list[list[Any]],
        wrap_cols: set[int] | None = None,
    ) -> int:
        wrap_cols = wrap_cols or set()
        for col_idx, h in enumerate(headers, start=1):
            cell = ws.cell(row=start_row, column=col_idx, value=h)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = cell_border

        curr = start_row + 1
        for r in rows:
            for col_idx, val in enumerate(r, start=1):
                cell = ws.cell(row=curr, column=col_idx, value=_sanitize_excel_value(val))
                cell.font = body_font
                cell.border = cell_border
                if col_idx in wrap_cols:
                    cell.alignment = Alignment(vertical="top", wrap_text=True)
                elif isinstance(val, int):
                    cell.number_format = "#,##0"
                    cell.alignment = Alignment(horizontal="right", vertical="top")
                elif isinstance(val, float):
                    cell.number_format = "0.00"
                    cell.alignment = Alignment(horizontal="right", vertical="top")
                else:
                    cell.alignment = Alignment(vertical="top")
            curr += 1
        return curr

    def _autosize(ws: Any, max_width: int = 55) -> None:
        for col in ws.columns:
            col_idx = col[0].column
            max_len = 0
            for cell in col:
                val = str(cell.value or "")
                first_line = val.splitlines()[0] if val else ""
                max_len = max(max_len, len(first_line))
            ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 4, 12), max_width)

    ws_summary = wb.active
    ws_summary.title = "Summary"
    kpi_rows = [
        ["Random Seed", summary["seed"]],
        ["Append-Only Raw Data", str(summary["append_only_raw_data"])],
        ["Generated At (UTC)", summary["generated_at"]],
        ["Total Videos Scraped", summary["total_videos_scraped"]],
        ["Seed Videos Scraped", summary["seed_videos_count"]],
        ["Auto-Expansion Videos Scraped", summary["auto_expansion_videos_count"]],
        ["Skipped or Failed Videos", summary["skipped_or_failed_videos_count"]],
        ["Total Unique Comments (comment_id)", summary["total_unique_comments"]],
        ["Unique Raw Texts", summary["unique_raw_text_count"]],
        ["Preserved Duplicate-Text Rows", summary["preserved_duplicate_text_count"]],
        ["Estimated Judol Candidates", summary["estimated_judol_hits"]],
        ["Estimated Judol Rate (%)", summary["estimated_judol_pct"]],
        ["Estimated Obfuscated Judol Hits", summary["estimated_unicode_obfuscation_hits"]],
        ["Estimated Obfuscation Rate (%)", summary["obfuscation_pct"]],
    ]
    next_row = _style_table(ws_summary, 1, ["Metric", "Value"], kpi_rows)
    next_row += 1

    ws_summary.cell(row=next_row, column=1, value="Discovery Source Breakdown").font = section_font
    ws_summary.cell(row=next_row, column=1).fill = sub_fill
    next_row += 1
    ds_rows = [
        [src, d["videos"], d["comments"], d["judol_hits"], d["obfuscation_hits"]]
        for src, d in summary["discovery_source_breakdown"].items()
    ]
    next_row = _style_table(
        ws_summary,
        next_row,
        ["Discovery Source", "Videos", "Comments", "Estimated Judol Hits", "Obfuscation Hits"],
        ds_rows,
    )
    next_row += 1

    ws_summary.cell(row=next_row, column=1, value="Domain Category Breakdown").font = section_font
    ws_summary.cell(row=next_row, column=1).fill = sub_fill
    next_row += 1
    dom_rows = [
        [dom, d["videos"], d["comments"], d["judol_hits"], d["obfuscation_hits"]]
        for dom, d in summary["domain_breakdown"].items()
    ]
    next_row = _style_table(
        ws_summary,
        next_row,
        ["Domain Category", "Videos", "Comments", "Estimated Judol Hits", "Obfuscation Hits"],
        dom_rows,
    )
    next_row += 1

    ws_summary.cell(row=next_row, column=1, value="Top Discovered Site Names").font = section_font
    ws_summary.cell(row=next_row, column=1).fill = sub_fill
    next_row += 1
    site_rows = [[item["site"], item["count"]] for item in summary["top_discovered_sites"]]
    _style_table(ws_summary, next_row, ["Site Name", "Hits"], site_rows)
    ws_summary.freeze_panes = "A2"
    _autosize(ws_summary)

    ws_videos = wb.create_sheet("Source_Videos")
    video_table_rows = [
        [
            r.get("video_id", ""),
            r.get("video_url", ""),
            r.get("video_title", ""),
            r.get("channel_name", ""),
            r.get("domain_category", ""),
            r.get("discovery_source", ""),
            r.get("publish_date", ""),
            int(r.get("view_count") or 0),
            int(r.get("comments_scraped") or 0),
            int(r.get("estimated_judol_hits") or 0),
            int(r.get("estimated_unicode_obfuscation_hits") or 0),
            r.get("scraped_at", ""),
        ]
        for r in videos_rows
    ]
    _style_table(ws_videos, 1, SOURCE_VIDEOS_COLUMNS, video_table_rows, wrap_cols={3})
    ws_videos.freeze_panes = "A2"
    _autosize(ws_videos)

    ws_top10 = wb.create_sheet("Top_10_Videos")
    top10_headers = [
        "Rank",
        "video_id",
        "video_url",
        "video_title",
        "channel_name",
        "domain_category",
        "discovery_source",
        "comments_scraped",
        "estimated_judol_hits",
        "estimated_unicode_obfuscation_hits",
    ]
    top10_rows = [
        [
            idx,
            v["video_id"],
            v["video_url"],
            v["video_title"],
            v["channel_name"],
            v["domain_category"],
            v["discovery_source"],
            v["comments_scraped"],
            v["estimated_judol_hits"],
            v["estimated_unicode_obfuscation_hits"],
        ]
        for idx, v in enumerate(summary["top_10_videos"], start=1)
    ]
    _style_table(ws_top10, 1, top10_headers, top10_rows, wrap_cols={4})
    ws_top10.freeze_panes = "A2"
    _autosize(ws_top10)

    ws_samples = wb.create_sheet("Obfuscated_Samples")
    sample_headers = [
        "No",
        "comment_id",
        "video_id",
        "domain_category",
        "obfuscation_types",
        "matched_sites",
        "raw_text",
    ]
    sample_rows = [
        [
            idx,
            s["comment_id"],
            s["video_id"],
            s["domain_category"],
            ", ".join(s["obfuscation_types"]),
            ", ".join(s["matched_sites"]),
            s["raw_text"],
        ]
        for idx, s in enumerate(summary["obfuscated_samples"], start=1)
    ]
    _style_table(ws_samples, 1, sample_headers, sample_rows, wrap_cols={7})
    ws_samples.freeze_panes = "A2"
    _autosize(ws_samples, max_width=70)

    wb.save(xlsx_path)


def generate_reports(
    comments_csv: Path,
    videos_csv: Path,
    checkpoint_path: Path,
    summary_json: Path,
    summary_xlsx: Path,
) -> dict[str, Any]:
    csv.field_size_limit(min(sys.maxsize, 10_000_000))

    comment_rows: list[dict[str, str]] = []
    if comments_csv.exists() and comments_csv.stat().st_size > 0:
        with comments_csv.open("r", encoding="utf-8-sig", newline="") as f:
            comment_rows = list(csv.DictReader(f))

    videos_rows: list[dict[str, str]] = []
    if videos_csv.exists() and videos_csv.stat().st_size > 0:
        with videos_csv.open("r", encoding="utf-8-sig", newline="") as f:
            videos_rows = list(csv.DictReader(f))

    video_meta_by_id: dict[str, dict[str, str]] = {}
    for v in videos_rows:
        vid = v.get("video_id", "")
        if vid and vid not in video_meta_by_id:
            video_meta_by_id[vid] = v

    checkpoint = load_checkpoint(checkpoint_path)

    unique_comment_ids = {r.get("comment_id", "") for r in comment_rows if r.get("comment_id")}
    raw_texts = [r.get("raw_text", "") for r in comment_rows]
    unique_raw_texts = set(raw_texts)
    total_comments = len(comment_rows)
    preserved_duplicate_text_count = total_comments - len(unique_raw_texts)

    site_counter: Counter[str] = Counter()
    obf_type_counter: Counter[str] = Counter()
    judol_hits = 0
    obf_judol_hits = 0
    obf_candidates: list[dict[str, Any]] = []
    video_comment_stats: dict[str, dict[str, int]] = {}
    domain_breakdown: dict[str, dict[str, int]] = {}
    discovery_breakdown: dict[str, dict[str, int]] = {}

    for v in videos_rows:
        src = v.get("discovery_source", "") or "unknown"
        dom = v.get("domain_category", "") or "unknown"
        discovery_breakdown.setdefault(
            src, {"videos": 0, "comments": 0, "judol_hits": 0, "obfuscation_hits": 0}
        )["videos"] += 1
        domain_breakdown.setdefault(
            dom, {"videos": 0, "comments": 0, "judol_hits": 0, "obfuscation_hits": 0}
        )["videos"] += 1

    for row in comment_rows:
        vid = row.get("video_id", "")
        meta = video_meta_by_id.get(vid, {})
        src = meta.get("discovery_source", "") or "unknown"
        dom = row.get("domain_category", "") or meta.get("domain_category", "") or "unknown"

        vstats = video_comment_stats.setdefault(vid, {"comments": 0, "judol": 0, "obf": 0})
        vstats["comments"] += 1

        d_entry = discovery_breakdown.setdefault(
            src, {"videos": 0, "comments": 0, "judol_hits": 0, "obfuscation_hits": 0}
        )
        dom_entry = domain_breakdown.setdefault(
            dom, {"videos": 0, "comments": 0, "judol_hits": 0, "obfuscation_hits": 0}
        )
        d_entry["comments"] += 1
        dom_entry["comments"] += 1

        analysis = analyze_comment_in_memory(row.get("raw_text", ""))
        if analysis["is_judol_candidate"]:
            judol_hits += 1
            vstats["judol"] += 1
            d_entry["judol_hits"] += 1
            dom_entry["judol_hits"] += 1
            site_counter.update(analysis["matched_sites"])
            if analysis["has_obfuscation"]:
                obf_judol_hits += 1
                vstats["obf"] += 1
                d_entry["obfuscation_hits"] += 1
                dom_entry["obfuscation_hits"] += 1
                obf_type_counter.update(analysis["obfuscation_types"])
                obf_candidates.append(
                    {
                        "comment_id": row.get("comment_id", ""),
                        "video_id": vid,
                        "domain_category": dom,
                        "obfuscation_types": analysis["obfuscation_types"],
                        "matched_sites": analysis["matched_sites"],
                        "raw_text": row.get("raw_text", ""),
                    }
                )

    recalculated_videos_rows: list[dict[str, Any]] = []
    enriched_videos: list[dict[str, Any]] = []
    for v in videos_rows:
        vid = v.get("video_id", "")
        vstats = video_comment_stats.get(vid, {"comments": 0, "judol": 0, "obf": 0})
        src = v.get("discovery_source", "") or "unknown"
        dom = v.get("domain_category", "") or "unknown"

        recalculated_row = dict(v)
        recalculated_row["comments_scraped"] = vstats["comments"]
        recalculated_row["estimated_judol_hits"] = vstats["judol"]
        recalculated_row["estimated_unicode_obfuscation_hits"] = vstats["obf"]
        recalculated_videos_rows.append(recalculated_row)

        enriched_videos.append(
            {
                "video_id": vid,
                "video_url": v.get("video_url", ""),
                "video_title": v.get("video_title", ""),
                "channel_name": v.get("channel_name", ""),
                "domain_category": dom,
                "discovery_source": src,
                "publish_date": v.get("publish_date", ""),
                "view_count": int(v.get("view_count") or 0),
                "comments_scraped": vstats["comments"],
                "estimated_judol_hits": vstats["judol"],
                "estimated_unicode_obfuscation_hits": vstats["obf"],
            }
        )

    top_10_videos = sorted(
        enriched_videos,
        key=lambda x: (-x["estimated_judol_hits"], -x["comments_scraped"], x["video_id"]),
    )[:10]

    top_discovered_sites = [
        {"site": site, "count": count} for site, count in site_counter.most_common(20)
    ]
    obfuscated_samples = _select_unique_obfuscated_samples(obf_candidates, limit=10)

    judol_pct = round(100.0 * judol_hits / total_comments, 2) if total_comments else 0.0
    obf_pct = round(100.0 * obf_judol_hits / total_comments, 2) if total_comments else 0.0

    summary: dict[str, Any] = {
        "seed": SEED,
        "append_only_raw_data": True,
        "generated_at": utc_now_iso(),
        "total_videos_scraped": len(videos_rows),
        "seed_videos_count": discovery_breakdown.get("seed", {}).get("videos", 0),
        "auto_expansion_videos_count": discovery_breakdown.get("auto_expansion", {}).get("videos", 0),
        "skipped_or_failed_videos_count": len(checkpoint.get("skipped_or_failed_videos", {})),
        "total_unique_comments": len(unique_comment_ids),
        "total_rows": total_comments,
        "unique_raw_text_count": len(unique_raw_texts),
        "preserved_duplicate_text_count": preserved_duplicate_text_count,
        "estimated_judol_hits": judol_hits,
        "estimated_judol_pct": judol_pct,
        "estimated_unicode_obfuscation_hits": obf_judol_hits,
        "obfuscation_pct": obf_pct,
        "obfuscation_type_counts": dict(obf_type_counter),
        "discovery_source_breakdown": discovery_breakdown,
        "domain_breakdown": domain_breakdown,
        "top_10_videos": top_10_videos,
        "top_discovered_sites": top_discovered_sites,
        "obfuscated_samples": obfuscated_samples,
    }

    summary_json.parent.mkdir(parents=True, exist_ok=True)
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    _write_styled_workbook(summary, recalculated_videos_rows, summary_xlsx)
    _print_terminal_summary(summary)
    return summary


generate_report = generate_reports


def _print_terminal_summary(summary: dict[str, Any]) -> None:
    print("\n--- SCRAPING SUMMARY REPORT ---")
    print(f"Seed: {summary['seed']} | append_only_raw_data={summary['append_only_raw_data']}")
    print(
        f"Videos scraped: {summary['total_videos_scraped']} "
        f"(seed={summary['seed_videos_count']}, "
        f"auto_expansion={summary['auto_expansion_videos_count']}, "
        f"skipped_or_failed={summary['skipped_or_failed_videos_count']})"
    )
    print(
        f"Total unique comment_id: {summary['total_unique_comments']} | "
        f"Unique raw_text: {summary['unique_raw_text_count']} | "
        f"Preserved duplicate-text rows: {summary['preserved_duplicate_text_count']}"
    )
    print(
        f"Estimated judol candidates: {summary['estimated_judol_hits']} "
        f"({summary['estimated_judol_pct']:.2f}%) | "
        f"Obfuscation hits: {summary['estimated_unicode_obfuscation_hits']} "
        f"({summary['obfuscation_pct']:.2f}%)"
    )

    print("\nDomain Breakdown:")
    for dom, d in summary["domain_breakdown"].items():
        print(
            f"  - {dom}: videos={d['videos']}, comments={d['comments']}, "
            f"judol={d['judol_hits']}, obfuscation={d['obfuscation_hits']}"
        )

    print("\nTop 10 Videos (by estimated judol hits):")
    for idx, v in enumerate(summary["top_10_videos"], start=1):
        print(
            f"  {idx}. {v['video_id']} [{v['discovery_source']} | {v['domain_category']}] "
            f"comments={v['comments_scraped']} judol={v['estimated_judol_hits']} "
            f"obf={v['estimated_unicode_obfuscation_hits']} | {v['channel_name']} - {v['video_title'][:60]}"
        )

    print("\nTop Discovered Site Names:")
    if summary["top_discovered_sites"]:
        sites_line = ", ".join(
            f"{item['site']} ({item['count']})" for item in summary["top_discovered_sites"][:15]
        )
        print(f"  {sites_line}")
    else:
        print("  (none)")

    print("\n10 Most Unique Verbatim Obfuscated Samples:")
    for idx, s in enumerate(summary["obfuscated_samples"], start=1):
        types_str = "+".join(s["obfuscation_types"])
        print(f"  {idx}. [{s['comment_id']} | {s['video_id']} | {types_str}] {s['raw_text']!r}")


def run_scraper(
    max_videos: int,
    max_comments_per_video: int,
    target_comments: int,
    target_judol: int,
    report_only: bool,
    min_comments_phase2: int = 100,
) -> dict[str, Any]:
    if report_only:
        return generate_reports(
            RAW_COMMENTS_CSV, SOURCE_VIDEOS_CSV, CHECKPOINT_JSON, SUMMARY_JSON, SUMMARY_XLSX
        )

    seen_comment_ids, state = _rehydrate_state(
        RAW_COMMENTS_CSV, SOURCE_VIDEOS_CSV, CHECKPOINT_JSON
    )
    use_tqdm = sys.stderr.isatty()

    state["phase"] = "phase_1_seeds"
    save_checkpoint_atomic(CHECKPOINT_JSON, state)

    seed_items = list(SEED_VIDEOS)
    seed_iter = tqdm(seed_items, desc="Phase 1 Seeds", disable=not use_tqdm)
    for idx, seed_info in enumerate(seed_iter):
        vid = extract_video_id(seed_info["url"])
        vurl = canonical_video_url(vid)
        if vid in state["completed_video_ids"] or vid in state["skipped_or_failed_videos"]:
            continue
        _scrape_and_record_video(
            video_id=vid,
            video_url=vurl,
            domain_category=seed_info["domain_category"],
            discovery_source="seed",
            channel_hint=seed_info["channel_hint"],
            max_comments_per_video=max_comments_per_video,
            seen_comment_ids=seen_comment_ids,
            state=state,
            comments_csv=RAW_COMMENTS_CSV,
            videos_csv=SOURCE_VIDEOS_CSV,
            checkpoint_path=CHECKPOINT_JSON,
            filter_shorts_and_empty=False,
        )
        if idx < len(seed_items) - 1:
            time.sleep(random.uniform(2.0, 5.0))

    _ensure_seed_channel_domains(state)
    save_checkpoint_atomic(CHECKPOINT_JSON, state)

    if not _quota_reached(state, target_comments, target_judol, max_videos):
        state["phase"] = "phase_2_expansion"
        save_checkpoint_atomic(CHECKPOINT_JSON, state)

        waves = [
            (1, 10, BUCKET2_QUERIES_WAVE1),
            (2, 20, BUCKET2_QUERIES_WAVE2),
        ]
        for wave_num, playlist_end, queries in waves:
            if _quota_reached(state, target_comments, target_judol, max_videos):
                break

            snowball_sites = _select_snowball_tokens(state["discovered_site_counts"])
            already_seen = set(state["completed_video_ids"]) | set(
                state["skipped_or_failed_videos"].keys()
            )
            candidates = _build_wave_candidates(
                seed_channel_domains=state["seed_channel_domains"],
                queries=queries,
                snowball_sites=snowball_sites,
                playlist_end=playlist_end,
                already_seen_ids=already_seen,
            )
            print(
                f"[phase 2 wave {wave_num}] discovered {len(candidates)} candidate videos "
                f"(snowball={snowball_sites})"
            )

            cand_iter = tqdm(
                candidates,
                desc=f"Phase 2 Wave {wave_num}",
                disable=not use_tqdm,
            )
            for cand in cand_iter:
                if _quota_reached(state, target_comments, target_judol, max_videos):
                    break
                vid = cand["video_id"]
                if vid in state["completed_video_ids"] or vid in state["skipped_or_failed_videos"]:
                    continue

                scraped = _scrape_and_record_video(
                    video_id=vid,
                    video_url=cand["video_url"],
                    domain_category=cand["domain_category"],
                    discovery_source="auto_expansion",
                    channel_hint=cand.get("channel_hint", ""),
                    max_comments_per_video=max_comments_per_video,
                    seen_comment_ids=seen_comment_ids,
                    state=state,
                    comments_csv=RAW_COMMENTS_CSV,
                    videos_csv=SOURCE_VIDEOS_CSV,
                    checkpoint_path=CHECKPOINT_JSON,
                    filter_shorts_and_empty=True,
                    min_comments_phase2=min_comments_phase2,
                    bucket=cand.get("bucket", ""),
                )
                if scraped and not _quota_reached(state, target_comments, target_judol, max_videos):
                    time.sleep(random.uniform(2.0, 5.0))

    state["phase"] = "completed"
    save_checkpoint_atomic(CHECKPOINT_JSON, state)
    return generate_reports(
        RAW_COMMENTS_CSV, SOURCE_VIDEOS_CSV, CHECKPOINT_JSON, SUMMARY_JSON, SUMMARY_XLSX
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape raw YouTube comments with immutable storage and in-memory obfuscation monitoring."
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Skip scraping, read existing CSVs from disk, and regenerate summary outputs.",
    )
    parser.add_argument("--max-videos", type=int, default=80)
    parser.add_argument("--max-comments-per-video", type=int, default=1500)
    parser.add_argument("--target-comments", type=int, default=20000)
    parser.add_argument("--target-judol", type=int, default=1500)
    parser.add_argument("--min-comments-phase2", type=int, default=100)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    random.seed(SEED)
    args = parse_args(argv)
    run_scraper(
        max_videos=args.max_videos,
        max_comments_per_video=args.max_comments_per_video,
        target_comments=args.target_comments,
        target_judol=args.target_judol,
        report_only=args.report_only,
        min_comments_phase2=args.min_comments_phase2,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
