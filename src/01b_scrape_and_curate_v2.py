import argparse
import csv
import importlib.util
import json
import os
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from tqdm import tqdm


SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
DOCS_DIR = PROJECT_ROOT / "docs"
V1_SCRAPER_PATH = PROJECT_ROOT / "src" / "01_scrape_youtube_raw.py"

V1_COMMENTS_CSV = RAW_DIR / "raw_youtube_comments.csv"
V1_VIDEOS_CSV = RAW_DIR / "source_videos_log.csv"
V1_CHECKPOINT_JSON = RAW_DIR / "scraping_checkpoint.json"

V2_COMMENTS_CSV = RAW_DIR / "raw_youtube_comments_v2_extra.csv"
V2_VIDEOS_CSV = RAW_DIR / "source_videos_log_v2_extra.csv"
V2_CHECKPOINT_JSON = RAW_DIR / "scraping_checkpoint_v2.json"

CURATED_COMMENTS_CSV = INTERIM_DIR / "youtube_comments_curated_30k_v2.csv"
CURATED_VIDEOS_CSV = INTERIM_DIR / "source_videos_log_curated_30k_v2.csv"
V2_SUMMARY_JSON = METRICS_DIR / "scraping_summary_v2.json"
V2_SUMMARY_XLSX = METRICS_DIR / "scraping_summary_report_v2.xlsx"
V2_REPORT_TXT = DOCS_DIR / "laporan_scraping_dataset_raw_v2.txt"


def _load_v1_module():
    spec = importlib.util.spec_from_file_location("scrape_youtube_raw_v1", V1_SCRAPER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load v1 scraper from {V1_SCRAPER_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_v1 = _load_v1_module()

analyze_comment_in_memory = _v1.analyze_comment_in_memory
fetch_video_metadata = _v1.fetch_video_metadata
fetch_video_comments = _v1.fetch_video_comments
extract_video_id = _v1.extract_video_id
canonical_video_url = _v1.canonical_video_url
append_comments_to_csv = _v1.append_comments_to_csv
append_video_log_to_csv = _v1.append_video_log_to_csv
save_checkpoint_atomic = _v1.save_checkpoint_atomic
RAW_COMMENTS_COLUMNS = _v1.RAW_COMMENTS_COLUMNS
SOURCE_VIDEOS_COLUMNS = _v1.SOURCE_VIDEOS_COLUMNS

BUCKET1_SEED_CHANNELS = [
    ("RRQ Skylar", "Gaming Esports", "7j9f6VoiaRU", "https://www.youtube.com/channel/UCoP0qsc3Aqho0CHFE612OXQ"),
    ("Ruang Bola", "Sepak Bola & Podcast Olahraga", "HLoKYOC0PlE", "https://www.youtube.com/channel/UCN0mTaVS7zi1sag3IPW66tA"),
    ("Mamank Kuliner", "Kuliner & Hiburan Umum", "sMnU51EBA6Q", "https://www.youtube.com/channel/UCtVdyL7ympCcngsr2upci0Q"),
    ("Oura", "Gaming Esports", "3hHWZArseh4", "https://www.youtube.com/channel/UCirWugW5e03u3DUGA87s58A"),
    ("Skylar", "Gaming Esports", "XZsmHiU-v4c", "https://www.youtube.com/channel/UCYYmyFEmfxsBdcm0M7IKdAg"),
    ("Donkey BAR BAR", "Gaming Esports", "8uHRP57Fd8E", "https://www.youtube.com/channel/UCDTmdrs5kKifmSRhatGrrBg"),
    ("Tirta PengPengPeng", "Sepak Bola & Podcast Olahraga", "aeDfVx9TgJQ", "https://www.youtube.com/channel/UCamwEBao0i0J1_Nqf3beqgA"),
    ("Gianluigich", "Sepak Bola & Podcast Olahraga", "_dmuFhISokI", "https://www.youtube.com/channel/UCdBfeq3lKtyIay0zffgtxjQ"),
]

BUCKET2_QUERIES_WAVE1 = [
    ("BRI Super League Highlights Indosiar", "Sepak Bola & Podcast Olahraga"),
    ("BRI Liga 1 Highlights Indosiar", "Sepak Bola & Podcast Olahraga"),
    ("Liga1Match Highlight Pekan", "Sepak Bola & Podcast Olahraga"),
    ("Ruang Bola Liga 1 Persib Persija", "Sepak Bola & Podcast Olahraga"),
    ("Coach Justin Justinus Lhaksana Timnas", "Sepak Bola & Podcast Olahraga"),
    ("RRQ Skylar Mobile Legends", "Gaming Esports"),
    ("Oura Gaming Mobile Legends EVOS", "Gaming Esports"),
    ("Donkey BAR BAR Mobile Legends PUBG", "Gaming Esports"),
    ("Mamank Kuliner Sad Food Review", "Kuliner & Hiburan Umum"),
    ("Nex Carlos Tanboy Kun kuliner viral", "Kuliner & Hiburan Umum"),
    ("tvOneNews Fakta Catatan Demokrasi debat", "Politik & Debat Live"),
    ("Jonathan Liandi Jess No Limit Mobile Legends", "Gaming Esports"),
]

BUCKET2_QUERIES_WAVE2 = [
    ("Persib Persija Highlights Liga 1 Indosiar", "Sepak Bola & Podcast Olahraga"),
    ("Persebaya Arema Highlights Indosiar", "Sepak Bola & Podcast Olahraga"),
    ("MPL ID Highlights Mobile Legends terbaru", "Gaming Esports"),
    ("Nex Carlos review makanan viral terbaru", "Kuliner & Hiburan Umum"),
    ("Catatan Demokrasi tvOne debat terbaru", "Politik & Debat Live"),
    ("Podcast sepak bola Indonesia terbaru", "Sepak Bola & Podcast Olahraga"),
]

PRIORITY_SNOWBALL_BRANDS = [
    "PULAUWIN",
    "SIAP46",
    "PULAU777",
    "MONA4D",
    "PROBET855",
    "KYT4D",
    "ALEXIS17",
    "DEWADORA",
    "GARUDAHOKI",
    "AERO88",
]

SNOWBALL_EXCLUDED = frozenset(_v1.SNOWBALL_EXCLUDED_TOKENS) | frozenset(_v1.SITE_WHITELIST)

HARD_NEG_KEYWORDS_RE = re.compile(
    r"(?i)\b(?:gacor|gachor|menang|cuan|hoki|rezeki|bonus|modal|saldo|slot|judi|judol|"
    r"depo|deposit|wd|jp|maxwin|togel|bandar|situs|sport77|dewa\s+united|salat24434|sholat|liga\s*1)\b"
)
ZWSP_REPLY_HANDLE_RE = re.compile(r"@\S+")
EXCEL_ILLEGAL_CHARS_RE = re.compile(r"[\x00-\x08\x0b-\x0c\x0e-\x1f]")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def configure_stdio() -> None:
    _v1.configure_stdio()


def _read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return []
    csv.field_size_limit(min(sys.maxsize, 10_000_000))
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv_rows(csv_path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            lineterminator="\n",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
        f.flush()


def _load_v2_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    default_state: dict[str, Any] = {
        "phase": "v2_stage_a",
        "v2_completed_video_ids": [],
        "v2_skipped_or_failed_videos": {},
        "v1_unique_comments": 0,
        "v1_judol_count": 0,
        "v2_unique_comments": 0,
        "v2_judol_count": 0,
        "v2_obf_count": 0,
        "combined_judol_count": 0,
        "discovered_site_counts": {},
        "last_updated_at": "",
    }
    if not checkpoint_path.exists() or checkpoint_path.stat().st_size == 0:
        return default_state
    with checkpoint_path.open("r", encoding="utf-8") as f:
        loaded = json.load(f)
    for k, v in default_state.items():
        loaded.setdefault(k, v)
    return loaded


def _rehydrate_v2_state(
    v1_comments_csv: Path,
    v1_videos_csv: Path,
    v2_comments_csv: Path,
    v2_videos_csv: Path,
    v2_checkpoint_path: Path,
) -> tuple[set[str], set[str], set[str], dict[str, Any]]:
    v1_comments = _read_csv_rows(v1_comments_csv)
    v1_videos = _read_csv_rows(v1_videos_csv)
    v2_comments = _read_csv_rows(v2_comments_csv)
    v2_videos = _read_csv_rows(v2_videos_csv)

    v1_comment_ids: set[str] = set()
    v1_judol = 0
    site_counter: Counter[str] = Counter()

    for r in v1_comments:
        cid = r.get("comment_id", "")
        if cid:
            v1_comment_ids.add(cid)
        res = analyze_comment_in_memory(r.get("raw_text", ""))
        if res["is_judol_candidate"]:
            v1_judol += 1
            site_counter.update(res["matched_sites"])

    v1_video_ids = {r.get("video_id", "") for r in v1_videos if r.get("video_id")}

    v2_comment_ids: set[str] = set()
    v2_judol = 0
    v2_obf = 0
    for r in v2_comments:
        cid = r.get("comment_id", "")
        if cid:
            v2_comment_ids.add(cid)
        res = analyze_comment_in_memory(r.get("raw_text", ""))
        if res["is_judol_candidate"]:
            v2_judol += 1
            site_counter.update(res["matched_sites"])
            if res["has_obfuscation"]:
                v2_obf += 1

    state = _load_v2_checkpoint(v2_checkpoint_path)
    completed_v2: list[str] = []
    seen_v2_vids: set[str] = set()
    for r in v2_videos:
        vid = r.get("video_id", "")
        if vid and vid not in seen_v2_vids:
            seen_v2_vids.add(vid)
            completed_v2.append(vid)
    if completed_v2:
        state["v2_completed_video_ids"] = completed_v2

    state["v1_unique_comments"] = len(v1_comment_ids)
    state["v1_judol_count"] = v1_judol
    state["v2_unique_comments"] = len(v2_comment_ids)
    state["v2_judol_count"] = v2_judol
    state["v2_obf_count"] = v2_obf
    state["combined_judol_count"] = v1_judol + v2_judol
    state["discovered_site_counts"] = dict(site_counter)

    seen_all_comment_ids = v1_comment_ids | v2_comment_ids
    return v1_video_ids, v1_comment_ids, seen_all_comment_ids, state


def _hydrate_bucket1_channels(v1_checkpoint_path: Path) -> list[tuple[str, str, str]]:
    known_domain_map: dict[str, str] = {}
    if v1_checkpoint_path.exists() and v1_checkpoint_path.stat().st_size > 0:
        with v1_checkpoint_path.open("r", encoding="utf-8") as f:
            v1_ckpt = json.load(f)
        known_domain_map = v1_ckpt.get("seed_channel_domains", {}) or {}

    channels: list[tuple[str, str, str]] = []
    for name, domain, sample_vid, fallback_url in BUCKET1_SEED_CHANNELS:
        ch_url = fallback_url if fallback_url in known_domain_map else ""
        if not ch_url:
            meta = fetch_video_metadata(canonical_video_url(sample_vid))
            if meta and meta.get("channel_url"):
                ch_url = meta["channel_url"]
        channels.append((name, domain, ch_url or fallback_url))
    return channels


def _assign_domain_v2(title: str, channel: str) -> str:
    combined = f"{title} {channel}".lower()
    if any(
        kw in combined
        for kw in (
            "liga 1",
            "super league",
            "persib",
            "persija",
            "persebaya",
            "arema",
            "psm makassar",
            "dewa united",
            "coach justin",
            "ruang bola",
            "timnas",
            "bola",
            "futsal",
            "afc",
            "fifa",
            "piala",
        )
    ):
        return "Sepak Bola & Podcast Olahraga"
    if any(
        kw in combined
        for kw in (
            "mobile legends",
            "mlbb",
            "mpl",
            "skylar",
            "oura",
            "donkey",
            "jonathan liandi",
            "jess no limit",
            "esports",
            "pubg",
            "roblox",
            "gaming",
            "game",
        )
    ):
        return "Gaming Esports"
    if any(
        kw in combined
        for kw in (
            "kuliner",
            "mamank",
            "nex carlos",
            "tanboy kun",
            "sad food",
            "makan",
            "mukbang",
            "review makanan",
            "warung",
            "bakso",
            "mie",
            "sate",
            "burger",
        )
    ):
        return "Kuliner & Hiburan Umum"
    if any(
        kw in combined
        for kw in (
            "tvonenews",
            "catatan demokrasi",
            "narasi",
            "mata najwa",
            "politik",
            "debat",
            "dpr",
            "presiden",
            "menteri",
            "pilkada",
            "pemilu",
            "kpk",
            "hukum",
        )
    ):
        return "Politik & Debat Live"
    return _v1._assign_snowball_domain(title, channel)


def _select_v2_snowball_brands(site_counts: dict[str, int], limit: int = 10) -> list[str]:
    selected: list[str] = []
    seen: set[str] = set()
    for brand in PRIORITY_SNOWBALL_BRANDS:
        if brand not in seen and brand.upper() not in SNOWBALL_EXCLUDED:
            seen.add(brand)
            selected.append(brand)

    extra = sorted(
        [
            (site, cnt)
            for site, cnt in site_counts.items()
            if site not in seen
            and site.upper() not in SNOWBALL_EXCLUDED
            and site.lower() not in SNOWBALL_EXCLUDED
            and (_v1.SNOWBALL_SITE_RE.match(site) or site.lower() in _v1.NON_NUMERIC_BRANDS)
        ],
        key=lambda x: (-x[1], x[0]),
    )
    for site, _ in extra:
        if len(selected) >= limit:
            break
        seen.add(site)
        selected.append(site)
    return selected[:limit]


def _build_v2_wave_candidates(
    channels: list[tuple[str, str, str]],
    queries: list[tuple[str, str]],
    snowball_brands: list[str],
    playlist_end: int,
    excluded_video_ids: set[str],
) -> list[dict[str, str]]:
    per_channel: list[list[dict[str, str]]] = []
    for name, domain, ch_url in channels:
        target = ch_url.rstrip("/") + "/videos"
        entries = _v1._extract_flat_entries(target, playlist_end=playlist_end)
        per_channel.append(
            [
                {
                    "video_id": item["video_id"],
                    "video_url": item["video_url"],
                    "domain_category": domain,
                    "discovery_source": "auto_expansion",
                    "bucket": "seed_channel",
                    "channel_hint": item.get("channel") or name,
                }
                for item in entries
            ]
        )
    bucket1 = _v1._round_robin_flatten(per_channel)

    per_query: list[list[dict[str, str]]] = []
    for query, domain in queries:
        entries = _v1._extract_flat_entries(f"ytsearch20:{query}", playlist_end=20)
        per_query.append(
            [
                {
                    "video_id": item["video_id"],
                    "video_url": item["video_url"],
                    "domain_category": domain,
                    "discovery_source": "auto_expansion",
                    "bucket": "topic_search",
                    "channel_hint": item.get("channel", ""),
                }
                for item in entries
            ]
        )
    bucket2 = _v1._round_robin_flatten(per_query)

    per_brand: list[list[dict[str, str]]] = []
    for brand in snowball_brands:
        entries = _v1._extract_flat_entries(f"ytsearch15:{brand}", playlist_end=15)
        per_brand.append(
            [
                {
                    "video_id": item["video_id"],
                    "video_url": item["video_url"],
                    "domain_category": _assign_domain_v2(
                        item.get("title", ""), item.get("channel", "")
                    ),
                    "discovery_source": "auto_expansion",
                    "bucket": "snowball",
                    "channel_hint": item.get("channel", ""),
                }
                for item in entries
            ]
        )
    bucket3 = _v1._round_robin_flatten(per_brand)

    out: list[dict[str, str]] = []
    queued = set(excluded_video_ids)
    for cand in _v1._round_robin_flatten([bucket1, bucket2, bucket3]):
        vid = cand["video_id"]
        if vid not in queued:
            queued.add(vid)
            out.append(cand)
    return out


def _stage_a_stopped(
    state: dict[str, Any],
    target_total_judol: int,
    max_new_videos: int,
) -> bool:
    combined = int(state["v1_judol_count"]) + int(state["v2_judol_count"])
    new_vids = len(state["v2_completed_video_ids"])
    return combined >= target_total_judol or new_vids >= max_new_videos


def _scrape_v2_candidate(
    cand: dict[str, str],
    max_comments_per_video: int,
    min_comments: int,
    seen_all_comment_ids: set[str],
    state: dict[str, Any],
    v2_comments_csv: Path,
    v2_videos_csv: Path,
    v2_checkpoint_path: Path,
) -> bool:
    vid = cand["video_id"]
    vurl = cand["video_url"]
    domain = cand["domain_category"]
    bucket = cand.get("bucket", "")

    meta = fetch_video_metadata(vurl)
    if meta is None:
        state["v2_skipped_or_failed_videos"][vid] = {
            "video_url": vurl,
            "reason": "unavailable_or_no_metadata",
            "bucket": bucket,
            "domain_category": domain,
            "timestamp": utc_now_iso(),
        }
        save_checkpoint_atomic(v2_checkpoint_path, state)
        return False

    duration = meta.get("duration")
    comment_count = meta.get("comment_count")
    view_count = int(meta.get("view_count") or 0)

    skip_reason = ""
    if meta.get("is_upcoming"):
        skip_reason = "upcoming_stream"
    elif duration is not None and duration < 60:
        skip_reason = f"short_duration_{duration}s"
    elif comment_count == 0:
        skip_reason = "comment_count_zero"
    elif bucket == "snowball" and view_count < 20000:
        skip_reason = f"snowball_low_views_{view_count}"
    elif bucket == "snowball" and comment_count is not None and comment_count < max(60, min_comments):
        skip_reason = f"snowball_low_comments_{comment_count}"
    elif comment_count is not None and comment_count < min_comments:
        skip_reason = f"low_comment_count_{comment_count}"
    elif comment_count is None and view_count < 30000:
        skip_reason = f"unknown_comments_low_views_{view_count}"

    if skip_reason:
        state["v2_skipped_or_failed_videos"][vid] = {
            "video_url": vurl,
            "reason": skip_reason,
            "bucket": bucket,
            "domain_category": domain,
            "timestamp": utc_now_iso(),
        }
        save_checkpoint_atomic(v2_checkpoint_path, state)
        return False

    channel_name = meta.get("channel_name") or cand.get("channel_hint", "")
    fetched_rows, err = fetch_video_comments(
        video_id=vid,
        video_url=vurl,
        channel_name=channel_name,
        domain_category=domain,
        max_comments=max_comments_per_video,
        expected_comment_count=comment_count,
    )
    if err is not None:
        state["v2_skipped_or_failed_videos"][vid] = {
            "video_url": vurl,
            "reason": err,
            "bucket": bucket,
            "domain_category": domain,
            "timestamp": utc_now_iso(),
        }
        save_checkpoint_atomic(v2_checkpoint_path, state)
        return False

    written_rows = append_comments_to_csv(v2_comments_csv, fetched_rows, seen_all_comment_ids)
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
        "video_id": vid,
        "video_url": vurl,
        "video_title": meta.get("video_title", ""),
        "channel_name": channel_name,
        "domain_category": domain,
        "discovery_source": "auto_expansion",
        "publish_date": meta.get("publish_date", ""),
        "view_count": view_count,
        "comments_scraped": len(written_rows),
        "estimated_judol_hits": judol_hits,
        "estimated_unicode_obfuscation_hits": obf_hits,
        "scraped_at": utc_now_iso(),
    }
    append_video_log_to_csv(v2_videos_csv, video_log_row)

    if vid not in state["v2_completed_video_ids"]:
        state["v2_completed_video_ids"].append(vid)
    state["v2_unique_comments"] = int(state["v2_unique_comments"]) + len(written_rows)
    state["v2_judol_count"] = int(state["v2_judol_count"]) + judol_hits
    state["v2_obf_count"] = int(state["v2_obf_count"]) + obf_hits
    state["combined_judol_count"] = int(state["v1_judol_count"]) + int(state["v2_judol_count"])
    save_checkpoint_atomic(v2_checkpoint_path, state)

    print(
        f"[v2 video {len(state['v2_completed_video_ids'])}] {vid} ({bucket} | {domain}) "
        f"+{len(written_rows)} comments (v2_total={state['v2_unique_comments']}, "
        f"judol+={judol_hits}, combined_judol={state['combined_judol_count']}, obf+={obf_hits})"
    )
    return True


def run_stage_a_scrape(
    v1_comments_csv: Path,
    v1_videos_csv: Path,
    v1_checkpoint_path: Path,
    v2_comments_csv: Path,
    v2_videos_csv: Path,
    v2_checkpoint_path: Path,
    target_total_judol: int,
    max_new_videos: int,
    max_comments_per_video: int,
    min_comments: int,
) -> dict[str, Any]:
    v1_video_ids, _, seen_all_comment_ids, state = _rehydrate_v2_state(
        v1_comments_csv, v1_videos_csv, v2_comments_csv, v2_videos_csv, v2_checkpoint_path
    )
    state["phase"] = "v2_stage_a"
    save_checkpoint_atomic(v2_checkpoint_path, state)

    print(
        f"[stage A init] v1_comments={state['v1_unique_comments']} v1_judol={state['v1_judol_count']} | "
        f"v2_comments={state['v2_unique_comments']} v2_judol={state['v2_judol_count']} | "
        f"combined_judol={state['combined_judol_count']} / target={target_total_judol}"
    )

    if not _stage_a_stopped(state, target_total_judol, max_new_videos):
        channels = _hydrate_bucket1_channels(v1_checkpoint_path)
        use_tqdm = sys.stderr.isatty()
        waves = [
            (1, 25, BUCKET2_QUERIES_WAVE1),
            (2, 50, BUCKET2_QUERIES_WAVE2),
        ]
        for wave_num, playlist_end, queries in waves:
            if _stage_a_stopped(state, target_total_judol, max_new_videos):
                break
            snowball_brands = _select_v2_snowball_brands(state["discovered_site_counts"])
            excluded_vids = (
                v1_video_ids
                | set(state["v2_completed_video_ids"])
                | set(state["v2_skipped_or_failed_videos"].keys())
            )
            candidates = _build_v2_wave_candidates(
                channels=channels,
                queries=queries,
                snowball_brands=snowball_brands,
                playlist_end=playlist_end,
                excluded_video_ids=excluded_vids,
            )
            print(
                f"[v2 wave {wave_num}] discovered {len(candidates)} unseen candidates "
                f"(snowball={snowball_brands})"
            )

            cand_iter = tqdm(candidates, desc=f"Stage A Wave {wave_num}", disable=not use_tqdm)
            for cand in cand_iter:
                if _stage_a_stopped(state, target_total_judol, max_new_videos):
                    break
                vid = cand["video_id"]
                if (
                    vid in v1_video_ids
                    or vid in state["v2_completed_video_ids"]
                    or vid in state["v2_skipped_or_failed_videos"]
                ):
                    continue
                scraped = _scrape_v2_candidate(
                    cand=cand,
                    max_comments_per_video=max_comments_per_video,
                    min_comments=min_comments,
                    seen_all_comment_ids=seen_all_comment_ids,
                    state=state,
                    v2_comments_csv=v2_comments_csv,
                    v2_videos_csv=v2_videos_csv,
                    v2_checkpoint_path=v2_checkpoint_path,
                )
                if scraped and not _stage_a_stopped(state, target_total_judol, max_new_videos):
                    time.sleep(random.uniform(2.0, 5.0))

    state["phase"] = "stage_a_completed"
    save_checkpoint_atomic(v2_checkpoint_path, state)
    return state


def _proportional_domain_sample(
    tier3_by_domain: dict[str, list[dict[str, str]]],
    budget: int,
    rng: random.Random,
) -> list[dict[str, str]]:
    total_avail = sum(len(rows) for rows in tier3_by_domain.values())
    if budget <= 0 or total_avail == 0:
        return []
    if budget >= total_avail:
        out: list[dict[str, str]] = []
        for dom in sorted(tier3_by_domain):
            out.extend(tier3_by_domain[dom])
        return out

    domains = sorted(tier3_by_domain.keys())
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    allocated = 0

    for dom in domains:
        avail = len(tier3_by_domain[dom])
        exact = budget * avail / total_avail
        base = min(avail, int(exact))
        quotas[dom] = base
        allocated += base
        remainders.append((exact - base, dom))

    leftover = budget - allocated
    remainders.sort(key=lambda x: (-x[0], x[1]))
    while leftover > 0:
        progressed = False
        for _, dom in remainders:
            if leftover == 0:
                break
            if quotas[dom] < len(tier3_by_domain[dom]):
                quotas[dom] += 1
                leftover -= 1
                progressed = True
        if not progressed:
            break

    sampled: list[dict[str, str]] = []
    for dom in domains:
        rows = sorted(tier3_by_domain[dom], key=lambda r: r.get("comment_id", ""))
        k = quotas[dom]
        if k > 0:
            sampled.extend(rng.sample(rows, k))
    return sampled


def _is_zwsp_reply(raw_text: str) -> bool:
    return "\u200b" in raw_text and bool(ZWSP_REPLY_HANDLE_RE.search(raw_text))


def _is_hard_negative_2a(raw_text: str, analysis: dict[str, Any]) -> bool:
    if HARD_NEG_KEYWORDS_RE.search(raw_text) or HARD_NEG_KEYWORDS_RE.search(
        analysis.get("normalized_text", "")
    ):
        return True
    return bool(
        analysis.get("has_unicode_styling")
        or analysis.get("has_homoglyph")
        or analysis.get("has_combining_marks")
    )


def _compute_corpus_stats(
    comment_rows: list[dict[str, str]],
    video_meta_by_id: dict[str, dict[str, str]],
    videos_list: list[dict[str, str]],
) -> dict[str, Any]:
    raw_texts = [r.get("raw_text", "") for r in comment_rows]
    unique_raw_texts = set(raw_texts)
    total_comments = len(comment_rows)
    dup_rows = total_comments - len(unique_raw_texts)

    char_lens: list[int] = []
    word_lens: list[int] = []
    replies = 0
    zwsp_rows = 0
    non_ascii_rows = 0
    short_rows = 0
    likes_pos = 0
    max_likes = 0
    sum_likes = 0

    site_counter: Counter[str] = Counter()
    obf_type_counter: Counter[str] = Counter()
    judol_hits = 0
    obf_hits = 0
    obf_candidates: list[dict[str, Any]] = []
    video_stats: dict[str, dict[str, int]] = {}
    domain_breakdown: dict[str, dict[str, int]] = {}
    discovery_breakdown: dict[str, dict[str, int]] = {}

    for v in videos_list:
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
        raw_text = row.get("raw_text", "")
        meta = video_meta_by_id.get(vid, {})
        src = meta.get("discovery_source", "") or "unknown"
        dom = row.get("domain_category", "") or meta.get("domain_category", "") or "unknown"

        is_rep = str(row.get("is_reply", "")).lower() == "true"
        if is_rep:
            replies += 1
        if "\u200b" in raw_text:
            zwsp_rows += 1
        if any(ord(ch) > 127 for ch in raw_text):
            non_ascii_rows += 1
        if 1 <= len(raw_text) <= 5:
            short_rows += 1

        likes_val = int(row.get("likes_count") or 0)
        if likes_val > 0:
            likes_pos += 1
            max_likes = max(max_likes, likes_val)
            sum_likes += likes_val

        char_lens.append(len(raw_text))
        word_lens.append(len(raw_text.split()))

        vstats = video_stats.setdefault(vid, {"comments": 0, "judol": 0, "obf": 0, "replies": 0})
        vstats["comments"] += 1
        if is_rep:
            vstats["replies"] += 1

        d_entry = discovery_breakdown.setdefault(
            src, {"videos": 0, "comments": 0, "judol_hits": 0, "obfuscation_hits": 0}
        )
        dom_entry = domain_breakdown.setdefault(
            dom, {"videos": 0, "comments": 0, "judol_hits": 0, "obfuscation_hits": 0}
        )
        d_entry["comments"] += 1
        dom_entry["comments"] += 1

        analysis = analyze_comment_in_memory(raw_text)
        if analysis["is_judol_candidate"]:
            judol_hits += 1
            vstats["judol"] += 1
            d_entry["judol_hits"] += 1
            dom_entry["judol_hits"] += 1
            site_counter.update(analysis["matched_sites"])
            if analysis["has_obfuscation"]:
                obf_hits += 1
                vstats["obf"] += 1
                d_entry["obfuscation_hits"] += 1
                dom_entry["obfuscation_hits"] += 1
                obf_type_counter.update(analysis["obfuscation_types"])
                obf_candidates.append(
                    {
                        "comment_id": row.get("comment_id", ""),
                        "video_id": vid,
                        "domain_category": dom,
                        "author_name": row.get("author_name", ""),
                        "published_time_text": row.get("published_time_text", ""),
                        "likes_count": likes_val,
                        "is_reply": is_rep,
                        "obfuscation_types": analysis["obfuscation_types"],
                        "matched_sites": analysis["matched_sites"],
                        "raw_text": raw_text,
                    }
                )

    def _quantiles(vals: list[int]) -> dict[str, float]:
        if not vals:
            return {"min": 0, "q1": 0.0, "median": 0.0, "mean": 0.0, "q3": 0.0, "p95": 0.0, "max": 0}
        s = sorted(vals)
        n = len(s)
        return {
            "min": s[0],
            "q1": round(float(s[int(0.25 * (n - 1))]), 2),
            "median": round(float(s[int(0.50 * (n - 1))]), 2),
            "mean": round(sum(s) / n, 2),
            "q3": round(float(s[int(0.75 * (n - 1))]), 2),
            "p95": round(float(s[int(0.95 * (n - 1))]), 2),
            "max": s[-1],
        }

    judol_pct = round(100.0 * judol_hits / total_comments, 2) if total_comments else 0.0
    obf_pct = round(100.0 * obf_hits / total_comments, 2) if total_comments else 0.0

    return {
        "total_comments": total_comments,
        "top_level_comments": total_comments - replies,
        "reply_comments": replies,
        "unique_raw_text_count": len(unique_raw_texts),
        "preserved_duplicate_text_count": dup_rows,
        "zwsp_rows": zwsp_rows,
        "non_ascii_rows": non_ascii_rows,
        "short_1_to_5_rows": short_rows,
        "likes_positive_rows": likes_pos,
        "max_likes": max_likes,
        "mean_likes": round(sum_likes / total_comments, 2) if total_comments else 0.0,
        "char_length_stats": _quantiles(char_lens),
        "word_count_stats": _quantiles(word_lens),
        "estimated_judol_hits": judol_hits,
        "estimated_judol_pct": judol_pct,
        "estimated_unicode_obfuscation_hits": obf_hits,
        "obfuscation_pct": obf_pct,
        "obfuscation_type_counts": dict(obf_type_counter),
        "discovery_source_breakdown": discovery_breakdown,
        "domain_breakdown": domain_breakdown,
        "top_discovered_sites": [
            {"site": s, "count": c} for s, c in site_counter.most_common(20)
        ],
        "obf_candidates": obf_candidates,
        "video_stats": video_stats,
    }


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
    seen_keys: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()

    for item in ranked:
        if item["raw_text"] in seen_texts:
            continue
        key = (tuple(item["obfuscation_types"]), tuple(item["matched_sites"]))
        if key not in seen_keys:
            seen_keys.add(key)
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


def _write_v2_workbook(
    summary: dict[str, Any],
    curated_video_rows: list[dict[str, Any]],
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

    raw_comb = summary["raw_pool"]["combined"]
    cur = summary["curated_30k"]
    tiers = cur["tier_counts"]

    ws_summary = wb.active
    ws_summary.title = "Summary"
    kpi_rows = [
        ["Random Seed", summary["seed"]],
        ["Generated At (UTC)", summary["generated_at"]],
        ["v1 Files Untouched", str(summary["v1_files_untouched"])],
        ["Raw Pool v1 Videos", summary["raw_pool"]["v1"]["total_videos"]],
        ["Raw Pool v1 Unique Comments", summary["raw_pool"]["v1"]["total_comments"]],
        ["Raw Pool v1 Estimated Judol", summary["raw_pool"]["v1"]["estimated_judol_hits"]],
        ["Raw Pool v2_extra Videos", summary["raw_pool"]["v2_extra"]["total_videos"]],
        ["Raw Pool v2_extra Unique Comments", summary["raw_pool"]["v2_extra"]["total_comments"]],
        ["Raw Pool v2_extra Estimated Judol", summary["raw_pool"]["v2_extra"]["estimated_judol_hits"]],
        ["Combined Raw Pool Videos", raw_comb["total_videos"]],
        ["Combined Raw Pool Unique Comments", raw_comb["total_comments"]],
        ["Combined Raw Pool Estimated Judol", raw_comb["estimated_judol_hits"]],
        ["Combined Raw Pool Judol Rate (%)", raw_comb["estimated_judol_pct"]],
        ["Curated 30k Retained Videos", cur["retained_videos_count"]],
        ["Curated 30k Total Unique Comments", cur["total_comments"]],
        ["Curated 30k Unique Raw Texts", cur["unique_raw_text_count"]],
        ["Curated 30k Preserved Duplicate-Text Rows", cur["preserved_duplicate_text_count"]],
        ["Curated 30k Estimated Judol Candidates (Tier 1)", cur["estimated_judol_hits"]],
        ["Curated 30k Judol Rate (%)", cur["estimated_judol_pct"]],
        ["Curated 30k Obfuscated Judol Hits", cur["estimated_unicode_obfuscation_hits"]],
        ["Curated Tier 1 (Judol 100% Kept)", tiers["tier1_judol"]],
        ["Curated Tier 2A (Hard Neg Keywords/Unicode)", tiers["tier2a_hard_neg_keywords_or_unicode"]],
        ["Curated Tier 2B (Hard Neg ZWSP Replies)", tiers["tier2b_hard_neg_zwsp_replies"]],
        ["Curated Tier 3 (Regular Domain-Stratified)", tiers["tier3_regular_stratified"]],
    ]
    next_row = _style_table(ws_summary, 1, ["Metric", "Value"], kpi_rows)
    next_row += 1

    ws_summary.cell(row=next_row, column=1, value="Curated 30k Domain Breakdown").font = section_font
    ws_summary.cell(row=next_row, column=1).fill = sub_fill
    next_row += 1
    dom_rows = [
        [dom, d["videos"], d["comments"], d["judol_hits"], d["obfuscation_hits"]]
        for dom, d in cur["domain_breakdown"].items()
    ]
    next_row = _style_table(
        ws_summary,
        next_row,
        ["Domain Category", "Videos", "Comments", "Estimated Judol Hits", "Obfuscation Hits"],
        dom_rows,
    )
    next_row += 1

    ws_summary.cell(row=next_row, column=1, value="Curated 30k Discovery Source Breakdown").font = section_font
    ws_summary.cell(row=next_row, column=1).fill = sub_fill
    next_row += 1
    ds_rows = [
        [src, d["videos"], d["comments"], d["judol_hits"], d["obfuscation_hits"]]
        for src, d in cur["discovery_source_breakdown"].items()
    ]
    next_row = _style_table(
        ws_summary,
        next_row,
        ["Discovery Source", "Videos", "Comments", "Estimated Judol Hits", "Obfuscation Hits"],
        ds_rows,
    )
    next_row += 1

    ws_summary.cell(row=next_row, column=1, value="Curated 30k Top Discovered Site Names").font = section_font
    ws_summary.cell(row=next_row, column=1).fill = sub_fill
    next_row += 1
    site_rows = [[item["site"], item["count"]] for item in summary["top_discovered_sites"]]
    _style_table(ws_summary, next_row, ["Site Name", "Hits"], site_rows)
    ws_summary.freeze_panes = "A2"
    _autosize(ws_summary)

    ws_videos = wb.create_sheet("Source_Videos_30k")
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
        for r in curated_video_rows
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


def _fmt_int(val: int) -> str:
    return f"{val:,}".replace(",", ".")


def _fmt_float(val: float) -> str:
    return f"{val:.2f}".replace(".", ",")


def _strip_em_dashes_prose(text: str) -> str:
    return text.replace("\u2014", "-")


def _build_indonesian_report_v2(
    summary: dict[str, Any],
    curated_rows: list[dict[str, str]],
    curated_video_rows: list[dict[str, Any]],
    v2_extra_videos: list[dict[str, Any]],
    video_meta_by_id: dict[str, dict[str, str]],
    v1_video_ids: set[str],
    curated_video_stats: dict[str, dict[str, int]],
    raw_video_stats: dict[str, dict[str, int]],
    curated_obf_candidates: list[dict[str, Any]],
) -> str:
    v1_stats = summary["raw_pool"]["v1"]
    v2_stats = summary["raw_pool"]["v2_extra"]
    comb_stats = summary["raw_pool"]["combined"]
    cur_stats = summary["curated_30k"]
    tiers = cur_stats["tier_counts"]
    lines: list[str] = []

    def add(line: str = "") -> None:
        lines.append(_strip_em_dashes_prose(line))

    def add_verbatim(line: str) -> None:
        lines.append(line)

    add("----------------------------------------------------------------------------------------")
    add("LAPORAN LENGKAP SCRAPING TAMBAHAN (V2 EXTRA) & KURASI DATASET 30.000 BARIS")
    add("----------------------------------------------------------------------------------------")
    add(f"Waktu Pembuatan Laporan : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} WIB")
    add("Judul Resmi Proyek      : Analisis Ketahanan Normalisasi Morfologi-Unicode terhadap")
    add("                          Obfuskasi Teks Komentar Judi Daring: Komparasi TF-IDF")
    add("                          N-Gram, FastText-BiLSTM, dan IndoBERT")
    add("Mata Kuliah             : Pemrosesan Teks (Kode: 4920202030, Gasal 2026/2027)")
    add("Program Studi / Instansi: S1 Sains Data, Universitas Negeri Surabaya (UNESA)")
    add(f"Random Seed Terkunci    : {summary['seed']}")
    add(f"Integritas File V1      : Zero-Overwrite Terjamin ({summary['v1_files_untouched']})")
    add("Mode Integritas Raw     : 100% Verbatim Uncleaned pada kolom raw_text")
    add("")
    add("Artefak Output Tahap V2:")
    add("  1. Skrip Pengumpul & Kurasi : src/01b_scrape_and_curate_v2.py")
    add("  2. Suite Uji Unit V2        : tests/test_v2_curate.py")
    add("  3. Raw Batch Tambahan       : data/raw/raw_youtube_comments_v2_extra.csv")
    add("  4. Log Video Batch Tambahan : data/raw/source_videos_log_v2_extra.csv")
    add("  5. Checkpoint V2            : data/raw/scraping_checkpoint_v2.json")
    add("  6. Dataset Kurasi 30k       : data/interim/youtube_comments_curated_30k_v2.csv")
    add("  7. Log Video Kurasi 30k     : data/interim/source_videos_log_curated_30k_v2.csv")
    add("  8. Ringkasan JSON V2        : outputs/metrics/scraping_summary_v2.json")
    add("  9. Workbook Excel V2        : outputs/metrics/scraping_summary_report_v2.xlsx")
    add(" 10. Laporan Teks V2          : docs/laporan_scraping_dataset_raw_v2.txt")
    add("")
    add("----------------------------------------------------------------------------------------")
    add("BAGIAN 1: KLARIFIKASI JENIS DATA (COMMENT SECTION VS LIVE CHAT)")
    add("----------------------------------------------------------------------------------------")
    add("  - Jenis Data Diambil : KOLOM KOMENTAR PUBLIK YOUTUBE (YouTube Comment Section),")
    add("                         mencakup Top-Level Comment dan Reply comment.")
    add("  - Urutan Pengambilan : Komentar terbaru (SORT_BY_RECENT), batas maks 1.000 per video")
    add("                         pada batch v2_extra (dan 1.500 per video pada batch v1).")
    add("  - BUKAN Live Chat    : Pipeline TIDAK mengambil Live Chat Replay. Untuk video arsip")
    add("                         siaran langsung atau debat live, data tetap ditarik dari")
    add("                         kolom komentar publik di bawah video VOD tersebut.")
    add("")
    add("----------------------------------------------------------------------------------------")
    add("BAGIAN 2: STATISTIK RAW POOL GABUNGAN (V1 + V2_EXTRA)")
    add("----------------------------------------------------------------------------------------")
    add(
        f"  - Batch V1 (Untouched)   : video={_fmt_int(v1_stats['total_videos'])} | "
        f"komentar={_fmt_int(v1_stats['total_comments'])} | "
        f"est_judol={_fmt_int(v1_stats['estimated_judol_hits'])} ({_fmt_float(v1_stats['estimated_judol_pct'])}%) | "
        f"est_obf={_fmt_int(v1_stats['estimated_unicode_obfuscation_hits'])}"
    )
    add(
        f"  - Batch V2 Extra (Baru)  : video={_fmt_int(v2_stats['total_videos'])} | "
        f"komentar={_fmt_int(v2_stats['total_comments'])} | "
        f"est_judol={_fmt_int(v2_stats['estimated_judol_hits'])} ({_fmt_float(v2_stats['estimated_judol_pct'])}%) | "
        f"est_obf={_fmt_int(v2_stats['estimated_unicode_obfuscation_hits'])}"
    )
    add(
        f"  - Total Gabungan Raw Pool: video={_fmt_int(comb_stats['total_videos'])} | "
        f"komentar={_fmt_int(comb_stats['total_comments'])} | "
        f"est_judol={_fmt_int(comb_stats['estimated_judol_hits'])} ({_fmt_float(comb_stats['estimated_judol_pct'])}%) | "
        f"est_obf={_fmt_int(comb_stats['estimated_unicode_obfuscation_hits'])}"
    )
    add(
        f"  - Teks Mentah Unik Raw Pool : {_fmt_int(comb_stats['unique_raw_text_count'])} | "
        f"Duplikat Teks Dipertahankan: {_fmt_int(comb_stats['preserved_duplicate_text_count'])}"
    )
    add("")
    add("----------------------------------------------------------------------------------------")
    add("BAGIAN 3: STRATEGI & STATISTIK DATASET KURASI DETERMINISTIK 30.000 BARIS")
    add("----------------------------------------------------------------------------------------")
    add("Kurasi memakai random.Random(42) untuk menjaga 100% kandidat judol beserta duplikat")
    add("bot dan seluruh hard negative sulit, sambil memangkas filler non-judol berlebih:")
    add(f"  - Total Baris Kurasi Unik (comment_id) : {_fmt_int(cur_stats['total_comments'])}")
    add(f"  - Video Terwakili (>= 1 komentar)      : {_fmt_int(cur_stats['retained_videos_count'])}")
    add(f"    * Top-Level (is_reply=False)         : {_fmt_int(cur_stats['top_level_comments'])}")
    add(f"    * Reply     (is_reply=True)          : {_fmt_int(cur_stats['reply_comments'])}")
    add(f"  - Teks Mentah Unik (raw_text)          : {_fmt_int(cur_stats['unique_raw_text_count'])}")
    add(f"  - Duplikat Teks Bot Dipertahankan Utuh : {_fmt_int(cur_stats['preserved_duplicate_text_count'])}")
    add(f"  - Baris Mengandung ZWSP (\\u200b)       : {_fmt_int(cur_stats['zwsp_rows'])}")
    add(f"  - Baris Mengandung Non-ASCII / Emoji   : {_fmt_int(cur_stats['non_ascii_rows'])}")
    add(f"  - Komentar Pendek (1-5 karakter)       : {_fmt_int(cur_stats['short_1_to_5_rows'])}")
    add(
        f"  - Komentar Likes > 0                   : {_fmt_int(cur_stats['likes_positive_rows'])} "
        f"(maks={_fmt_int(cur_stats['max_likes'])}, rata-rata={_fmt_float(cur_stats['mean_likes'])})"
    )
    clen = cur_stats["char_length_stats"]
    wlen = cur_stats["word_count_stats"]
    add(
        f"  - Panjang Karakter : min={clen['min']}, Q1={_fmt_float(clen['q1'])}, "
        f"median={_fmt_float(clen['median'])}, mean={_fmt_float(clen['mean'])}, "
        f"Q3={_fmt_float(clen['q3'])}, P95={_fmt_float(clen['p95'])}, maks={_fmt_int(clen['max'])}"
    )
    add(
        f"  - Jumlah Kata      : min={wlen['min']}, Q1={_fmt_float(wlen['q1'])}, "
        f"median={_fmt_float(wlen['median'])}, mean={_fmt_float(wlen['mean'])}, "
        f"Q3={_fmt_float(wlen['q3'])}, P95={_fmt_float(wlen['p95'])}, maks={_fmt_int(wlen['max'])}"
    )
    add("")
    add("Rincian Partisi Tier Kurasi (seed=42):")
    add(f"  - Tier 1 (Kandidat Judol, 100% dipertahankan)            : {_fmt_int(tiers['tier1_judol'])} ({_fmt_float(cur_stats['estimated_judol_pct'])}%)")
    add(f"  - Tier 2A (Hard Negatives: keyword/Unicode/homoglyph)    : {_fmt_int(tiers['tier2a_hard_neg_keywords_or_unicode'])}")
    add(f"  - Tier 2B (Hard Negatives: reply ZWSP + @username)       : {_fmt_int(tiers['tier2b_hard_neg_zwsp_replies'])}")
    add(f"  - Tier 3 (Komentar reguler, stratified sampling domain)  : {_fmt_int(tiers['tier3_regular_stratified'])}")
    add("")
    add("Rincian Teknik Obfuskasi pada Dataset Kurasi 30k:")
    for tech, cnt in sorted(cur_stats["obfuscation_type_counts"].items(), key=lambda x: (-x[1], x[0])):
        add(f"  - {tech:<20}: {_fmt_int(cnt)}")
    add("")
    add("Perbandingan Distribusi Domain (Raw Pool Gabungan vs Kurasi 30k):")
    for dom in sorted(set(comb_stats["domain_breakdown"]) | set(cur_stats["domain_breakdown"])):
        r_d = comb_stats["domain_breakdown"].get(dom, {"videos": 0, "comments": 0, "judol_hits": 0, "obfuscation_hits": 0})
        c_d = cur_stats["domain_breakdown"].get(dom, {"videos": 0, "comments": 0, "judol_hits": 0, "obfuscation_hits": 0})
        add(
            f"  - {dom:<30} | Raw: vid={r_d['videos']:>3} kom={_fmt_int(r_d['comments']):>6} judol={r_d['judol_hits']:>4} "
            f"| 30k: vid={c_d['videos']:>3} kom={_fmt_int(c_d['comments']):>6} judol={c_d['judol_hits']:>4}"
        )
    add("")
    add("Top 20 Nama Situs Judol Aktif pada Dataset Kurasi 30k:")
    add("  " + ", ".join(f"{item['site']} ({item['count']})" for item in summary["top_discovered_sites"]))
    add("")
    add("----------------------------------------------------------------------------------------")
    add(f"BAGIAN 4: DAFTAR VIDEO BATCH V2 EXTRA ({len(v2_extra_videos)} VIDEO BARU)")
    add("----------------------------------------------------------------------------------------")
    for idx, v in enumerate(v2_extra_videos, start=1):
        vid = v["video_id"]
        rs = raw_video_stats.get(vid, {"comments": 0, "judol": 0, "obf": 0, "replies": 0})
        cs = curated_video_stats.get(vid, {"comments": 0, "judol": 0, "obf": 0, "replies": 0})
        add(f"[{idx:03d}] Video ID : {vid} ({v['discovery_source']} | {v['domain_category']})")
        add_verbatim(f"      Judul    : {v['video_title']}")
        add_verbatim(f"      Channel  : {v['channel_name']} | Tgl: {v['publish_date']} | Views: {_fmt_int(int(v.get('view_count') or 0))}")
        add(f"      Link URL : {v['video_url']}")
        add(
            f"      Raw/30k  : Raw={rs['comments']} (Judol={rs['judol']}, Obf={rs['obf']}) | "
            f"Kurasi30k={cs['comments']} (Judol={cs['judol']}, Obf={cs['obf']})"
        )
        add("----------------------------------------------------------------------------------------")
    add("")
    add(f"BAGIAN 5: RINGKASAN SEMUA {len(curated_video_rows)} VIDEO DALAM DATASET KURASI 30K")
    add("----------------------------------------------------------------------------------------")
    for idx, v in enumerate(curated_video_rows, start=1):
        vid = v["video_id"]
        batch_tag = "v1" if vid in v1_video_ids else "v2_extra"
        add(
            f"[{idx:03d}] {vid} [{batch_tag} | {v['discovery_source']} | {v['domain_category']}] "
            f"kom30k={v['comments_scraped']} judol={v['estimated_judol_hits']} obf={v['estimated_unicode_obfuscation_hits']} | "
            f"{v['video_url']}"
        )
        add_verbatim(f"      {v['channel_name']} | {v['video_title']}")
    add("")
    add("----------------------------------------------------------------------------------------")
    add("BAGIAN 6: SAMPEL VERBATIM KOMENTAR (OBFUSKASI, HARD NEGATIVE, & DUPLIKAT BOT)")
    add("----------------------------------------------------------------------------------------")
    top_samples = _select_unique_obfuscated_samples(curated_obf_candidates, limit=15)
    for idx, s in enumerate(top_samples, start=1):
        meta = video_meta_by_id.get(s["video_id"], {})
        add(
            f"[J-{idx:02d}] {s['comment_id']} | {s['video_id']} | {s['domain_category']} | "
            f"obf={s['obfuscation_types']} | situs={s['matched_sites']}"
        )
        add(f"       Link: {canonical_video_url(s['video_id'])} | Channel: {meta.get('channel_name', '')}")
        add_verbatim(f"       Verbatim: {s['raw_text']!r}")

    add("")
    add("--- Sampel Hard Negatives Non-Judol yang Dipertahankan di Kurasi 30k ---")
    hard_neg_shown: list[tuple[str, dict[str, str]]] = []
    checks = [
        ("Slang 'gacor' bola/gaming", lambda t, a: not a["is_judol_candidate"] and bool(re.search(r"(?i)\bgacor\b", t))),
        ("Entitas sah 'Sport77'", lambda t, a: not a["is_judol_candidate"] and "sport77" in t.lower()),
        ("Klub bola 'Dewa United'", lambda t, a: not a["is_judol_candidate"] and "dewa united" in t.lower()),
        ("Parodi 'Salat24434' / anti-judol", lambda t, a: not a["is_judol_candidate"] and ("salat" in a["normalized_text"] or "bot judol" in t.lower())),
        ("Font gaya user normal", lambda t, a: not a["is_judol_candidate"] and a["has_unicode_styling"]),
        ("Reply ZWSP \\u200b + @username", lambda t, a: not a["is_judol_candidate"] and _is_zwsp_reply(t)),
    ]
    used_hn_ids: set[str] = set()
    for label, pred in checks:
        for r in curated_rows:
            cid = r.get("comment_id", "")
            if cid in used_hn_ids:
                continue
            a = analyze_comment_in_memory(r.get("raw_text", ""))
            if pred(r.get("raw_text", ""), a):
                used_hn_ids.add(cid)
                hard_neg_shown.append((label, r))
                break
    for idx, (label, r) in enumerate(hard_neg_shown, start=1):
        add(f"[HN-{idx:02d}] {label} | {r['comment_id']} | {r['video_id']} | {r['domain_category']}")
        add_verbatim(f"        Verbatim: {r['raw_text']!r}")

    add("")
    add("--- Sampel Duplikat Teks Identik Lintas comment_id yang Dipertahankan ---")
    text_groups: dict[str, list[dict[str, str]]] = {}
    for r in curated_rows:
        t = r.get("raw_text", "")
        if analyze_comment_in_memory(t)["is_judol_candidate"]:
            text_groups.setdefault(t, []).append(r)
    dup_groups = sorted(
        [(t, grp) for t, grp in text_groups.items() if len(grp) >= 2],
        key=lambda x: (-len(x[1]), x[0]),
    )[:5]
    for idx, (t, grp) in enumerate(dup_groups, start=1):
        sample_cids = ", ".join(f"{g['comment_id']}@{g['video_id']}" for g in grp[:3])
        add(f"[DUP-{idx:02d}] Muncul {len(grp)} baris identik | contoh: {sample_cids}")
        add_verbatim(f"         Verbatim: {t!r}")

    add("")
    add("----------------------------------------------------------------------------------------")
    add("AKHIR LAPORAN V2")
    add("----------------------------------------------------------------------------------------")
    return "\n".join(lines) + "\n"


def curate_and_report_v2(
    v1_comments_csv: Path,
    v1_videos_csv: Path,
    v2_comments_csv: Path,
    v2_videos_csv: Path,
    curated_comments_csv: Path,
    curated_videos_csv: Path,
    summary_json_path: Path,
    summary_xlsx_path: Path,
    report_txt_path: Path,
    target_curated_rows: int = 30000,
) -> dict[str, Any]:
    v1_comments = _read_csv_rows(v1_comments_csv)
    v2_comments = _read_csv_rows(v2_comments_csv)
    v1_videos = _read_csv_rows(v1_videos_csv)
    v2_videos = _read_csv_rows(v2_videos_csv)

    v1_video_ids = {v.get("video_id", "") for v in v1_videos if v.get("video_id")}
    all_videos_ordered: list[dict[str, str]] = []
    video_meta_by_id: dict[str, dict[str, str]] = {}
    for v in v1_videos + v2_videos:
        vid = v.get("video_id", "")
        if vid and vid not in video_meta_by_id:
            video_meta_by_id[vid] = v
            all_videos_ordered.append(v)

    merged_comments: list[dict[str, str]] = []
    seen_cids: set[str] = set()
    for r in v1_comments + v2_comments:
        cid = r.get("comment_id", "")
        if cid and cid not in seen_cids:
            seen_cids.add(cid)
            merged_comments.append(r)

    analyses: dict[str, dict[str, Any]] = {}
    tier1: list[dict[str, str]] = []
    subtier_2a_pool: list[dict[str, str]] = []
    subtier_2b_pool: list[dict[str, str]] = []
    tier3_by_domain: dict[str, list[dict[str, str]]] = {}

    for row in merged_comments:
        cid = row.get("comment_id", "")
        raw_text = row.get("raw_text", "")
        res = analyze_comment_in_memory(raw_text)
        analyses[cid] = res
        if res["is_judol_candidate"]:
            tier1.append(row)
        elif _is_hard_negative_2a(raw_text, res):
            subtier_2a_pool.append(row)
        elif _is_zwsp_reply(raw_text):
            subtier_2b_pool.append(row)
        else:
            dom = row.get("domain_category", "") or video_meta_by_id.get(
                row.get("video_id", ""), {}
            ).get("domain_category", "") or "Umum / Snowball"
            tier3_by_domain.setdefault(dom, []).append(row)

    rng = random.Random(SEED)

    subtier_2a_sorted = sorted(subtier_2a_pool, key=lambda r: r.get("comment_id", ""))
    subtier_2a_cap = min(4500, max(0, target_curated_rows - len(tier1)))
    if len(subtier_2a_sorted) > subtier_2a_cap:
        tier2a = rng.sample(subtier_2a_sorted, subtier_2a_cap)
    else:
        tier2a = subtier_2a_sorted

    subtier_2b_sorted = sorted(subtier_2b_pool, key=lambda r: r.get("comment_id", ""))
    subtier_2b_cap = min(2000, max(0, target_curated_rows - len(tier1) - len(tier2a)))
    if len(subtier_2b_sorted) > subtier_2b_cap:
        tier2b = rng.sample(subtier_2b_sorted, subtier_2b_cap)
    else:
        tier2b = subtier_2b_sorted

    tier3_budget = max(0, target_curated_rows - len(tier1) - len(tier2a) - len(tier2b))
    tier3 = _proportional_domain_sample(tier3_by_domain, tier3_budget, rng)

    selected_cids = {r.get("comment_id", "") for r in (tier1 + tier2a + tier2b + tier3)}
    curated_rows = [r for r in merged_comments if r.get("comment_id", "") in selected_cids]

    _write_csv_rows(curated_comments_csv, RAW_COMMENTS_COLUMNS, curated_rows)

    v1_stats = _compute_corpus_stats(v1_comments, video_meta_by_id, v1_videos)
    v2_stats = _compute_corpus_stats(v2_comments, video_meta_by_id, v2_videos)
    comb_stats = _compute_corpus_stats(merged_comments, video_meta_by_id, all_videos_ordered)

    curated_vid_ids = {r.get("video_id", "") for r in curated_rows if r.get("video_id")}
    curated_videos_meta = [v for v in all_videos_ordered if v.get("video_id", "") in curated_vid_ids]
    cur_stats = _compute_corpus_stats(curated_rows, video_meta_by_id, curated_videos_meta)

    curated_video_rows: list[dict[str, Any]] = []
    enriched_curated_videos: list[dict[str, Any]] = []
    for v in curated_videos_meta:
        vid = v.get("video_id", "")
        vs = cur_stats["video_stats"].get(vid, {"comments": 0, "judol": 0, "obf": 0})
        row_out = {
            "video_id": vid,
            "video_url": v.get("video_url", ""),
            "video_title": v.get("video_title", ""),
            "channel_name": v.get("channel_name", ""),
            "domain_category": v.get("domain_category", ""),
            "discovery_source": v.get("discovery_source", ""),
            "publish_date": v.get("publish_date", ""),
            "view_count": int(v.get("view_count") or 0),
            "comments_scraped": vs["comments"],
            "estimated_judol_hits": vs["judol"],
            "estimated_unicode_obfuscation_hits": vs["obf"],
            "scraped_at": v.get("scraped_at", ""),
        }
        curated_video_rows.append(row_out)
        enriched_curated_videos.append(row_out)

    _write_csv_rows(curated_videos_csv, SOURCE_VIDEOS_COLUMNS, curated_video_rows)

    top_10_videos = sorted(
        enriched_curated_videos,
        key=lambda x: (-x["estimated_judol_hits"], -x["comments_scraped"], x["video_id"]),
    )[:10]

    obfuscated_samples = _select_unique_obfuscated_samples(cur_stats["obf_candidates"], limit=10)
    sanitized_samples = [
        {
            "comment_id": s["comment_id"],
            "video_id": s["video_id"],
            "domain_category": s["domain_category"],
            "obfuscation_types": s["obfuscation_types"],
            "matched_sites": s["matched_sites"],
            "raw_text": s["raw_text"],
        }
        for s in obfuscated_samples
    ]

    summary: dict[str, Any] = {
        "seed": SEED,
        "generated_at": utc_now_iso(),
        "v1_files_untouched": True,
        "raw_pool": {
            "v1": {
                "total_videos": len(v1_videos),
                "total_comments": v1_stats["total_comments"],
                "unique_raw_text_count": v1_stats["unique_raw_text_count"],
                "preserved_duplicate_text_count": v1_stats["preserved_duplicate_text_count"],
                "estimated_judol_hits": v1_stats["estimated_judol_hits"],
                "estimated_judol_pct": v1_stats["estimated_judol_pct"],
                "estimated_unicode_obfuscation_hits": v1_stats["estimated_unicode_obfuscation_hits"],
                "domain_breakdown": v1_stats["domain_breakdown"],
            },
            "v2_extra": {
                "total_videos": len(v2_videos),
                "total_comments": v2_stats["total_comments"],
                "unique_raw_text_count": v2_stats["unique_raw_text_count"],
                "preserved_duplicate_text_count": v2_stats["preserved_duplicate_text_count"],
                "estimated_judol_hits": v2_stats["estimated_judol_hits"],
                "estimated_judol_pct": v2_stats["estimated_judol_pct"],
                "estimated_unicode_obfuscation_hits": v2_stats["estimated_unicode_obfuscation_hits"],
                "domain_breakdown": v2_stats["domain_breakdown"],
            },
            "combined": {
                "total_videos": len(all_videos_ordered),
                "total_comments": comb_stats["total_comments"],
                "unique_raw_text_count": comb_stats["unique_raw_text_count"],
                "preserved_duplicate_text_count": comb_stats["preserved_duplicate_text_count"],
                "estimated_judol_hits": comb_stats["estimated_judol_hits"],
                "estimated_judol_pct": comb_stats["estimated_judol_pct"],
                "estimated_unicode_obfuscation_hits": comb_stats["estimated_unicode_obfuscation_hits"],
                "obfuscation_type_counts": comb_stats["obfuscation_type_counts"],
                "discovery_source_breakdown": comb_stats["discovery_source_breakdown"],
                "domain_breakdown": comb_stats["domain_breakdown"],
            },
        },
        "curated_30k": {
            "target_curated_rows": target_curated_rows,
            "retained_videos_count": len(curated_video_rows),
            "total_comments": cur_stats["total_comments"],
            "top_level_comments": cur_stats["top_level_comments"],
            "reply_comments": cur_stats["reply_comments"],
            "unique_raw_text_count": cur_stats["unique_raw_text_count"],
            "preserved_duplicate_text_count": cur_stats["preserved_duplicate_text_count"],
            "zwsp_rows": cur_stats["zwsp_rows"],
            "non_ascii_rows": cur_stats["non_ascii_rows"],
            "short_1_to_5_rows": cur_stats["short_1_to_5_rows"],
            "likes_positive_rows": cur_stats["likes_positive_rows"],
            "max_likes": cur_stats["max_likes"],
            "mean_likes": cur_stats["mean_likes"],
            "char_length_stats": cur_stats["char_length_stats"],
            "word_count_stats": cur_stats["word_count_stats"],
            "estimated_judol_hits": cur_stats["estimated_judol_hits"],
            "estimated_judol_pct": cur_stats["estimated_judol_pct"],
            "estimated_unicode_obfuscation_hits": cur_stats["estimated_unicode_obfuscation_hits"],
            "obfuscation_pct": cur_stats["obfuscation_pct"],
            "obfuscation_type_counts": cur_stats["obfuscation_type_counts"],
            "tier_counts": {
                "tier1_judol": len(tier1),
                "tier2a_hard_neg_keywords_or_unicode": len(tier2a),
                "tier2b_hard_neg_zwsp_replies": len(tier2b),
                "tier3_regular_stratified": len(tier3),
            },
            "discovery_source_breakdown": cur_stats["discovery_source_breakdown"],
            "domain_breakdown": cur_stats["domain_breakdown"],
        },
        "top_10_videos": top_10_videos,
        "top_discovered_sites": cur_stats["top_discovered_sites"],
        "obfuscated_samples": sanitized_samples,
    }

    summary_json_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    _write_v2_workbook(summary, curated_video_rows, summary_xlsx_path)

    report_txt_path.parent.mkdir(parents=True, exist_ok=True)
    report_text = _build_indonesian_report_v2(
        summary=summary,
        curated_rows=curated_rows,
        curated_video_rows=curated_video_rows,
        v2_extra_videos=v2_videos,
        video_meta_by_id=video_meta_by_id,
        v1_video_ids=v1_video_ids,
        curated_video_stats=cur_stats["video_stats"],
        raw_video_stats=comb_stats["video_stats"],
        curated_obf_candidates=cur_stats["obf_candidates"],
    )
    report_txt_path.write_text(report_text, encoding="utf-8")

    _print_v2_summary(summary)
    return summary


def _print_v2_summary(summary: dict[str, Any]) -> None:
    comb = summary["raw_pool"]["combined"]
    v1_s = summary["raw_pool"]["v1"]
    v2_s = summary["raw_pool"]["v2_extra"]
    cur = summary["curated_30k"]
    tiers = cur["tier_counts"]
    print("\n--- V2 SCRAPING & 30K CURATION SUMMARY ---")
    print(f"Seed: {summary['seed']} | v1_files_untouched={summary['v1_files_untouched']}")
    print(
        f"Raw Pool v1: {v1_s['total_videos']} videos, {v1_s['total_comments']} comments, "
        f"{v1_s['estimated_judol_hits']} judol ({v1_s['estimated_judol_pct']:.2f}%)"
    )
    print(
        f"Raw Pool v2_extra: {v2_s['total_videos']} videos, {v2_s['total_comments']} comments, "
        f"{v2_s['estimated_judol_hits']} judol ({v2_s['estimated_judol_pct']:.2f}%)"
    )
    print(
        f"Combined Raw Pool: {comb['total_videos']} videos, {comb['total_comments']} comments, "
        f"{comb['estimated_judol_hits']} judol ({comb['estimated_judol_pct']:.2f}%)"
    )
    print(
        f"Curated 30k: {cur['total_comments']} unique comment_id across {cur['retained_videos_count']} videos | "
        f"unique raw_text={cur['unique_raw_text_count']} | dup_text_rows={cur['preserved_duplicate_text_count']} | "
        f"judol={cur['estimated_judol_hits']} ({cur['estimated_judol_pct']:.2f}%) | "
        f"obf={cur['estimated_unicode_obfuscation_hits']} ({cur['obfuscation_pct']:.2f}%)"
    )
    print(
        f"Tiers: tier1={tiers['tier1_judol']}, tier2a={tiers['tier2a_hard_neg_keywords_or_unicode']}, "
        f"tier2b={tiers['tier2b_hard_neg_zwsp_replies']}, tier3={tiers['tier3_regular_stratified']}"
    )
    print("Curated Domain Breakdown:")
    for dom, d in cur["domain_breakdown"].items():
        print(
            f"  - {dom}: videos={d['videos']}, comments={d['comments']}, "
            f"judol={d['judol_hits']}, obf={d['obfuscation_hits']}"
        )
    print("Top 10 Curated Videos:")
    for idx, v in enumerate(summary["top_10_videos"], start=1):
        print(
            f"  {idx}. {v['video_id']} [{v['domain_category']}] "
            f"comments={v['comments_scraped']} judol={v['estimated_judol_hits']} "
            f"obf={v['estimated_unicode_obfuscation_hits']} | {v['channel_name']} - {v['video_title'][:55]}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="High-yield incremental YouTube scrape (v2_extra) and deterministic 30,000-row curation."
    )
    parser.add_argument("--target-total-judol", type=int, default=3150)
    parser.add_argument("--target-curated-rows", type=int, default=30000)
    parser.add_argument("--max-new-videos", type=int, default=100)
    parser.add_argument("--max-comments-per-video", type=int, default=1000)
    parser.add_argument("--min-comments", type=int, default=50)
    parser.add_argument("--curate-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    random.seed(SEED)
    args = parse_args(argv)

    if not args.curate_only:
        run_stage_a_scrape(
            v1_comments_csv=V1_COMMENTS_CSV,
            v1_videos_csv=V1_VIDEOS_CSV,
            v1_checkpoint_path=V1_CHECKPOINT_JSON,
            v2_comments_csv=V2_COMMENTS_CSV,
            v2_videos_csv=V2_VIDEOS_CSV,
            v2_checkpoint_path=V2_CHECKPOINT_JSON,
            target_total_judol=args.target_total_judol,
            max_new_videos=args.max_new_videos,
            max_comments_per_video=args.max_comments_per_video,
            min_comments=args.min_comments,
        )

    curate_and_report_v2(
        v1_comments_csv=V1_COMMENTS_CSV,
        v1_videos_csv=V1_VIDEOS_CSV,
        v2_comments_csv=V2_COMMENTS_CSV,
        v2_videos_csv=V2_VIDEOS_CSV,
        curated_comments_csv=CURATED_COMMENTS_CSV,
        curated_videos_csv=CURATED_VIDEOS_CSV,
        summary_json_path=V2_SUMMARY_JSON,
        summary_xlsx_path=V2_SUMMARY_XLSX,
        report_txt_path=V2_REPORT_TXT,
        target_curated_rows=args.target_curated_rows,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
