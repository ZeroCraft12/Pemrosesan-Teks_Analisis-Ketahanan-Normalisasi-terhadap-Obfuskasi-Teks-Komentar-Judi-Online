import csv
import importlib.util
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRAPER_PATH = PROJECT_ROOT / "src" / "01_scrape_youtube_raw.py"


def _load_scraper_module():
    spec = importlib.util.spec_from_file_location("scrape_youtube_raw", SCRAPER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


scraper = _load_scraper_module()


def test_seed_urls_extract_17_distinct_11_char_ids():
    assert len(scraper.SEED_VIDEOS) == 17
    ids = [scraper.extract_video_id(item["url"]) for item in scraper.SEED_VIDEOS]
    assert len(set(ids)) == 17
    for vid in ids:
        assert len(vid) == 11
        assert scraper.canonical_video_url(vid) == f"https://www.youtube.com/watch?v={vid}"


@pytest.mark.parametrize(
    "url,expected_id",
    [
        ("https://youtu.be/3hHWZArseh4?si=jPiV60efyccOeSIz", "3hHWZArseh4"),
        ("https://www.youtube.com/watch?v=qlFdJIFXXc8&t=45s", "qlFdJIFXXc8"),
        ("https://www.youtube.com/live/qlFdJIFXXc8?si=moEaPwgW596Cr05B", "qlFdJIFXXc8"),
        ("https://www.youtube.com/shorts/sMnU51EBA6Q?feature=share", "sMnU51EBA6Q"),
    ],
)
def test_extract_video_id_url_formats(url, expected_id):
    assert scraper.extract_video_id(url) == expected_id


@pytest.mark.parametrize(
    "votes,expected",
    [
        (0, 0),
        (42, 42),
        ("", 0),
        (None, 0),
        ("1.2K", 1200),
        ("3,4 rb", 3400),
        ("3,4\xa0rb", 3400),
        ("1.5M", 1500000),
        ("2 jt", 2000000),
        ("1,234", 1234),
        ("1.234", 1234),
        ("510", 510),
    ],
)
def test_parse_likes_count(votes, expected):
    assert scraper.parse_likes_count(votes) == expected


@pytest.mark.parametrize(
    "text,expected_flag_keys,expected_site",
    [
        ("❤️ 𝑴0𝑵𝑨4𝑫 ❤︎", ["has_unicode_styling", "has_leetspeak"], "MONA4D"),
        ("di🄿🅄🄻🄰🅄777", ["has_unicode_styling", "has_camelcase_merge"], "PULAU777"),
        ("𝐷𝑂Я𝑨77", ["has_unicode_styling", "has_homoglyph"], "DORA77"),
        ("pasτi", ["has_homoglyph"], None),
        ("🅿🆄🅻🅰🆄777", ["has_unicode_styling"], "PULAU777"),
        ("PU LA U 7 7 7", ["has_space_split"], "PULAU777"),
        ("P u  l a u7  7 7", ["has_space_split"], "PULAU777"),
        ("PU LA U777", ["has_space_split"], "PULAU777"),
        ("GAmpangMenang MainDiPuLau777", ["has_camelcase_merge"], "PULAU777"),
        ("MantappPulau777", ["has_camelcase_merge"], "PULAU777"),
        ("BandarPulau777", ["has_camelcase_merge"], "PULAU777"),
        ("03:40 Viewers-nya loyal ban get ke ⭐ 𝗦𝗜𝗔𝗣𝟰𝟲 ⭐", ["has_unicode_styling"], "SIAP46"),
        ("17:22 Satu kata buat ⭐ 𝗦 𝗜𝗔𝗣𝟰𝟲 ⭐: KEREN!", ["has_unicode_styling", "has_space_split"], "SIAP46"),
        ("P͟͟U͟͟L͟͟A͟͟U͟͟W͟͟I͟͟N͟͟", ["has_combining_marks"], "PULAUWIN"),
        ("P͓̽U͓̽L͓̽A͓̽U͓̽W͓̽I͓̽N͓̽", ["has_combining_marks"], "PULAUWIN"),
        ("𝐏/𝐔/𝐋/𝐀/𝐔/𝐖/𝐈/𝐍", ["has_unicode_styling", "has_separator_split"], "PULAUWIN"),
        ("Ｐ ＵＬ 4 Ｕ Ｗ 1 Ｎ", ["has_unicode_styling", "has_space_split", "has_leetspeak"], "PULAUWIN"),
        ("D𝐸𝐖𝐴𝐃𝙊𝐑𝘈", ["has_unicode_styling"], "DEWADORA"),
        ("D𝐸𝐖𝐴𝐃𝙊𝐑𝘈menyediakan pengalaman daring", ["has_unicode_styling"], "DEWADORA"),
        ("𝑲 𝑶 𝑰 𝑺 𝑳 𝑶 𝑻", ["has_unicode_styling", "has_space_split"], "KOISLOT"),
        ("BOWO⑦𝟳", ["has_unicode_styling"], "BOWO77"),
        ("PULAU    777", ["has_space_split"], "PULAU777"),
        ("ρüℓAυ𝟩7𝟳", ["has_unicode_styling", "has_homoglyph", "has_camelcase_merge"], "PULAU777"),
        ("𝘽𝙀 𝙍𝙆𝘼𝙃99", ["has_unicode_styling", "has_space_split"], "BERKAH99"),
        ("𝗣𝗨 𝗟𝗔𝗨𝗪𝗜𝗡", ["has_unicode_styling", "has_space_split"], "PULAUWIN"),
        ("𝐏𝐔𝐋𝐀 𝐔𝐖𝐈𝐍", ["has_unicode_styling", "has_space_split"], "PULAUWIN"),
    ],
)
def test_monitor_positives_and_obfuscation_flags(text, expected_flag_keys, expected_site):
    res = scraper.analyze_comment_in_memory(text)
    assert res["is_judol_candidate"] is True, f"Expected positive for {text!r}, got {res}"
    assert res["has_obfuscation"] is True
    for key in expected_flag_keys:
        assert res[key] is True, f"Expected {key}=True for {text!r}, got {res}"
    if expected_site is not None:
        assert expected_site in res["matched_sites"], f"Expected {expected_site} in {res['matched_sites']}"


@pytest.mark.parametrize(
    "text,expected_site",
    [
        ("PULAU777atas", "PULAU777"),
        ("TOPSLOT118", "TOPSLOT118"),
        ("SUHU328", "SUHU328"),
        ("HOKIBOS898", "HOKIBOS898"),
    ],
)
def test_monitor_plain_extended_sites(text, expected_site):
    res = scraper.analyze_comment_in_memory(text)
    assert res["is_judol_candidate"] is True, f"Expected positive for {text!r}, got {res}"
    assert expected_site in res["matched_sites"]


def test_seven_not_converted_to_t_in_site_tails():
    dora_res = scraper.analyze_comment_in_memory("𝐷𝑂Я𝑨77")
    assert "dora77" in dora_res["normalized_space_merged"]
    assert "dorat" not in dora_res["normalized_space_merged"]
    assert "DORA77" in dora_res["matched_sites"]

    pulau_res = scraper.analyze_comment_in_memory("🅿🆄🅻🅰🆄777")
    assert "pulau777" in pulau_res["normalized_space_merged"]
    assert "pulaut" not in pulau_res["normalized_space_merged"]
    assert "PULAU777" in pulau_res["matched_sites"]


@pytest.mark.parametrize(
    "text",
    [
        "@user\u200b halo bang videonya seru",
        "pemain timnas gacor banget menang terus",
        "nonton channel Sport77 selalu seru",
        "𝙂𝙖𝙠 𝙨𝙞𝙖² nonton ini",
        "banyak banget bot judol di kolom komentar",
        "Pengen kaya? Ayo usaha dan jangan lupa ke masjid untuk Ｓａｌａｔ２４４３４",
        "Dewa United main bagus banget lawan Persija",
        "@oraetlaborachanel88 setuju banget bang",
        "CONGRATULATIONS BTR JUARA MPL ID S17",
    ],
)
def test_monitor_negatives(text):
    res = scraper.analyze_comment_in_memory(text)
    assert res["is_judol_candidate"] is False, f"Expected negative for {text!r}, got {res}"
    assert res["is_obfuscated_judol"] is False


def test_zwsp_and_superscript_and_flag_exclusions():
    reply_res = scraper.analyze_comment_in_memory("@user\u200b halo bang videonya seru")
    assert reply_res["has_unicode_styling"] is False
    assert reply_res["has_homoglyph"] is False
    assert reply_res["has_space_split"] is False

    sup_res = scraper.analyze_comment_in_memory("Gak sia² nonton ini")
    assert sup_res["has_unicode_styling"] is False
    assert sup_res["is_judol_candidate"] is False

    flag_res = scraper.analyze_comment_in_memory("🇮🇩 Mantap timnas Indonesia")
    assert flag_res["has_unicode_styling"] is False
    assert flag_res["is_judol_candidate"] is False

    anti_with_site = scraper.analyze_comment_in_memory("banyak bot judol tapi cek PULAU777 aman")
    assert anti_with_site["is_judol_candidate"] is True


def test_csv_utf8_sig_roundtrip_and_comment_id_only_dedup(tmp_path):
    csv_path = tmp_path / "raw_youtube_comments.csv"
    seen_ids = set()

    sample_text_1 = "@user\u200b❤️ 𝑴0𝑵𝑨4𝑫 ❤︎\n𝐷𝑂Я𝑨77 pasτi\nbaris ketiga"
    sample_text_2 = "Komentar spam identik dari bot berbeda"

    rows_batch_1 = [
        {
            "comment_id": "cid_001",
            "video_id": "3hHWZArseh4",
            "video_url": "https://www.youtube.com/watch?v=3hHWZArseh4",
            "channel_name": "Oura",
            "domain_category": "Gaming Esports",
            "author_name": "BotA",
            "published_time_text": "1 hour ago",
            "likes_count": 3,
            "is_reply": True,
            "raw_text": sample_text_1,
            "scraped_at": "2026-11-22T00:00:00+00:00",
        },
        {
            "comment_id": "cid_002",
            "video_id": "3hHWZArseh4",
            "video_url": "https://www.youtube.com/watch?v=3hHWZArseh4",
            "channel_name": "Oura",
            "domain_category": "Gaming Esports",
            "author_name": "BotB",
            "published_time_text": "2 hours ago",
            "likes_count": 0,
            "is_reply": False,
            "raw_text": sample_text_2,
            "scraped_at": "2026-11-22T00:00:01+00:00",
        },
    ]
    written_1 = scraper.append_comments_to_csv(csv_path, rows_batch_1, seen_ids)
    assert len(written_1) == 2

    rows_batch_2 = [
        {
            "comment_id": "cid_002",
            "video_id": "3hHWZArseh4",
            "video_url": "https://www.youtube.com/watch?v=3hHWZArseh4",
            "channel_name": "Oura",
            "domain_category": "Gaming Esports",
            "author_name": "BotB",
            "published_time_text": "2 hours ago",
            "likes_count": 0,
            "is_reply": False,
            "raw_text": sample_text_2,
            "scraped_at": "2026-11-22T00:00:02+00:00",
        },
        {
            "comment_id": "cid_003",
            "video_id": "y5DaCw0yzgI",
            "video_url": "https://www.youtube.com/watch?v=y5DaCw0yzgI",
            "channel_name": "Oura",
            "domain_category": "Gaming Esports",
            "author_name": "BotC",
            "published_time_text": "3 hours ago",
            "likes_count": 1,
            "is_reply": False,
            "raw_text": sample_text_2,
            "scraped_at": "2026-11-22T00:00:03+00:00",
        },
    ]
    written_2 = scraper.append_comments_to_csv(csv_path, rows_batch_2, seen_ids)
    assert len(written_2) == 1
    assert written_2[0]["comment_id"] == "cid_003"

    raw_bytes = csv_path.read_bytes()
    assert raw_bytes.startswith(b"\xef\xbb\xbf")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == scraper.RAW_COMMENTS_COLUMNS
        loaded = list(reader)

    assert len(loaded) == 3
    assert [r["comment_id"] for r in loaded] == ["cid_001", "cid_002", "cid_003"]
    assert loaded[0]["raw_text"] == sample_text_1
    assert "\u200b" in loaded[0]["raw_text"]
    assert loaded[1]["raw_text"] == sample_text_2
    assert loaded[2]["raw_text"] == sample_text_2

    reloaded_seen = scraper.load_seen_comment_ids(csv_path)
    assert reloaded_seen == {"cid_001", "cid_002", "cid_003"}


def test_checkpoint_atomic_and_report_generation(tmp_path):
    from openpyxl import load_workbook

    comments_csv = tmp_path / "raw_youtube_comments.csv"
    videos_csv = tmp_path / "source_videos_log.csv"
    ckpt_path = tmp_path / "scraping_checkpoint.json"
    summary_json = tmp_path / "scraping_summary.json"
    summary_xlsx = tmp_path / "scraping_summary_report.xlsx"

    seen = set()
    rows = [
        {
            "comment_id": "c1",
            "video_id": "3hHWZArseh4",
            "video_url": "https://www.youtube.com/watch?v=3hHWZArseh4",
            "channel_name": "Oura",
            "domain_category": "Gaming Esports",
            "author_name": "U1",
            "published_time_text": "1h ago",
            "likes_count": 2,
            "is_reply": False,
            "raw_text": "❤️ 𝑴0𝑵𝑨4𝑫 ❤︎ gacor",
            "scraped_at": "2026-11-22T00:00:00+00:00",
        },
        {
            "comment_id": "c2",
            "video_id": "3hHWZArseh4",
            "video_url": "https://www.youtube.com/watch?v=3hHWZArseh4",
            "channel_name": "Oura",
            "domain_category": "Gaming Esports",
            "author_name": "U2",
            "published_time_text": "2h ago",
            "likes_count": 0,
            "is_reply": True,
            "raw_text": "@U1\u200b mantap bang videonya",
            "scraped_at": "2026-11-22T00:00:01+00:00",
        },
    ]
    scraper.append_comments_to_csv(comments_csv, rows, seen)
    scraper.append_video_log_to_csv(
        videos_csv,
        {
            "video_id": "3hHWZArseh4",
            "video_url": "https://www.youtube.com/watch?v=3hHWZArseh4",
            "video_title": "Test Video",
            "channel_name": "Oura",
            "domain_category": "Gaming Esports",
            "discovery_source": "seed",
            "publish_date": "2026-11-20",
            "view_count": 1000,
            "comments_scraped": 2,
            "estimated_judol_hits": 1,
            "estimated_unicode_obfuscation_hits": 1,
            "scraped_at": "2026-11-22T00:00:02+00:00",
        },
    )

    state = scraper.load_checkpoint(ckpt_path)
    state["completed_video_ids"] = ["3hHWZArseh4"]
    state["total_unique_comments"] = 2
    state["total_estimated_judol_hits"] = 1
    state["total_estimated_obfuscation_hits"] = 1
    scraper.save_checkpoint_atomic(ckpt_path, state)
    assert ckpt_path.exists()
    assert not ckpt_path.with_name(ckpt_path.name + ".tmp").exists()

    summary = scraper.generate_reports(comments_csv, videos_csv, ckpt_path, summary_json, summary_xlsx)
    assert summary["seed"] == 42
    assert summary["append_only_raw_data"] is True
    assert summary["total_unique_comments"] == 2
    assert summary["estimated_judol_hits"] == 1
    assert summary["estimated_unicode_obfuscation_hits"] == 1
    assert summary_json.exists()
    assert summary_xlsx.exists()

    wb = load_workbook(summary_xlsx)
    assert wb.sheetnames == ["Summary", "Source_Videos", "Top_10_Videos", "Obfuscated_Samples"]
