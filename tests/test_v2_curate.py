import csv
import importlib.util
import json
from pathlib import Path

from openpyxl import load_workbook


PROJECT_ROOT = Path(__file__).resolve().parent.parent
V1_SCRAPER_PATH = PROJECT_ROOT / "src" / "01_scrape_youtube_raw.py"
V2_SCRIPT_PATH = PROJECT_ROOT / "src" / "01b_scrape_and_curate_v2.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v1_mod = _load_module("scrape_youtube_raw_v1_test", V1_SCRAPER_PATH)
v2_mod = _load_module("scrape_and_curate_v2_test", V2_SCRIPT_PATH)


def _make_comment(
    cid: str,
    vid: str,
    domain: str,
    raw_text: str,
    is_reply: bool = False,
    likes: int = 0,
) -> dict:
    return {
        "comment_id": cid,
        "video_id": vid,
        "video_url": f"https://www.youtube.com/watch?v={vid}",
        "channel_name": "Chan",
        "domain_category": domain,
        "author_name": "Author",
        "published_time_text": "1 day ago",
        "likes_count": likes,
        "is_reply": is_reply,
        "raw_text": raw_text,
        "scraped_at": "2026-11-23T00:00:00+00:00",
    }


def _make_video(vid: str, domain: str, title: str = "Title") -> dict:
    return {
        "video_id": vid,
        "video_url": f"https://www.youtube.com/watch?v={vid}",
        "video_title": title,
        "channel_name": "Chan",
        "domain_category": domain,
        "discovery_source": "auto_expansion",
        "publish_date": "2026-11-20",
        "view_count": 50000,
        "comments_scraped": 1,
        "estimated_judol_hits": 0,
        "estimated_unicode_obfuscation_hits": 0,
        "scraped_at": "2026-11-23T00:00:00+00:00",
    }


def test_v1_exclusion_of_video_id_and_comment_id(tmp_path, monkeypatch):
    v1_comments_csv = tmp_path / "raw_youtube_comments.csv"
    v1_videos_csv = tmp_path / "source_videos_log.csv"
    v1_ckpt_json = tmp_path / "scraping_checkpoint.json"
    v2_comments_csv = tmp_path / "raw_youtube_comments_v2_extra.csv"
    v2_videos_csv = tmp_path / "source_videos_log_v2_extra.csv"
    v2_ckpt_json = tmp_path / "scraping_checkpoint_v2.json"

    seen_v1 = set()
    v1_mod.append_comments_to_csv(
        v1_comments_csv,
        [
            _make_comment("v1_c1", "aaaaaaaaaaa", "Gaming Esports", "❤️ 𝑴0𝑵𝑨4𝑫 ❤︎"),
            _make_comment("v1_c2", "aaaaaaaaaaa", "Gaming Esports", "Komentar biasa v1"),
        ],
        seen_v1,
    )
    v1_mod.append_video_log_to_csv(v1_videos_csv, _make_video("aaaaaaaaaaa", "Gaming Esports"))
    v1_ckpt_json.write_text(json.dumps({"seed_channel_domains": {}}), encoding="utf-8")

    v1_comments_before = v1_comments_csv.read_bytes()
    v1_videos_before = v1_videos_csv.read_bytes()

    monkeypatch.setattr(v2_mod, "_hydrate_bucket1_channels", lambda p: [])
    monkeypatch.setattr(
        v2_mod,
        "_build_v2_wave_candidates",
        lambda channels, queries, snowball_brands, playlist_end, excluded_video_ids: [
            c
            for c in [
                {
                    "video_id": "aaaaaaaaaaa",
                    "video_url": "https://www.youtube.com/watch?v=aaaaaaaaaaa",
                    "domain_category": "Gaming Esports",
                    "discovery_source": "auto_expansion",
                    "bucket": "topic_search",
                    "channel_hint": "Chan",
                },
                {
                    "video_id": "bbbbbbbbbbb",
                    "video_url": "https://www.youtube.com/watch?v=bbbbbbbbbbb",
                    "domain_category": "Gaming Esports",
                    "discovery_source": "auto_expansion",
                    "bucket": "topic_search",
                    "channel_hint": "Chan",
                },
            ]
            if c["video_id"] not in excluded_video_ids
        ],
    )
    monkeypatch.setattr(
        v2_mod,
        "fetch_video_metadata",
        lambda url: {
            "video_title": "New Video",
            "channel_name": "Chan",
            "channel_url": "https://www.youtube.com/channel/UCtest",
            "publish_date": "2026-11-22",
            "view_count": 80000,
            "comment_count": 120,
            "duration": 300,
            "is_upcoming": False,
        },
    )
    monkeypatch.setattr(
        v2_mod,
        "fetch_video_comments",
        lambda video_id, video_url, channel_name, domain_category, max_comments, expected_comment_count: (
            [
                _make_comment("v1_c1", video_id, domain_category, "dup v1 id must be skipped"),
                _make_comment("v2_c1", video_id, domain_category, "Komentar baru PULAU777 mantap"),
            ],
            None,
        ),
    )

    state = v2_mod.run_stage_a_scrape(
        v1_comments_csv=v1_comments_csv,
        v1_videos_csv=v1_videos_csv,
        v1_checkpoint_path=v1_ckpt_json,
        v2_comments_csv=v2_comments_csv,
        v2_videos_csv=v2_videos_csv,
        v2_checkpoint_path=v2_ckpt_json,
        target_total_judol=2,
        max_new_videos=5,
        max_comments_per_video=100,
        min_comments=50,
    )

    assert v1_comments_csv.read_bytes() == v1_comments_before
    assert v1_videos_csv.read_bytes() == v1_videos_before
    assert state["v2_completed_video_ids"] == ["bbbbbbbbbbb"]
    v2_rows = v2_mod._read_csv_rows(v2_comments_csv)
    assert [r["comment_id"] for r in v2_rows] == ["v2_c1"]
    v2_vids = v2_mod._read_csv_rows(v2_videos_csv)
    assert [r["video_id"] for r in v2_vids] == ["bbbbbbbbbbb"]


def test_deterministic_tiered_curation_and_hard_negatives(tmp_path):
    v1_comments_csv = tmp_path / "raw_youtube_comments.csv"
    v1_videos_csv = tmp_path / "source_videos_log.csv"
    v2_comments_csv = tmp_path / "raw_youtube_comments_v2_extra.csv"
    v2_videos_csv = tmp_path / "source_videos_log_v2_extra.csv"

    v1_mod.append_video_log_to_csv(v1_videos_csv, _make_video("vid00000001", "Gaming Esports"))
    v1_mod.append_video_log_to_csv(v2_videos_csv, _make_video("vid00000002", "Sepak Bola & Podcast Olahraga"))
    v1_mod.append_video_log_to_csv(v2_videos_csv, _make_video("vid00000003", "Politik & Debat Live"))

    v1_rows = [
        _make_comment("j_1", "vid00000001", "Gaming Esports", "Ayo main di 🅿🆄🅻🅰🆄777 gacor"),
        _make_comment("j_2_dup1", "vid00000001", "Gaming Esports", "MantappPulau777 menang terus"),
        _make_comment("j_3_dup2", "vid00000002", "Sepak Bola & Podcast Olahraga", "MantappPulau777 menang terus"),
        _make_comment("hn_gacor", "vid00000002", "Sepak Bola & Podcast Olahraga", "Timnas main gacor banget"),
        _make_comment("hn_sport77", "vid00000002", "Sepak Bola & Podcast Olahraga", "Nonton channel Sport77 seru"),
        _make_comment("hn_dewa", "vid00000002", "Sepak Bola & Podcast Olahraga", "Dewa United menang lawan Persija"),
        _make_comment("hn_unicode", "vid00000001", "Gaming Esports", "𝙂𝙖𝙠 𝙨𝙞𝙖² nonton video ini"),
        _make_comment("hn_zwsp", "vid00000001", "Gaming Esports", "@user\u200b halo bang mantap", is_reply=True),
    ]
    v2_rows = []
    for i in range(20):
        v2_rows.append(_make_comment(f"reg_game_{i:02d}", "vid00000001", "Gaming Esports", f"Komentar game reguler {i}"))
    for i in range(10):
        v2_rows.append(_make_comment(f"reg_bola_{i:02d}", "vid00000002", "Sepak Bola & Podcast Olahraga", f"Komentar bola reguler {i}"))
    for i in range(10):
        v2_rows.append(_make_comment(f"reg_pol_{i:02d}", "vid00000003", "Politik & Debat Live", f"Komentar politik reguler {i}"))

    v1_mod.append_comments_to_csv(v1_comments_csv, v1_rows, set())
    v1_mod.append_comments_to_csv(v2_comments_csv, v2_rows, {r["comment_id"] for r in v1_rows})

    out_c_1 = tmp_path / "curated_1.csv"
    out_v_1 = tmp_path / "curated_v_1.csv"
    sum_1 = v2_mod.curate_and_report_v2(
        v1_comments_csv, v1_videos_csv, v2_comments_csv, v2_videos_csv,
        out_c_1, out_v_1,
        tmp_path / "sum1.json", tmp_path / "sum1.xlsx", tmp_path / "rep1.txt",
        target_curated_rows=20,
    )

    out_c_2 = tmp_path / "curated_2.csv"
    out_v_2 = tmp_path / "curated_v_2.csv"
    v2_mod.curate_and_report_v2(
        v1_comments_csv, v1_videos_csv, v2_comments_csv, v2_videos_csv,
        out_c_2, out_v_2,
        tmp_path / "sum2.json", tmp_path / "sum2.xlsx", tmp_path / "rep2.txt",
        target_curated_rows=20,
    )

    curated_1 = v2_mod._read_csv_rows(out_c_1)
    curated_2 = v2_mod._read_csv_rows(out_c_2)
    assert len(curated_1) == 20
    assert [r["comment_id"] for r in curated_1] == [r["comment_id"] for r in curated_2]

    cids = {r["comment_id"] for r in curated_1}
    assert {"j_1", "j_2_dup1", "j_3_dup2"}.issubset(cids)
    assert {"hn_gacor", "hn_sport77", "hn_dewa", "hn_unicode", "hn_zwsp"}.issubset(cids)
    assert sum_1["curated_30k"]["tier_counts"] == {
        "tier1_judol": 3,
        "tier2a_hard_neg_keywords_or_unicode": 4,
        "tier2b_hard_neg_zwsp_replies": 1,
        "tier3_regular_stratified": 12,
    }
    tier3_ids = [r for r in curated_1 if r["comment_id"].startswith("reg_")]
    dom_counts = {}
    for r in tier3_ids:
        dom_counts[r["domain_category"]] = dom_counts.get(r["domain_category"], 0) + 1
    assert dom_counts == {
        "Gaming Esports": 6,
        "Sepak Bola & Podcast Olahraga": 3,
        "Politik & Debat Live": 3,
    }


def test_utf8_sig_roundtrip_and_reports_generation(tmp_path):
    v1_comments_csv = tmp_path / "raw_youtube_comments.csv"
    v1_videos_csv = tmp_path / "source_videos_log.csv"
    v2_comments_csv = tmp_path / "raw_youtube_comments_v2_extra.csv"
    v2_videos_csv = tmp_path / "source_videos_log_v2_extra.csv"

    tricky_text = "@user\u200b ❤️ 𝑴0𝑵𝑨4𝑫 ❤︎ 𝐷𝑂Я𝑨77 pasτi\nbaris kedua"
    v1_mod.append_video_log_to_csv(v1_videos_csv, _make_video("vidkeep0001", "Gaming Esports", "Video Keep"))
    v1_mod.append_video_log_to_csv(v2_videos_csv, _make_video("viddrop0002", "Politik & Debat Live", "Video Empty"))

    v1_mod.append_comments_to_csv(
        v1_comments_csv,
        [
            _make_comment("cid_tricky", "vidkeep0001", "Gaming Esports", tricky_text, is_reply=True, likes=5),
            _make_comment("cid_norm", "vidkeep0001", "Gaming Esports", "Komentar biasa bang", is_reply=False, likes=1),
        ],
        set(),
    )

    curated_c = tmp_path / "youtube_comments_curated_30k_v2.csv"
    curated_v = tmp_path / "source_videos_log_curated_30k_v2.csv"
    sum_json = tmp_path / "scraping_summary_v2.json"
    sum_xlsx = tmp_path / "scraping_summary_report_v2.xlsx"
    rep_txt = tmp_path / "laporan_scraping_dataset_raw_v2.txt"

    summary = v2_mod.curate_and_report_v2(
        v1_comments_csv, v1_videos_csv, v2_comments_csv, v2_videos_csv,
        curated_c, curated_v, sum_json, sum_xlsx, rep_txt,
        target_curated_rows=30000,
    )

    raw_c_bytes = curated_c.read_bytes()
    raw_v_bytes = curated_v.read_bytes()
    assert raw_c_bytes.startswith(b"\xef\xbb\xbf") and not raw_c_bytes[3:].startswith(b"\xef\xbb\xbf")
    assert raw_v_bytes.startswith(b"\xef\xbb\xbf") and not raw_v_bytes[3:].startswith(b"\xef\xbb\xbf")

    with curated_c.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == v1_mod.RAW_COMMENTS_COLUMNS
        loaded_c = list(reader)
    assert loaded_c[0]["raw_text"] == tricky_text

    loaded_v = v2_mod._read_csv_rows(curated_v)
    assert len(loaded_v) == 1
    assert loaded_v[0]["video_id"] == "vidkeep0001"
    assert int(loaded_v[0]["comments_scraped"]) == 2
    assert int(loaded_v[0]["estimated_judol_hits"]) == 1
    assert int(loaded_v[0]["estimated_unicode_obfuscation_hits"]) == 1

    loaded_json = json.loads(sum_json.read_text(encoding="utf-8"))
    assert loaded_json["seed"] == 42
    assert loaded_json["v1_files_untouched"] is True
    assert loaded_json["curated_30k"]["total_comments"] == 2
    assert summary["curated_30k"]["estimated_judol_hits"] == 1

    wb = load_workbook(sum_xlsx)
    assert wb.sheetnames == ["Summary", "Source_Videos_30k", "Top_10_Videos", "Obfuscated_Samples"]

    report_content = rep_txt.read_text(encoding="utf-8")
    assert "\u2014" not in report_content
    assert "Comment Section" in report_content
    assert "vidkeep0001" in report_content
