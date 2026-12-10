import csv
import hashlib
import importlib.util
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
V1_SCRAPER_PATH = PROJECT_ROOT / "src" / "01_scrape_youtube_raw.py"
PRELABEL_PATH = PROJECT_ROOT / "src" / "03_prelabeling_llm.py"
MERGE_GOLD_PATH = PROJECT_ROOT / "src" / "03b_merge_label_studio_gold.py"

RAW_V1_CSV = PROJECT_ROOT / "data" / "raw" / "raw_youtube_comments.csv"
RAW_V2_CSV = PROJECT_ROOT / "data" / "raw" / "raw_youtube_comments_v2_extra.csv"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v1_mod = _load_module("scrape_youtube_raw_test_03", V1_SCRAPER_PATH)
prelabel_mod = _load_module("prelabeling_llm_test", PRELABEL_PATH)
merge_mod = _load_module("merge_label_studio_gold_test", MERGE_GOLD_PATH)


def _file_fingerprint(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest, path.stat().st_mtime_ns


def _make_raw_comment(
    cid: str,
    raw_text: str,
    domain: str = "Gaming Esports",
    vid: str = "vid00000001",
    is_reply: bool = False,
    likes: int = 0,
) -> dict:
    return {
        "comment_id": cid,
        "video_id": vid,
        "video_url": f"https://www.youtube.com/watch?v={vid}",
        "channel_name": "TestChannel",
        "domain_category": domain,
        "author_name": f"User_{cid}",
        "published_time_text": "1 day ago",
        "likes_count": likes,
        "is_reply": is_reply,
        "raw_text": raw_text,
        "scraped_at": "2026-12-01T00:00:00+00:00",
    }


def _write_raw_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=v1_mod.RAW_COMMENTS_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _make_prelabeled_dataset(
    b1: int = 1500,
    b2: int = 1000,
    b3: int = 2500,
    kappa_per_bucket: int = 100,
) -> list[dict]:
    # Default proportions match the 5,000-row specification (1500/1000/2500 with 100 kappa each).
    specs = [
        ("judol_candidate_unique", b1, kappa_per_bucket, 1),
        ("hard_negative", b2, kappa_per_bucket, 0),
        ("normal_stratified", b3, kappa_per_bucket, 0),
    ]
    domains = [
        "Gaming Esports",
        "Sepak Bola & Podcast Olahraga",
        "Politik & Debat Live",
        "Kuliner & Hiburan Umum",
    ]
    rows: list[dict] = []
    idx = 0
    for bucket, count, kappa_count, mon_est in specs:
        for i in range(count):
            idx += 1
            cid = f"syn_{idx:05d}"
            llm_label = 1 if bucket == "judol_candidate_unique" else 0
            # Introduce controlled disagreement and varied confidence for sort/conflict checks.
            if i < 10 and bucket == "hard_negative":
                llm_label = 1
            elif i < 10 and bucket == "judol_candidate_unique":
                llm_label = 0
            conf = round(0.51 + ((idx * 37) % 49) * 0.01, 2)
            rows.append(
                {
                    "comment_id": cid,
                    "video_id": f"vid{(idx % 5):08d}",
                    "video_url": f"https://www.youtube.com/watch?v=vid{(idx % 5):08d}",
                    "channel_name": "Chan",
                    "domain_category": domains[idx % len(domains)],
                    "author_name": f"Auth_{idx}",
                    "published_time_text": "2 hours ago",
                    "likes_count": idx % 10,
                    "is_reply": False,
                    "raw_text": f"Komentar {bucket} ke-{i} ❤️ \u200b",
                    "scraped_at": "2026-12-01T00:00:00+00:00",
                    "source_batch": "v1" if idx % 2 == 0 else "v2_extra",
                    "sampling_bucket": bucket,
                    "monitor_est_judol": mon_est,
                    "monitor_obf_types": "unicode_styling" if mon_est else "",
                    "is_kappa_subset": i < kappa_count,
                    "llm_label": llm_label,
                    "llm_confidence": conf,
                    "llm_reason": f"Alasan untuk {cid}",
                }
            )
    return rows


@pytest.fixture(scope="module")
def real_working_sample(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("real_sample")
    out_csv = out_dir / "working_sample_5000.csv"
    rows, stats = prelabel_mod.build_working_sample(
        v1_csv=RAW_V1_CSV,
        v2_csv=RAW_V2_CSV,
        out_csv=out_csv,
        seed=42,
    )
    return rows, stats, out_csv


def test_real_raw_readonly_load_counts_and_empty_drop():
    assert RAW_V1_CSV.exists() and RAW_V2_CSV.exists()
    v1_before = _file_fingerprint(RAW_V1_CSV)
    v2_before = _file_fingerprint(RAW_V2_CSV)

    rows, stats = prelabel_mod.load_and_deduplicate_raw(RAW_V1_CSV, RAW_V2_CSV)

    assert stats["dedup_total_rows"] == 81066
    assert stats["dropped_empty_rows"] == 22
    assert stats["non_empty_rows"] == 81044
    assert len(rows) == 81044
    assert len({r["comment_id"] for r in rows}) == 81044
    assert all((r["raw_text"] or "").strip() != "" for r in rows)
    assert _file_fingerprint(RAW_V1_CSV) == v1_before
    assert _file_fingerprint(RAW_V2_CSV) == v2_before


def test_real_stratified_sampling_counts_and_kappa_balance(real_working_sample):
    rows, stats, out_csv = real_working_sample
    assert out_csv.exists()
    assert len(rows) == 5000
    assert stats["total_selected"] == 5000
    assert len({r["comment_id"] for r in rows}) == 5000

    with out_csv.open("r", encoding="utf-8-sig", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 5000

    bucket_counts = {}
    kappa_counts = {}
    for r in csv_rows:
        b = r["sampling_bucket"]
        bucket_counts[b] = bucket_counts.get(b, 0) + 1
        if r["is_kappa_subset"] == "True":
            kappa_counts[b] = kappa_counts.get(b, 0) + 1

    assert bucket_counts == {
        "judol_candidate_unique": 1500,
        "hard_negative": 1000,
        "normal_stratified": 2500,
    }
    assert sum(kappa_counts.values()) == 300
    assert kappa_counts == {
        "judol_candidate_unique": 100,
        "hard_negative": 100,
        "normal_stratified": 100,
    }


def test_real_bucket1_judol_candidates_have_unique_raw_text(real_working_sample):
    rows, _, _ = real_working_sample
    b1_rows = [r for r in rows if r["sampling_bucket"] == "judol_candidate_unique"]
    assert len(b1_rows) == 1500
    assert len({r["raw_text"] for r in b1_rows}) == 1500


def test_real_working_sample_preserves_raw_text_verbatim(real_working_sample):
    _, _, out_csv = real_working_sample
    csv.field_size_limit(min(sys.maxsize, 10_000_000))
    raw_by_id: dict[str, str] = {}
    for raw_path in (RAW_V1_CSV, RAW_V2_CSV):
        with raw_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                cid = row.get("comment_id", "")
                if cid and cid not in raw_by_id:
                    raw_by_id[cid] = row["raw_text"]

    with out_csv.open("r", encoding="utf-8-sig", newline="") as f:
        sampled_rows = list(csv.DictReader(f))

    assert len(sampled_rows) == 5000
    for row in sampled_rows:
        assert row["raw_text"] == raw_by_id[row["comment_id"]]


def test_deterministic_reproducibility_seed_42(real_working_sample, tmp_path):
    rows_first, _, _ = real_working_sample
    out_csv_2 = tmp_path / "working_sample_repeat.csv"
    rows_second, _ = prelabel_mod.build_working_sample(
        v1_csv=RAW_V1_CSV,
        v2_csv=RAW_V2_CSV,
        out_csv=out_csv_2,
        seed=42,
    )
    assert [r["comment_id"] for r in rows_first] == [r["comment_id"] for r in rows_second]
    assert [r["is_kappa_subset"] for r in rows_first] == [r["is_kappa_subset"] for r in rows_second]


def test_bucket2_priority_order_synthetic(tmp_path):
    v1_csv = tmp_path / "v1.csv"
    v2_csv = tmp_path / "v2.csv"

    p1_texts = [
        "Timnas main gacor banget malam ini",
        "Nonton highlight di Sport77 selalu seru",
        "Dewa United menang tipis di kandang",
        "Channel Sports77 bahas taktik liga",
    ]
    p2_texts = [
        "S\u0435ru banget kontennya bang",
        "\U0001d642\U0001d656\U0001d660 \U0001d668\U0001d65e\U0001d656\u00b2 nonton video ini",
        "Komentar f\u0301a\u0301n\u0301s\u0301 bola sejati",
        "B\u0430ng ini videonya keren banget",
    ]
    p3_anti = [
        "STOP DEPOSIT jangan ketipu iklan palsu",
        "Banyak banget bot judol di kolom komentar",
        "Ayo berenti berjudi demi masa depan",
    ]
    p3_slang = [
        "Hari ini lagi hoki dapat skin gratis",
        "Modal nekat doang pas turnamen kemarin",
        "Cuan banget jualan jersey ori",
    ]

    v1_rows = [_make_raw_comment("j1", "Main di 🅿🆄🅻🅰🆄777 mantap")]
    for i, txt in enumerate(p1_texts):
        v1_rows.append(_make_raw_comment(f"p1_{i}", txt, domain="Sepak Bola & Podcast Olahraga"))
    for i, txt in enumerate(p2_texts):
        v1_rows.append(_make_raw_comment(f"p2_{i}", txt, domain="Gaming Esports"))

    v2_rows = []
    for i, txt in enumerate(p3_anti):
        v2_rows.append(_make_raw_comment(f"p3a_{i}", txt, domain="Politik & Debat Live"))
    for i, txt in enumerate(p3_slang):
        v2_rows.append(_make_raw_comment(f"p3s_{i}", txt, domain="Kuliner & Hiburan Umum"))
    for i in range(6):
        v2_rows.append(_make_raw_comment(f"norm_{i}", f"Komentar biasa ke {i}", domain="Gaming Esports"))

    _write_raw_csv(v1_csv, v1_rows)
    _write_raw_csv(v2_csv, v2_rows)

    rows_4, stats_4 = prelabel_mod.build_working_sample(
        v1_csv, v2_csv, tmp_path / "out4.csv",
        bucket1_target=1, bucket2_target=4, bucket3_target=2, kappa_per_bucket=1, seed=42,
    )
    b2_4 = {r["comment_id"] for r in rows_4 if r["sampling_bucket"] == "hard_negative"}
    assert b2_4 == {f"p1_{i}" for i in range(4)}
    assert stats_4["bucket2_breakdown"] == {"p1": 4, "p2": 0, "p3_anti_judol": 0, "p3_ambiguous_slang": 0}

    rows_6, stats_6 = prelabel_mod.build_working_sample(
        v1_csv, v2_csv, tmp_path / "out6.csv",
        bucket1_target=1, bucket2_target=6, bucket3_target=2, kappa_per_bucket=1, seed=42,
    )
    b2_6 = {r["comment_id"] for r in rows_6 if r["sampling_bucket"] == "hard_negative"}
    assert {f"p1_{i}" for i in range(4)}.issubset(b2_6)
    assert len([c for c in b2_6 if c.startswith("p2_")]) == 2
    assert stats_6["bucket2_breakdown"] == {"p1": 4, "p2": 2, "p3_anti_judol": 0, "p3_ambiguous_slang": 0}

    rows_10, stats_10 = prelabel_mod.build_working_sample(
        v1_csv, v2_csv, tmp_path / "out10.csv",
        bucket1_target=1, bucket2_target=10, bucket3_target=2, kappa_per_bucket=1, seed=42,
    )
    b2_10 = {r["comment_id"] for r in rows_10 if r["sampling_bucket"] == "hard_negative"}
    assert {f"p1_{i}" for i in range(4)}.issubset(b2_10)
    assert {f"p2_{i}" for i in range(4)}.issubset(b2_10)
    assert stats_10["bucket2_breakdown"] == {"p1": 4, "p2": 4, "p3_anti_judol": 1, "p3_ambiguous_slang": 1}


def test_label_studio_config_xml_valid_and_required_elements(tmp_path):
    rows = _make_prelabeled_dataset()
    ls_dir = tmp_path / "label_studio"
    summary_json = tmp_path / "prelabeling_summary.json"
    prelabel_mod.export_label_studio_artifacts(
        prelabeled_rows=rows,
        label_studio_dir=ls_dir,
        summary_json=summary_json,
        model_version="gemini-2.5-flash",
    )

    xml_path = ls_dir / "label_studio_config.xml"
    assert xml_path.exists()
    root = ET.fromstring(xml_path.read_text(encoding="utf-8"))

    texts = root.findall(".//Text")
    assert any(t.attrib.get("value") == "$raw_text" for t in texts)

    choices = {c.attrib.get("value"): c.attrib for c in root.findall(".//Choice")}
    assert choices["Judol (1)"].get("hotkey") == "1"
    assert choices["Non-Judol (0)"].get("hotkey") == "0"
    assert "Needs_Discussion" in choices


def test_label_studio_all_5000_and_kappa_300_schema(tmp_path):
    rows = _make_prelabeled_dataset()
    ls_dir = tmp_path / "label_studio"
    summary_json = tmp_path / "prelabeling_summary.json"
    prelabel_mod.export_label_studio_artifacts(
        prelabeled_rows=rows,
        label_studio_dir=ls_dir,
        summary_json=summary_json,
        model_version="gemini-2.5-flash",
    )

    all_tasks = json.loads((ls_dir / "label_studio_tasks_all_5000.json").read_text(encoding="utf-8"))
    kappa_tasks = json.loads((ls_dir / "label_studio_kappa_300.json").read_text(encoding="utf-8"))

    assert len(all_tasks) == 5000
    assert len(kappa_tasks) == 300

    for task in all_tasks[:10] + kappa_tasks[:10]:
        assert "data" in task and "raw_text" in task["data"]
        assert "predictions" in task and len(task["predictions"]) == 1
        pred = task["predictions"][0]
        assert pred["model_version"] == "gemini-2.5-flash"
        assert isinstance(pred["score"], float)
        assert pred["result"][0]["value"]["choices"][0] in {"Judol (1)", "Non-Judol (0)"}


def test_label_studio_member_splits_disjoint_stratified_and_confidence_sorted(tmp_path):
    rows = _make_prelabeled_dataset()
    ls_dir = tmp_path / "label_studio"
    summary_json = tmp_path / "prelabeling_summary.json"
    prelabel_mod.export_label_studio_artifacts(
        prelabeled_rows=rows,
        label_studio_dir=ls_dir,
        summary_json=summary_json,
        model_version="gemini-2.5-flash",
    )

    kappa_tasks = json.loads((ls_dir / "label_studio_kappa_300.json").read_text(encoding="utf-8"))
    kappa_ids = {t["data"]["comment_id"] for t in kappa_tasks}
    assert len(kappa_ids) == 300

    member_files = [
        "tasks_member1_fathan.json",
        "tasks_member2_najwan.json",
        "tasks_member3_renaldo.json",
        "tasks_member4_ariq.json",
    ]
    seen_member_ids: set[str] = set()
    for fname in member_files:
        tasks = json.loads((ls_dir / fname).read_text(encoding="utf-8"))
        assert len(tasks) == 1175

        ids = {t["data"]["comment_id"] for t in tasks}
        assert len(ids) == 1175
        assert ids.isdisjoint(kappa_ids)
        assert ids.isdisjoint(seen_member_ids)
        seen_member_ids.update(ids)

        buckets = {}
        for t in tasks:
            b = t["data"]["sampling_bucket"]
            buckets[b] = buckets.get(b, 0) + 1
        assert buckets == {
            "judol_candidate_unique": 350,
            "hard_negative": 225,
            "normal_stratified": 600,
        }

        confs = [float(t["data"]["llm_confidence"]) for t in tasks]
        assert confs == sorted(confs)

    assert len(seen_member_ids) == 4700
    assert seen_member_ids | kappa_ids == {r["comment_id"] for r in rows}


def test_gemini_api_batching_verbatim_checkpoint_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(prelabel_mod.time, "sleep", lambda _: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    assert prelabel_mod.DEFAULT_MODEL == "gemini-3.5-flash-lite"

    tricky_rows = []
    for i in range(60):
        tricky_text = f"@user\u200b ❤️ 𝑴0𝑵𝑨4𝑫 ❤︎ baris\nke-{i}" if i % 2 == 0 else f"Komentar biasa {i}"
        tricky_rows.append(
            {
                "comment_id": f"cid_{i:03d}",
                "raw_text": tricky_text,
            }
        )

    working_csv = tmp_path / "working.csv"
    with working_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["comment_id", "raw_text"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(tricky_rows)

    ckpt_jsonl = tmp_path / "checkpoint.jsonl"

    # Disable Windows HKCU fallback during the missing-key check so no live API call is attempted.
    with monkeypatch.context() as m:
        m.setattr(prelabel_mod.sys, "platform", "linux")
        with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
            prelabel_mod.run_gemini_prelabeling(working_csv=working_csv, checkpoint_jsonl=ckpt_jsonl, limit=5)

    if sys.platform == "win32":
        import winreg

        class _FakeKey:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        monkeypatch.setattr(winreg, "OpenKey", lambda *args: _FakeKey())
        monkeypatch.setattr(winreg, "QueryValueEx", lambda key, name: ("reg-secret-test", 1))
        assert prelabel_mod._resolve_gemini_api_key() == "reg-secret-test"

    recorded_batches: list[list[dict]] = []
    recorded_configs: list[object] = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            items = json.loads(contents)
            recorded_batches.append(items)
            recorded_configs.append(config)
            parsed = [
                {
                    "comment_id": item["comment_id"],
                    "llm_label": 1 if "𝑴0𝑵𝑨4𝑫" in item["raw_text"] else 0,
                    "llm_confidence": 0.95,
                    "llm_reason": "test",
                }
                for item in items
            ]
            return SimpleNamespace(parsed=parsed, text=json.dumps(parsed))

    fake_client = SimpleNamespace(models=FakeModels())

    res_first = prelabel_mod.run_gemini_prelabeling(
        working_csv=working_csv,
        checkpoint_jsonl=ckpt_jsonl,
        batch_size=25,
        sleep_seconds=0.0,
        limit=30,
        client=fake_client,
    )
    assert len(res_first) == 30
    assert [len(b) for b in recorded_batches] == [25, 5]
    assert recorded_configs[0].temperature == 0.0
    assert recorded_configs[0].response_mime_type == "application/json"

    sent_texts = {item["comment_id"]: item["raw_text"] for batch in recorded_batches for item in batch}
    for r in tricky_rows[:30]:
        assert sent_texts[r["comment_id"]] == r["raw_text"]

    recorded_batches.clear()
    res_all = prelabel_mod.run_gemini_prelabeling(
        working_csv=working_csv,
        checkpoint_jsonl=ckpt_jsonl,
        batch_size=25,
        sleep_seconds=0.0,
        limit=None,
        client=fake_client,
    )
    assert len(res_all) == 60
    assert [len(b) for b in recorded_batches] == [25, 5]
    called_ids = {item["comment_id"] for batch in recorded_batches for item in batch}
    assert called_ids == {f"cid_{i:03d}" for i in range(30, 60)}


def test_gemini_api_exponential_backoff_on_transient_errors(tmp_path, monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(prelabel_mod.time, "sleep", lambda s: sleeps.append(s))

    rows = [{"comment_id": "c_retry_1", "raw_text": "Komentar uji retry"}]
    ckpt_jsonl = tmp_path / "retry_ckpt.jsonl"
    attempts = {"count": 0}

    class FlakyModels:
        def generate_content(self, model, contents, config):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            if attempts["count"] == 2:
                raise RuntimeError("503 UNAVAILABLE")
            items = json.loads(contents)
            parsed = [
                {
                    "comment_id": items[0]["comment_id"],
                    "llm_label": 0,
                    "llm_confidence": 0.9,
                    "llm_reason": "normal",
                }
            ]
            return SimpleNamespace(parsed=parsed, text=json.dumps(parsed))

    fake_client = SimpleNamespace(models=FlakyModels())
    res = prelabel_mod.run_gemini_prelabeling(
        working_csv=tmp_path / "unused.csv",
        checkpoint_jsonl=ckpt_jsonl,
        batch_size=25,
        sleep_seconds=0.0,
        client=fake_client,
        max_retries=4,
        base_backoff=0.5,
        working_rows=rows,
    )
    assert attempts["count"] == 3
    assert sleeps == [0.5, 1.0]
    assert len(res) == 1 and res[0]["llm_label"] == 0


def test_gemini_api_partial_save_and_truncated_reply_id_recovery(tmp_path, monkeypatch):
    monkeypatch.setattr(prelabel_mod.time, "sleep", lambda _: None)

    reply_cid = "UgwiZEVJA39Jmw_lJpl4AaABAg.9s9E3yeNQX19sBuahBbYi9"
    rows = [
        {"comment_id": "cid_ok_1", "raw_text": "Komentar normal"},
        {"comment_id": reply_cid, "raw_text": "2-1 kok rungkad 😂"},
        {"comment_id": "cid_ok_2", "raw_text": "PULAU777 gacor"},
    ]
    ckpt_jsonl = tmp_path / "partial_ckpt.jsonl"
    calls: list[list[str]] = []

    class TruncatingModels:
        def generate_content(self, model, contents, config):
            items = json.loads(contents)
            calls.append([item["comment_id"] for item in items])
            parsed = []
            for item in items:
                cid = item["comment_id"]
                returned_cid = cid.split(".")[0] if "." in cid else cid
                parsed.append(
                    {
                        "comment_id": returned_cid,
                        "llm_label": 1 if "PULAU777" in item["raw_text"] else 0,
                        "llm_confidence": 0.92,
                        "llm_reason": "test",
                    }
                )
            return SimpleNamespace(parsed=parsed, text=json.dumps(parsed))

    res = prelabel_mod.run_gemini_prelabeling(
        working_csv=tmp_path / "unused.csv",
        checkpoint_jsonl=ckpt_jsonl,
        batch_size=25,
        sleep_seconds=0.0,
        client=SimpleNamespace(models=TruncatingModels()),
        working_rows=rows,
    )
    assert [len(c) for c in calls] == [3, 1]
    assert calls[1] == [reply_cid]
    assert [r["comment_id"] for r in res] == ["cid_ok_1", reply_cid, "cid_ok_2"]
    assert res[1]["llm_label"] == 0
    assert res[2]["llm_label"] == 1


def test_agent_chunks_and_compile_exports(tmp_path):
    rows = _make_prelabeled_dataset(b1=40, b2=30, b3=50, kappa_per_bucket=5)
    # Strip LLM columns so working_sample mimics Tahap 1 output before labeling.
    working_rows = [{k: row[k] for k in prelabel_mod.WORKING_SAMPLE_COLUMNS} for row in rows]
    working_csv = tmp_path / "working_sample_5000.csv"
    prelabel_mod._write_csv_atomic(working_csv, prelabel_mod.WORKING_SAMPLE_COLUMNS, working_rows)

    chunks_dir = tmp_path / "llm_chunks"
    chunks_done_dir = tmp_path / "llm_chunks_done"
    chunk_paths = prelabel_mod.export_agent_chunks(
        working_csv=working_csv,
        chunks_dir=chunks_dir,
        chunks_done_dir=chunks_done_dir,
        chunk_size=50,
    )
    assert [p.name for p in chunk_paths] == ["chunk_001.json", "chunk_002.json", "chunk_003.json"]
    assert chunks_done_dir.is_dir()

    chunk_sizes = [len(json.loads(p.read_text(encoding="utf-8"))) for p in chunk_paths]
    assert chunk_sizes == [50, 50, 20]

    # Compile must refuse when predictions are incomplete rather than using regex monitor.
    with pytest.raises(RuntimeError, match="Missing real LLM predictions"):
        prelabel_mod.compile_prelabeling_results(
            working_csv=working_csv,
            checkpoint_jsonl=tmp_path / "missing.jsonl",
            chunks_done_dir=chunks_done_dir,
            out_csv=tmp_path / "prelabeled.csv",
            label_studio_dir=tmp_path / "ls",
            summary_json=tmp_path / "sum.json",
        )

    for p in chunk_paths:
        items = json.loads(p.read_text(encoding="utf-8"))
        labeled = [
            {
                "comment_id": item["comment_id"],
                "llm_label": 1 if item["sampling_bucket"] == "judol_candidate_unique" else 0,
                "llm_confidence": 0.88,
                "llm_reason": "chunk labeled",
                "model_version": "agent-chunk-v1",
            }
            for item in items
        ]
        done_path = chunks_done_dir / f"{p.stem}_labeled.json"
        done_path.write_text(json.dumps(labeled, ensure_ascii=False), encoding="utf-8")

    out_csv = tmp_path / "prelabeled_llm_candidates.csv"
    ls_dir = tmp_path / "label_studio"
    summary_json = tmp_path / "prelabeling_summary.json"
    merged_rows, summary = prelabel_mod.compile_prelabeling_results(
        working_csv=working_csv,
        checkpoint_jsonl=tmp_path / "missing.jsonl",
        chunks_done_dir=chunks_done_dir,
        out_csv=out_csv,
        label_studio_dir=ls_dir,
        summary_json=summary_json,
        model_version="agent-chunk-v1",
    )

    assert len(merged_rows) == 120
    assert out_csv.exists()
    assert (ls_dir / "label_studio_config.xml").exists()
    assert (ls_dir / "label_studio_tasks_all_5000.json").exists()
    assert summary["total_rows"] == 120


def test_prelabeling_summary_agreement_and_max_15_conflicts(tmp_path):
    rows = _make_prelabeled_dataset()
    summary_json = tmp_path / "prelabeling_summary.json"
    summary = prelabel_mod.export_label_studio_artifacts(
        prelabeled_rows=rows,
        label_studio_dir=tmp_path / "label_studio",
        summary_json=summary_json,
        model_version="gemini-2.5-flash",
    )

    loaded = json.loads(summary_json.read_text(encoding="utf-8"))
    assert loaded == summary
    agr = loaded["monitor_vs_llm_agreement"]
    assert agr["total"] == 5000
    assert agr["agree_count"] == 4980
    assert agr["disagree_count"] == 20
    assert agr["confusion_counts"] == {
        "monitor_0_llm_0": 3490,
        "monitor_0_llm_1": 10,
        "monitor_1_llm_0": 10,
        "monitor_1_llm_1": 1490,
    }
    conflicts = loaded["conflict_cases"]
    assert len(conflicts) == 15
    assert any(c["monitor_est_judol"] == 1 and c["llm_label"] == 0 for c in conflicts)
    assert any(c["monitor_est_judol"] == 0 and c["llm_label"] == 1 for c in conflicts)


def _build_ls_export_task(cid: str, raw_text: str, annotations: list[dict]) -> dict:
    return {
        "id": cid,
        "data": {"comment_id": cid, "raw_text": raw_text},
        "annotations": annotations,
    }


def _ls_ann(annotator: str, choice: str, needs_discussion: bool = False, cancelled: bool = False) -> dict:
    result = [
        {
            "from_name": "label",
            "to_name": "comment_text",
            "type": "choices",
            "value": {"choices": [choice]},
        }
    ]
    if needs_discussion:
        result.append(
            {
                "from_name": "needs_discussion",
                "to_name": "comment_text",
                "type": "choices",
                "value": {"choices": ["Needs_Discussion"]},
            }
        )
    return {
        "completed_by": {"username": annotator},
        "was_cancelled": cancelled,
        "result": result,
        "updated_at": "2026-12-02T00:00:00Z",
    }


def test_merge_gold_kappa_full_agreement_and_disagreement_with_consensus(tmp_path):
    prelabeled_rows = _make_prelabeled_dataset(b1=10, b2=5, b3=5, kappa_per_bucket=2)
    for i, r in enumerate(prelabeled_rows):
        r["is_kappa_subset"] = i < 10
        r["sampling_bucket"] = "judol_candidate_unique" if i % 2 == 0 else "hard_negative"

    prelabeled_csv = tmp_path / "prelabeled.csv"
    prelabel_mod._write_csv_atomic(prelabeled_csv, prelabel_mod.PRELABELED_COLUMNS, prelabeled_rows)

    # Case A: Full agreement across both classes + cancelled annotation ignored.
    agree_tasks = []
    for i, r in enumerate(prelabeled_rows):
        choice = "Judol (1)" if i % 2 == 0 else "Non-Judol (0)"
        if i < 10:
            anns = [
                _ls_ann("fathan", choice),
                _ls_ann("najwan", choice),
                _ls_ann("renaldo", "Non-Judol (0)" if i % 2 == 0 else "Judol (1)", cancelled=True),
            ]
        else:
            anns = [_ls_ann("ariq", choice)]
        agree_tasks.append(_build_ls_export_task(r["comment_id"], r["raw_text"], anns))

    agree_dir = tmp_path / "exported_agree"
    agree_dir.mkdir()
    (agree_dir / "all.json").write_text(json.dumps(agree_tasks), encoding="utf-8")

    disagree_csv_a = tmp_path / "disagree_a.csv"
    audit_a = merge_mod.merge_gold_standard(
        prelabeled_csv=prelabeled_csv,
        exported_dir=agree_dir,
        output_gold_csv=tmp_path / "gold_a.csv",
        audit_json_path=tmp_path / "audit_a.json",
        disagreements_csv_path=disagree_csv_a,
    )
    assert audit_a["kappa_summary"]["kappa"] == pytest.approx(1.0)
    assert audit_a["kappa_summary"]["n_overlap"] == 10
    assert audit_a["kappa_summary"]["n_disagreements"] == 0
    assert audit_a["kappa_summary"]["meets_target_085"] is True
    assert audit_a["is_complete"] is True
    with disagree_csv_a.open("r", encoding="utf-8-sig", newline="") as f:
        assert list(csv.DictReader(f)) == []

    # Case B: 2 disagreements out of 10 kappa items -> kappa < 1.0, written to disagreements CSV, resolved via --consensus-csv.
    disagree_tasks = []
    disagree_cids = []
    for i, r in enumerate(prelabeled_rows):
        choice = "Judol (1)" if i % 2 == 0 else "Non-Judol (0)"
        if i < 10:
            other_choice = choice
            if i in (0, 1):
                other_choice = "Non-Judol (0)" if choice == "Judol (1)" else "Judol (1)"
                disagree_cids.append(r["comment_id"])
            anns = [_ls_ann("fathan", choice), _ls_ann("najwan", other_choice, needs_discussion=(i == 0))]
        else:
            anns = [_ls_ann("renaldo", choice)]
        disagree_tasks.append(_build_ls_export_task(r["comment_id"], r["raw_text"], anns))

    disagree_dir = tmp_path / "exported_disagree"
    disagree_dir.mkdir()
    (disagree_dir / "all.json").write_text(json.dumps(disagree_tasks), encoding="utf-8")

    disagree_csv_b = tmp_path / "kappa_disagreements.csv"
    audit_b_path = tmp_path / "audit_b.json"
    gold_b_path = tmp_path / "gold_b.csv"
    audit_b = merge_mod.merge_gold_standard(
        prelabeled_csv=prelabeled_csv,
        exported_dir=disagree_dir,
        output_gold_csv=gold_b_path,
        audit_json_path=audit_b_path,
        disagreements_csv_path=disagree_csv_b,
    )
    assert audit_b["kappa_summary"]["kappa"] < 1.0
    assert audit_b["kappa_summary"]["n_disagreements"] == 2
    assert audit_b["unresolved_disagreement_count"] == 2
    assert audit_b["needs_discussion_count"] == 1
    assert audit_b["is_complete"] is False

    with disagree_csv_b.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == merge_mod.DISAGREEMENTS_COLUMNS
        dis_rows = list(reader)
    assert [r["comment_id"] for r in dis_rows] == disagree_cids

    consensus_csv = tmp_path / "consensus.csv"
    with consensus_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["comment_id", "gold_label"], lineterminator="\n")
        writer.writeheader()
        writer.writerow({"comment_id": disagree_cids[0], "gold_label": 1})
        writer.writerow({"comment_id": disagree_cids[1], "gold_label": 0})

    gold_resolved = tmp_path / "gold_resolved.csv"
    audit_resolved_path = tmp_path / "audit_resolved.json"
    exit_code = merge_mod.main(
        [
            "--prelabeled-csv", str(prelabeled_csv),
            "--exported-dir", str(disagree_dir),
            "--output-csv", str(gold_resolved),
            "--audit-json", str(audit_resolved_path),
            "--disagreements-csv", str(disagree_csv_b),
            "--consensus-csv", str(consensus_csv),
        ]
    )
    assert exit_code == 0

    audit_resolved = json.loads(audit_resolved_path.read_text(encoding="utf-8"))
    assert audit_resolved["is_complete"] is True
    assert audit_resolved["consensus_overrides_applied"] == 2
    assert audit_resolved["unresolved_disagreement_count"] == 0

    with gold_resolved.open("r", encoding="utf-8-sig", newline="") as f:
        resolved_rows = {r["comment_id"]: r for r in csv.DictReader(f)}
    assert resolved_rows[disagree_cids[0]]["gold_label"] == "1"
    assert resolved_rows[disagree_cids[1]]["gold_label"] == "0"


def test_merge_gold_standard_output_columns_verbatim_and_group_key(tmp_path):
    rows = _make_prelabeled_dataset(b1=4, b2=4, b3=4, kappa_per_bucket=1)
    rows[0]["raw_text"] = "@user\u200b ❤️ 𝑴0𝑵𝑨4𝑫 ❤︎\nbaris kedua"
    rows[1]["raw_text"] = "MONA4D"
    rows[2]["raw_text"] = "M0NA4D"
    for i, r in enumerate(rows):
        r["is_kappa_subset"] = i < 4

    prelabeled_csv = tmp_path / "prelabeled.csv"
    prelabel_mod._write_csv_atomic(prelabeled_csv, prelabel_mod.PRELABELED_COLUMNS, rows)

    tasks_a = []
    tasks_b = []
    for i, r in enumerate(rows):
        choice = "Judol (1)" if i < 3 else "Non-Judol (0)"
        if i < 4:
            tasks_a.append(_build_ls_export_task(r["comment_id"], r["raw_text"], [_ls_ann("fathan", choice)]))
            tasks_b.append(_build_ls_export_task(r["comment_id"], r["raw_text"], [_ls_ann("najwan", choice)]))
        else:
            tasks_a.append(_build_ls_export_task(r["comment_id"], r["raw_text"], [_ls_ann("fathan", choice)]))

    exported_dir = tmp_path / "exported"
    exported_dir.mkdir()
    (exported_dir / "fathan.json").write_text(json.dumps(tasks_a), encoding="utf-8")
    (exported_dir / "najwan.json").write_text(json.dumps(tasks_b), encoding="utf-8")

    gold_csv = tmp_path / "gold_standard_labeled.csv"
    audit_json = tmp_path / "gold_standard_audit.json"
    disagreements_csv = tmp_path / "kappa_disagreements.csv"

    audit = merge_mod.merge_gold_standard(
        prelabeled_csv=prelabeled_csv,
        exported_dir=exported_dir,
        output_gold_csv=gold_csv,
        audit_json_path=audit_json,
        disagreements_csv_path=disagreements_csv,
    )

    with gold_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == [
            "comment_id",
            "video_id",
            "domain_category",
            "source_batch",
            "sampling_bucket",
            "raw_text",
            "llm_label",
            "llm_confidence",
            "gold_label",
            "annotator_id",
            "normalized_group_key",
        ]
        gold_rows = list(reader)

    assert len(gold_rows) == 12
    assert gold_rows[0]["raw_text"] == rows[0]["raw_text"]
    for g in gold_rows:
        key = g["normalized_group_key"]
        assert len(key) == 16
        assert all(c in "0123456789abcdef" for c in key)
    assert gold_rows[1]["normalized_group_key"] == gold_rows[2]["normalized_group_key"]

    audit_loaded = json.loads(audit_json.read_text(encoding="utf-8"))
    assert audit_loaded == audit
    assert audit_loaded["total_rows"] == 12
    assert audit_loaded["labeled_rows"] == 12
    assert audit_loaded["missing_gold_label_count"] == 0
    assert audit_loaded["label_distribution"] == {"0": 9, "1": 3, "missing": 0}
    assert set(audit_loaded["bucket_breakdown"].keys()) == {
        "judol_candidate_unique",
        "hard_negative",
        "normal_stratified",
    }
    assert audit_loaded["kappa_summary"]["kappa"] == pytest.approx(1.0)


def test_extract_annotator_id_preserves_meaningful_and_canonicalizes_numeric():
    extract = merge_mod._extract_annotator_id
    # Meaningful non-numeric strings remain unchanged.
    assert extract({"username": "fathan", "id": 1}, "export_ariq_kappa") == "fathan"
    assert extract({"email": "najwan@example.com", "id": 1}, "export_najwan") == "najwan@example.com"
    assert extract({"name": "Renaldo"}, "export_renaldo_utama") == "Renaldo"
    assert extract({"first_name": "Ariq"}, "export_ariq_utama") == "Ariq"
    assert extract("custom_reviewer", "export_ariq_kappa") == "custom_reviewer"

    # Numeric or missing annotator fields derive canonical ID from export filename stem.
    assert extract(1, "export_ariq_kappa") == "ariq"
    assert extract(1, "export_ariq_utama") == "ariq"
    assert extract(1.0, "export_renaldo_kappa") == "renaldo"
    assert extract("1", "export_renaldo_utama") == "renaldo"
    assert extract({"id": 1}, "export_najwan") == "najwan"
    assert extract({"id": "1", "username": ""}, "EXPORT_ARIQ_KAPPA") == "ariq"
    assert extract(1, "unmatched_stem") == "unmatched_stem"


def test_merge_gold_numeric_completed_by_separates_kappa_annotators(tmp_path):
    rows = _make_prelabeled_dataset(b1=6, b2=4, b3=3, kappa_per_bucket=2)
    for i, r in enumerate(rows):
        r["is_kappa_subset"] = i < 10

    prelabeled_csv = tmp_path / "prelabeled.csv"
    prelabel_mod._write_csv_atomic(prelabeled_csv, prelabel_mod.PRELABELED_COLUMNS, rows)

    def _numeric_ann(choice: str, completed_by: object = 1) -> dict:
        ann = _ls_ann("placeholder", choice)
        ann["completed_by"] = completed_by
        return ann

    ariq_kappa_tasks = []
    renaldo_kappa_tasks = []
    for i, r in enumerate(rows[:10]):
        ariq_choice = "Judol (1)" if i % 2 == 0 else "Non-Judol (0)"
        # Disagree on the first kappa item so Cohen's Kappa = 0.80 (< 1.0).
        renaldo_choice = "Non-Judol (0)" if i == 0 else ariq_choice
        ariq_kappa_tasks.append(_build_ls_export_task(r["comment_id"], r["raw_text"], [_numeric_ann(ariq_choice, 1)]))
        renaldo_kappa_tasks.append(_build_ls_export_task(r["comment_id"], r["raw_text"], [_numeric_ann(renaldo_choice, 1)]))

    ariq_utama_tasks = [
        _build_ls_export_task(rows[10]["comment_id"], rows[10]["raw_text"], [_numeric_ann("Non-Judol (0)", 1)])
    ]
    renaldo_utama_tasks = [
        _build_ls_export_task(rows[11]["comment_id"], rows[11]["raw_text"], [_numeric_ann("Non-Judol (0)", "1")])
    ]
    najwan_tasks = [
        _build_ls_export_task(rows[12]["comment_id"], rows[12]["raw_text"], [_numeric_ann("Non-Judol (0)", {"id": 1})])
    ]

    exported_dir = tmp_path / "exported"
    exported_dir.mkdir()
    (exported_dir / "export_ariq_kappa.json").write_text(json.dumps(ariq_kappa_tasks), encoding="utf-8")
    (exported_dir / "export_renaldo_kappa.json").write_text(json.dumps(renaldo_kappa_tasks), encoding="utf-8")
    (exported_dir / "export_ariq_utama.json").write_text(json.dumps(ariq_utama_tasks), encoding="utf-8")
    (exported_dir / "export_renaldo_utama.json").write_text(json.dumps(renaldo_utama_tasks), encoding="utf-8")
    (exported_dir / "export_najwan.json").write_text(json.dumps(najwan_tasks), encoding="utf-8")

    disagreements_csv = tmp_path / "kappa_disagreements.csv"
    audit = merge_mod.merge_gold_standard(
        prelabeled_csv=prelabeled_csv,
        exported_dir=exported_dir,
        output_gold_csv=tmp_path / "gold.csv",
        audit_json_path=tmp_path / "audit.json",
        disagreements_csv_path=disagreements_csv,
    )

    assert audit["kappa_summary"]["n_overlap"] == 10
    assert audit["kappa_summary"]["n_disagreements"] == 1
    assert audit["kappa_summary"]["kappa"] == pytest.approx(0.8)
    assert audit["annotator_counts"] == {"ariq": 1, "ariq;renaldo": 10, "najwan": 1, "renaldo": 1}

    with disagreements_csv.open("r", encoding="utf-8-sig", newline="") as f:
        dis_rows = list(csv.DictReader(f))
    assert len(dis_rows) == 1
    assert dis_rows[0]["comment_id"] == rows[0]["comment_id"]
    assert dis_rows[0]["annotator_1"] == "ariq"
    assert dis_rows[0]["label_1"] == "1"
    assert dis_rows[0]["annotator_2"] == "renaldo"
    assert dis_rows[0]["label_2"] == "0"
