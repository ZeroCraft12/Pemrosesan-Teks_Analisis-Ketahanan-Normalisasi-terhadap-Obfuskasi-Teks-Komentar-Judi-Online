import argparse
import csv
import importlib.util
import json
import os
import random
import re
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SEED = 42
DEFAULT_MODEL = "gemini-3.5-flash-lite"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
V1_SCRAPER_PATH = PROJECT_ROOT / "src" / "01_scrape_youtube_raw.py"

V1_COMMENTS_CSV = RAW_DIR / "raw_youtube_comments.csv"
V2_COMMENTS_CSV = RAW_DIR / "raw_youtube_comments_v2_extra.csv"
WORKING_SAMPLE_CSV = INTERIM_DIR / "working_sample_5000.csv"
CHECKPOINT_JSONL = INTERIM_DIR / "prelabeling_checkpoint.jsonl"
PRELABELED_CSV = INTERIM_DIR / "prelabeled_llm_candidates.csv"
CHUNKS_DIR = INTERIM_DIR / "llm_chunks"
CHUNKS_DONE_DIR = INTERIM_DIR / "llm_chunks_done"
LABEL_STUDIO_DIR = INTERIM_DIR / "label_studio"
PRELABELING_SUMMARY_JSON = METRICS_DIR / "prelabeling_summary.json"

SYSTEM_PROMPT = (
    "Anda adalah auditor dataset NLP untuk deteksi spam promosi judi daring (judol) pada komentar YouTube Indonesia. "
    "Beri label `1` HANYA jika komentar secara eksplisit atau terselubung mempromosikan situs/agen/platform judi online "
    "(slot, togel, maxwin, jp, wd, depo, nama situs seperti PULAUWIN, PULAU777, MONA4D, SIAP46, AERO88, BERKAH99, ALEXIS17, DORA77, dsb.), "
    "termasuk jika ditulis dengan huruf Unicode aneh, homoglif Sirilik/Yunani, spasi terpecah, combining marks, leetspeak, "
    "atau testimoni palsu/pujian konten palsu yang menyisipkan merek situs. "
    "Beri label `0` untuk: (a) komentar penonton normal, (b) slang gaming/sepak bola yang sah seperti 'pemain makin gacor', "
    "'timnas menang', 'hoki', (c) nama entitas sah seperti 'Sport77' atau 'Dewa United', (d) komentar edukasi/kritik/parodi ANTI-JUDOL "
    "seperti 'STOP DEPOSIT', 'berhenti judi', 'makin banyak bot judol', serta (e) komentar normal yang memakai font Unicode gaya tanpa promosi situs judi."
)

BUCKET2_P1_RE = re.compile(r"(?i)\b(?:gacor|sport77|sports77|dewa\s+united)\b")
BUCKET2_ANTI_JUDOL_RE = re.compile(r"(?i)\b(?:judol|judi|stop\s+deposit|berenti\s+berjudi|bot\s+judol)\b")
BUCKET2_SLANG_RE = re.compile(r"(?i)\b(?:menang|hoki|cuan|modal|pulau|berkah|slot|wd|jp)\b")

MEMBER_EXPORTS: list[tuple[str, str]] = [
    ("fathan", "tasks_member1_fathan.json"),
    ("najwan", "tasks_member2_najwan.json"),
    ("renaldo", "tasks_member3_renaldo.json"),
    ("ariq", "tasks_member4_ariq.json"),
]

TRANSIENT_ERROR_MARKERS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "resource_exhausted",
    "unavailable",
    "rate limit",
    "quota",
    "timeout",
    "timed out",
    "connection",
)


def _load_v1_module():
    spec = importlib.util.spec_from_file_location("scrape_youtube_raw_v1", V1_SCRAPER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load v1 scraper from {V1_SCRAPER_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_v1 = _load_v1_module()
analyze_comment_in_memory = _v1.analyze_comment_in_memory
RAW_COMMENTS_COLUMNS: list[str] = list(_v1.RAW_COMMENTS_COLUMNS)
configure_stdio = _v1.configure_stdio

WORKING_SAMPLE_COLUMNS = RAW_COMMENTS_COLUMNS + [
    "source_batch",
    "sampling_bucket",
    "monitor_est_judol",
    "monitor_obf_types",
    "is_kappa_subset",
]
PRELABELED_COLUMNS = WORKING_SAMPLE_COLUMNS + [
    "llm_label",
    "llm_confidence",
    "llm_reason",
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return []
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


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value or "").strip().lower() in {"1", "true", "yes"}


def _largest_remainder_sample(
    grouped: dict[Any, list[dict[str, Any]]],
    budget: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Sample deterministically across strata via largest-remainder proportional allocation."""
    total_avail = sum(len(rows) for rows in grouped.values())
    if budget <= 0 or total_avail == 0:
        return []
    keys = sorted(grouped.keys())
    if budget >= total_avail:
        out: list[dict[str, Any]] = []
        for k in keys:
            out.extend(sorted(grouped[k], key=lambda r: r.get("comment_id", "")))
        return out

    quotas: dict[Any, int] = {}
    remainders: list[tuple[float, Any]] = []
    allocated = 0
    for k in keys:
        avail = len(grouped[k])
        exact = budget * avail / total_avail
        base = min(avail, int(exact))
        quotas[k] = base
        allocated += base
        remainders.append((exact - base, k))

    leftover = budget - allocated
    remainders.sort(key=lambda item: (-item[0], item[1]))
    while leftover > 0:
        progressed = False
        for _, k in remainders:
            if leftover == 0:
                break
            if quotas[k] < len(grouped[k]):
                quotas[k] += 1
                leftover -= 1
                progressed = True
        if not progressed:
            break

    sampled: list[dict[str, Any]] = []
    for k in keys:
        rows = sorted(grouped[k], key=lambda r: r.get("comment_id", ""))
        quota = quotas[k]
        if quota > 0:
            sampled.extend(rng.sample(rows, quota))
    return sampled


def load_and_deduplicate_raw(
    v1_csv: Path = V1_COMMENTS_CSV,
    v2_csv: Path = V2_COMMENTS_CSV,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Load v1 and v2_extra CSVs read-only, deduplicate by comment_id, and drop blank raw_text."""
    v1_rows = _read_csv_rows(v1_csv)
    v2_rows = _read_csv_rows(v2_csv)

    deduped: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for batch_name, source_rows in (("v1", v1_rows), ("v2_extra", v2_rows)):
        for row in source_rows:
            cid = row.get("comment_id", "")
            if not cid or cid in seen_ids:
                continue
            seen_ids.add(cid)
            entry = {col: row.get(col, "") for col in RAW_COMMENTS_COLUMNS}
            entry["source_batch"] = batch_name
            deduped.append(entry)

    non_empty: list[dict[str, str]] = []
    dropped_empty_rows = 0
    for row in deduped:
        if (row.get("raw_text") or "").strip() == "":
            dropped_empty_rows += 1
            continue
        non_empty.append(row)

    stats = {
        "v1_raw_rows": len(v1_rows),
        "v2_raw_rows": len(v2_rows),
        "dedup_total_rows": len(deduped),
        "dropped_empty_rows": dropped_empty_rows,
        "non_empty_rows": len(non_empty),
    }
    return non_empty, stats


def _matches_any(pattern: re.Pattern[str], raw_text: str, normalized_text: str) -> bool:
    return bool(pattern.search(raw_text) or pattern.search(normalized_text))


def _sample_bucket1_unique_judol(
    rows: list[dict[str, Any]],
    analyses: dict[str, dict[str, Any]],
    target: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    by_raw_text: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        cid = row["comment_id"]
        if analyses[cid]["is_judol_candidate"]:
            by_raw_text.setdefault(row["raw_text"], []).append(row)

    # Pick the lexicographically smallest comment_id per exact raw_text for deterministic selection.
    unique_reps = [
        min(group, key=lambda r: r["comment_id"])
        for _, group in sorted(by_raw_text.items(), key=lambda kv: kv[0])
    ]

    stratified: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in unique_reps:
        cid = row["comment_id"]
        obf_types = analyses[cid]["obfuscation_types"]
        primary_obf = obf_types[0] if obf_types else "none"
        domain = row.get("domain_category") or "unknown"
        stratified.setdefault((domain, primary_obf), []).append(row)

    sampled = _largest_remainder_sample(stratified, target, rng)
    for row in sampled:
        row["sampling_bucket"] = "judol_candidate_unique"
    return sampled


def _sample_bucket2_hard_negatives(
    non_judol_rows: list[dict[str, Any]],
    analyses: dict[str, dict[str, Any]],
    target: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], dict[str, int], set[str]]:
    p1_pool: list[dict[str, Any]] = []
    p2_pool: list[dict[str, Any]] = []
    anti_by_dom: dict[str, list[dict[str, Any]]] = {}
    slang_by_dom: dict[str, list[dict[str, Any]]] = {}
    hard_neg_ids: set[str] = set()

    for row in sorted(non_judol_rows, key=lambda r: r["comment_id"]):
        cid = row["comment_id"]
        raw_text = row["raw_text"]
        res = analyses[cid]
        norm_text = res.get("normalized_text", "")
        domain = row.get("domain_category") or "unknown"

        if _matches_any(BUCKET2_P1_RE, raw_text, norm_text):
            p1_pool.append(row)
            hard_neg_ids.add(cid)
        elif (
            res.get("has_unicode_styling")
            or res.get("has_homoglyph")
            or res.get("has_combining_marks")
        ):
            p2_pool.append(row)
            hard_neg_ids.add(cid)
        elif _matches_any(BUCKET2_ANTI_JUDOL_RE, raw_text, norm_text):
            anti_by_dom.setdefault(domain, []).append(row)
            hard_neg_ids.add(cid)
        elif _matches_any(BUCKET2_SLANG_RE, raw_text, norm_text):
            slang_by_dom.setdefault(domain, []).append(row)
            hard_neg_ids.add(cid)

    if target <= 0:
        return [], {"p1": 0, "p2": 0, "p3_anti_judol": 0, "p3_ambiguous_slang": 0}, hard_neg_ids

    p1_taken = p1_pool if len(p1_pool) <= target else rng.sample(p1_pool, target)
    rem = max(0, target - len(p1_taken))
    p2_taken = p2_pool if len(p2_pool) <= rem else rng.sample(p2_pool, rem)
    rem = max(0, target - len(p1_taken) - len(p2_taken))

    avail_anti = sum(len(v) for v in anti_by_dom.values())
    avail_slang = sum(len(v) for v in slang_by_dom.values())
    anti_quota = min(avail_anti, rem // 2)
    slang_quota = min(avail_slang, rem - anti_quota)
    if anti_quota + slang_quota < rem:
        extra_anti = min(avail_anti - anti_quota, rem - anti_quota - slang_quota)
        anti_quota += extra_anti
        extra_slang = min(avail_slang - slang_quota, rem - anti_quota - slang_quota)
        slang_quota += extra_slang

    p3_anti = _largest_remainder_sample(anti_by_dom, anti_quota, rng)
    p3_slang = _largest_remainder_sample(slang_by_dom, slang_quota, rng)

    selected = p1_taken + p2_taken + p3_anti + p3_slang
    for row in selected:
        row["sampling_bucket"] = "hard_negative"

    breakdown = {
        "p1": len(p1_taken),
        "p2": len(p2_taken),
        "p3_anti_judol": len(p3_anti),
        "p3_ambiguous_slang": len(p3_slang),
    }
    return selected, breakdown, hard_neg_ids


def _sample_bucket3_normal(
    non_judol_rows: list[dict[str, Any]],
    selected_ids: set[str],
    hard_neg_ids: set[str],
    target: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    pure_by_stratum: dict[tuple[str, str], list[dict[str, Any]]] = {}
    fallback_by_stratum: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for row in non_judol_rows:
        cid = row["comment_id"]
        if cid in selected_ids:
            continue
        stratum = (row.get("domain_category") or "unknown", row.get("source_batch") or "unknown")
        if cid not in hard_neg_ids:
            pure_by_stratum.setdefault(stratum, []).append(row)
        else:
            fallback_by_stratum.setdefault(stratum, []).append(row)

    sampled = _largest_remainder_sample(pure_by_stratum, target, rng)
    if len(sampled) < target and fallback_by_stratum:
        sampled.extend(
            _largest_remainder_sample(fallback_by_stratum, target - len(sampled), rng)
        )

    for row in sampled:
        row["sampling_bucket"] = "normal_stratified"
    return sampled


def build_working_sample(
    v1_csv: Path = V1_COMMENTS_CSV,
    v2_csv: Path = V2_COMMENTS_CSV,
    out_csv: Path = WORKING_SAMPLE_CSV,
    bucket1_target: int = 1500,
    bucket2_target: int = 1000,
    bucket3_target: int = 2500,
    kappa_per_bucket: int = 100,
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build stratified 5,000-row working sample and write working_sample_5000.csv."""
    rows, load_stats = load_and_deduplicate_raw(v1_csv, v2_csv)

    analyses: dict[str, dict[str, Any]] = {}
    annotated_rows: list[dict[str, Any]] = []
    for row in rows:
        res = analyze_comment_in_memory(row["raw_text"])
        cid = row["comment_id"]
        analyses[cid] = res
        enriched = dict(row)
        enriched["monitor_est_judol"] = 1 if res["is_judol_candidate"] else 0
        enriched["monitor_obf_types"] = ",".join(res["obfuscation_types"])
        enriched["sampling_bucket"] = ""
        enriched["is_kappa_subset"] = False
        annotated_rows.append(enriched)

    rng = random.Random(seed)
    bucket1 = _sample_bucket1_unique_judol(annotated_rows, analyses, bucket1_target, rng)
    selected_ids = {r["comment_id"] for r in bucket1}

    non_judol_remaining = [
        r
        for r in annotated_rows
        if not analyses[r["comment_id"]]["is_judol_candidate"] and r["comment_id"] not in selected_ids
    ]
    bucket2, b2_breakdown, hard_neg_ids = _sample_bucket2_hard_negatives(
        non_judol_remaining, analyses, bucket2_target, rng
    )
    selected_ids.update(r["comment_id"] for r in bucket2)

    bucket3 = _sample_bucket3_normal(
        non_judol_remaining, selected_ids, hard_neg_ids, bucket3_target, rng
    )
    selected_ids.update(r["comment_id"] for r in bucket3)

    kappa_ids: set[str] = set()
    kappa_bucket_counts: dict[str, int] = {}
    for bucket_name, bucket_rows in (
        ("judol_candidate_unique", bucket1),
        ("hard_negative", bucket2),
        ("normal_stratified", bucket3),
    ):
        by_domain: dict[str, list[dict[str, Any]]] = {}
        for row in bucket_rows:
            by_domain.setdefault(row.get("domain_category") or "unknown", []).append(row)
        kappa_rows = _largest_remainder_sample(by_domain, kappa_per_bucket, rng)
        kappa_bucket_counts[bucket_name] = len(kappa_rows)
        kappa_ids.update(r["comment_id"] for r in kappa_rows)

    combined = bucket1 + bucket2 + bucket3
    for row in combined:
        row["is_kappa_subset"] = row["comment_id"] in kappa_ids

    combined.sort(key=lambda r: r["comment_id"])
    rng.shuffle(combined)

    _write_csv_atomic(out_csv, WORKING_SAMPLE_COLUMNS, combined)

    stats = {
        "seed": seed,
        "load_stats": load_stats,
        "total_selected": len(combined),
        "bucket_counts": {
            "judol_candidate_unique": len(bucket1),
            "hard_negative": len(bucket2),
            "normal_stratified": len(bucket3),
        },
        "bucket2_breakdown": b2_breakdown,
        "kappa_subset_total": len(kappa_ids),
        "kappa_bucket_counts": kappa_bucket_counts,
        "out_csv": str(out_csv),
    }
    return combined, stats


def _load_checkpoint_jsonl(checkpoint_jsonl: Path) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    if not checkpoint_jsonl.exists() or checkpoint_jsonl.stat().st_size == 0:
        return completed
    with checkpoint_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cid = str(rec.get("comment_id", ""))
            if cid:
                completed[cid] = rec
    return completed


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError, json.JSONDecodeError, ValueError)):
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in TRANSIENT_ERROR_MARKERS)


def _parse_response_items(response: Any, item_model: Any) -> list[dict[str, Any]]:
    parsed_raw = getattr(response, "parsed", None)
    if parsed_raw is None:
        raw_text = getattr(response, "text", None)
        if not raw_text:
            raise ValueError("Empty Gemini response")
        parsed_raw = json.loads(raw_text)

    if isinstance(parsed_raw, dict):
        for key in ("items", "results", "predictions", "data"):
            if isinstance(parsed_raw.get(key), list):
                parsed_raw = parsed_raw[key]
                break

    if not isinstance(parsed_raw, list):
        raise ValueError("Gemini response must be a JSON list")

    items: list[dict[str, Any]] = []
    for entry in parsed_raw:
        raw_entry = entry.model_dump() if hasattr(entry, "model_dump") else entry
        validated = item_model.model_validate(raw_entry)
        label = int(validated.llm_label)
        if label not in (0, 1):
            raise ValueError(f"Invalid llm_label {label} for {validated.comment_id}")
        items.append(
            {
                "comment_id": validated.comment_id,
                "llm_label": label,
                "llm_confidence": float(validated.llm_confidence),
                "llm_reason": str(validated.llm_reason),
            }
        )
    return items


def _extract_batch_predictions(
    response: Any,
    batch_cids: list[str],
    item_model: Any,
) -> list[dict[str, Any]]:
    items = _parse_response_items(response, item_model)
    by_cid: dict[str, dict[str, Any]] = {item["comment_id"]: item for item in items}

    # For a single-comment request, bind unambiguous response even if the model truncates a long reply ID.
    if len(batch_cids) == 1 and batch_cids[0] not in by_cid and len(items) == 1:
        sole = dict(items[0])
        sole["comment_id"] = batch_cids[0]
        return [sole]

    missing = [cid for cid in batch_cids if cid not in by_cid]
    if missing:
        raise ValueError(f"Missing comment_ids in Gemini response: {missing[:5]}")

    return [by_cid[cid] for cid in batch_cids]


def _extract_partial_predictions(
    response: Any,
    batch_cids: list[str],
    item_model: Any,
) -> tuple[list[dict[str, Any]], list[str]]:
    items = _parse_response_items(response, item_model)
    by_cid: dict[str, dict[str, Any]] = {item["comment_id"]: item for item in items}

    if len(batch_cids) == 1 and batch_cids[0] not in by_cid and len(items) == 1:
        sole = dict(items[0])
        sole["comment_id"] = batch_cids[0]
        return [sole], []

    matched = [by_cid[cid] for cid in batch_cids if cid in by_cid]
    missing = [cid for cid in batch_cids if cid not in by_cid]
    return matched, missing


def _resolve_gemini_api_key() -> str:
    env_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if env_key:
        return env_key.strip()
    if sys.platform == "win32":
        import winreg

        for value_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            try:
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as reg_key:
                    val, _ = winreg.QueryValueEx(reg_key, value_name)
                if isinstance(val, str) and val.strip():
                    return val.strip()
            except OSError:
                continue
    raise RuntimeError(
        "GEMINI_API_KEY is not set. Export GEMINI_API_KEY or run --mode agent_chunks."
    )


def run_gemini_prelabeling(
    working_csv: Path = WORKING_SAMPLE_CSV,
    checkpoint_jsonl: Path = CHECKPOINT_JSONL,
    model: str = DEFAULT_MODEL,
    batch_size: int = 25,
    sleep_seconds: float = 1.0,
    limit: int | None = None,
    client: Any = None,
    max_retries: int = 5,
    base_backoff: float = 1.0,
    working_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Run Gemini zero-shot prelabeling in batches with atomic JSONL checkpointing and resume."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    rows = list(working_rows) if working_rows is not None else _read_csv_rows(working_csv)
    target_rows = rows[:limit] if limit is not None else rows
    completed = _load_checkpoint_jsonl(checkpoint_jsonl)
    pending = [r for r in target_rows if r["comment_id"] not in completed]

    if pending:
        from google import genai
        from google.genai import types
        from pydantic import BaseModel, ConfigDict, Field

        class CommentLabelItem(BaseModel):
            model_config = ConfigDict(from_attributes=True)
            comment_id: str
            llm_label: int = Field(ge=0, le=1)
            llm_confidence: float = Field(ge=0.0, le=1.0)
            llm_reason: str

        if client is None:
            client = genai.Client(api_key=_resolve_gemini_api_key())

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=list[CommentLabelItem],
        )

        checkpoint_jsonl.parent.mkdir(parents=True, exist_ok=True)
        total_batches = (len(pending) + batch_size - 1) // batch_size

        def _append_checkpoint_records(records: list[dict[str, Any]]) -> None:
            if not records:
                return
            with checkpoint_jsonl.open("a", encoding="utf-8") as f:
                for rec in records:
                    record_out = {**rec, "model_version": model}
                    f.write(json.dumps(record_out, ensure_ascii=False) + "\n")
                    completed[rec["comment_id"]] = record_out
                f.flush()
                os.fsync(f.fileno())

        def _process_batch(sub_batch: list[dict[str, Any]]) -> None:
            sub_cids = [r["comment_id"] for r in sub_batch]
            payload = json.dumps(
                [{"comment_id": r["comment_id"], "raw_text": r["raw_text"]} for r in sub_batch],
                ensure_ascii=False,
            )

            last_exc: Exception | None = None
            matched: list[dict[str, Any]] = []
            missing_cids: list[str] = list(sub_cids)

            for attempt in range(max_retries):
                try:
                    response = client.models.generate_content(
                        model=model,
                        contents=payload,
                        config=config,
                    )
                    matched, missing_cids = _extract_partial_predictions(
                        response, sub_cids, CommentLabelItem
                    )
                    if not missing_cids or (matched and len(sub_batch) > 1):
                        break
                    raise ValueError(f"Missing comment_ids in Gemini response: {missing_cids[:5]}")
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if attempt + 1 >= max_retries or not _is_transient_error(exc):
                        if len(sub_batch) > 1 and isinstance(exc, ValueError):
                            break
                        raise
                    time.sleep(base_backoff * (2**attempt))

            if matched:
                _append_checkpoint_records(matched)

            if missing_cids:
                if len(sub_batch) == 1:
                    raise RuntimeError(
                        f"Single-item batch {sub_cids[0]} failed without prediction"
                    ) from last_exc
                missing_set = set(missing_cids)
                rem_rows = [r for r in sub_batch if r["comment_id"] in missing_set]
                # Split dropped/truncated reply IDs into smaller sub-batches (single-item if <= 4).
                sub_step = 1 if len(rem_rows) <= 4 else max(1, len(rem_rows) // 2)
                for start in range(0, len(rem_rows), sub_step):
                    if sleep_seconds > 0:
                        time.sleep(sleep_seconds)
                    _process_batch(rem_rows[start : start + sub_step])

        for batch_idx in range(total_batches):
            batch = pending[batch_idx * batch_size : (batch_idx + 1) * batch_size]
            _process_batch(batch)

            if sleep_seconds > 0 and batch_idx < total_batches - 1:
                time.sleep(sleep_seconds)

    return [completed[r["comment_id"]] for r in target_rows if r["comment_id"] in completed]


def export_agent_chunks(
    working_csv: Path = WORKING_SAMPLE_CSV,
    chunks_dir: Path = CHUNKS_DIR,
    chunks_done_dir: Path = CHUNKS_DONE_DIR,
    chunk_size: int = 50,
    limit: int | None = None,
) -> list[Path]:
    """Split working sample into 50-row JSON chunks for offline agent labeling."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    rows = _read_csv_rows(working_csv)
    if limit is not None:
        rows = rows[:limit]

    chunks_dir.mkdir(parents=True, exist_ok=True)
    chunks_done_dir.mkdir(parents=True, exist_ok=True)
    for stale in chunks_dir.glob("chunk_*.json"):
        stale.unlink()

    written: list[Path] = []
    for idx in range(0, len(rows), chunk_size):
        chunk_rows = rows[idx : idx + chunk_size]
        chunk_num = idx // chunk_size + 1
        chunk_path = chunks_dir / f"chunk_{chunk_num:03d}.json"
        payload = [
            {
                "comment_id": r["comment_id"],
                "video_id": r.get("video_id", ""),
                "domain_category": r.get("domain_category", ""),
                "sampling_bucket": r.get("sampling_bucket", ""),
                "raw_text": r["raw_text"],
            }
            for r in chunk_rows
        ]
        _write_json_atomic(chunk_path, payload)
        written.append(chunk_path)
    return written


def _load_predictions_from_sources(
    checkpoint_jsonl: Path,
    chunks_done_dir: Path,
) -> dict[str, dict[str, Any]]:
    predictions: dict[str, dict[str, Any]] = {}

    for cid, rec in _load_checkpoint_jsonl(checkpoint_jsonl).items():
        predictions[cid] = {
            "comment_id": cid,
            "llm_label": int(rec["llm_label"]),
            "llm_confidence": float(rec["llm_confidence"]),
            "llm_reason": str(rec.get("llm_reason", "")),
            "model_version": str(rec.get("model_version", "")),
        }

    if chunks_done_dir.exists():
        for chunk_path in sorted(chunks_done_dir.glob("chunk_*_labeled.json")):
            with chunk_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                for key in ("items", "results", "predictions", "data"):
                    if isinstance(data.get(key), list):
                        data = data[key]
                        break
            if not isinstance(data, list):
                raise ValueError(f"Expected JSON list in {chunk_path}")
            for rec in data:
                cid = str(rec.get("comment_id", ""))
                if not cid:
                    continue
                label = int(rec["llm_label"])
                if label not in (0, 1):
                    raise ValueError(f"Invalid llm_label {label} for {cid} in {chunk_path}")
                conf = float(rec["llm_confidence"])
                if not 0.0 <= conf <= 1.0:
                    raise ValueError(f"Invalid llm_confidence {conf} for {cid} in {chunk_path}")
                predictions[cid] = {
                    "comment_id": cid,
                    "llm_label": label,
                    "llm_confidence": conf,
                    "llm_reason": str(rec.get("llm_reason", "")),
                    "model_version": str(rec.get("model_version", "")),
                }

    return predictions


def _build_label_studio_config_xml() -> str:
    return (
        "<View>\n"
        '  <Header value="Komentar YouTube (Teks Mentah Asli)" />\n'
        '  <Text name="comment_text" value="$raw_text" />\n'
        '  <View style="display:flex; flex-wrap:wrap; gap:16px; margin-top:8px; font-size:0.9em; color:#444;">\n'
        '    <Text name="meta_domain" value="Domain: $domain_category" />\n'
        '    <Text name="meta_bucket" value="Bucket: $sampling_bucket" />\n'
        '    <Text name="meta_confidence" value="LLM Confidence: $llm_confidence" />\n'
        '    <Text name="meta_reason" value="LLM Reason: $llm_reason" />\n'
        "  </View>\n"
        '  <Choices name="label" toName="comment_text" choice="single" showInLine="true" required="true">\n'
        '    <Choice value="Judol (1)" hotkey="1" />\n'
        '    <Choice value="Non-Judol (0)" hotkey="0" />\n'
        "  </Choices>\n"
        '  <Choices name="needs_discussion" toName="comment_text" choice="multiple">\n'
        '    <Choice value="Needs_Discussion" />\n'
        "  </Choices>\n"
        "</View>\n"
    )


def _row_to_label_studio_task(
    task_id: int,
    row: dict[str, Any],
    model_version: str,
) -> dict[str, Any]:
    llm_label = int(row["llm_label"])
    llm_confidence = float(row["llm_confidence"])
    choice_value = "Judol (1)" if llm_label == 1 else "Non-Judol (0)"

    data: dict[str, Any] = {}
    for col in PRELABELED_COLUMNS:
        val = row.get(col, "")
        if col in {"likes_count", "monitor_est_judol", "llm_label"}:
            data[col] = int(val or 0)
        elif col == "llm_confidence":
            data[col] = llm_confidence
        elif col == "is_kappa_subset":
            data[col] = _parse_bool(val)
        else:
            data[col] = val if isinstance(val, str) else str(val)

    return {
        "id": task_id,
        "data": data,
        "predictions": [
            {
                "model_version": model_version,
                "score": llm_confidence,
                "result": [
                    {
                        "from_name": "label",
                        "to_name": "comment_text",
                        "type": "choices",
                        "value": {"choices": [choice_value]},
                    }
                ],
            }
        ],
    }


def _compute_binary_kappa(tp: int, fp: int, fn: int, tn: int) -> float:
    total = tp + fp + fn + tn
    if total == 0:
        return 0.0
    po = (tp + tn) / total
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (total * total)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def _select_conflict_cases(rows: list[dict[str, Any]], max_cases: int = 15) -> list[dict[str, Any]]:
    mon1_llm0 = [
        r for r in rows if int(r["monitor_est_judol"]) == 1 and int(r["llm_label"]) == 0
    ]
    mon0_llm1 = [
        r for r in rows if int(r["monitor_est_judol"]) == 0 and int(r["llm_label"]) == 1
    ]
    mon1_llm0.sort(key=lambda r: (-float(r["llm_confidence"]), r["comment_id"]))
    mon0_llm1.sort(key=lambda r: (-float(r["llm_confidence"]), r["comment_id"]))

    half = max_cases // 2
    take_10 = mon1_llm0[: (max_cases - half)]
    take_01 = mon0_llm1[:half]
    selected = take_10 + take_01
    if len(selected) < max_cases:
        rem = max_cases - len(selected)
        extra = mon1_llm0[len(take_10) : len(take_10) + rem] + mon0_llm1[len(take_01) : len(take_01) + rem]
        selected.extend(extra[:rem])

    return [
        {
            "comment_id": r["comment_id"],
            "domain_category": r.get("domain_category", ""),
            "sampling_bucket": r.get("sampling_bucket", ""),
            "monitor_est_judol": int(r["monitor_est_judol"]),
            "llm_label": int(r["llm_label"]),
            "llm_confidence": float(r["llm_confidence"]),
            "llm_reason": r.get("llm_reason", ""),
            "raw_text": r["raw_text"],
        }
        for r in selected[:max_cases]
    ]


def export_label_studio_artifacts(
    prelabeled_rows: list[dict[str, Any]] | None = None,
    prelabeled_csv: Path = PRELABELED_CSV,
    label_studio_dir: Path = LABEL_STUDIO_DIR,
    summary_json: Path = PRELABELING_SUMMARY_JSON,
    model_version: str = DEFAULT_MODEL,
    seed: int = SEED,
) -> dict[str, Any]:
    """Export Label Studio config, all/kappa/member task JSONs, and prelabeling_summary.json."""
    rows = list(prelabeled_rows) if prelabeled_rows is not None else _read_csv_rows(prelabeled_csv)
    if not rows:
        raise RuntimeError("No prelabeled rows available to export")

    label_studio_dir.mkdir(parents=True, exist_ok=True)
    _write_text_atomic(label_studio_dir / "label_studio_config.xml", _build_label_studio_config_xml())

    all_tasks = [
        _row_to_label_studio_task(idx + 1, row, model_version=model_version)
        for idx, row in enumerate(rows)
    ]
    _write_json_atomic(label_studio_dir / "label_studio_tasks_all_5000.json", all_tasks)

    kappa_tasks = [t for t in all_tasks if bool(t["data"]["is_kappa_subset"])]
    _write_json_atomic(label_studio_dir / "label_studio_kappa_300.json", kappa_tasks)

    non_kappa_tasks = [t for t in all_tasks if not bool(t["data"]["is_kappa_subset"])]
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    for task in non_kappa_tasks:
        by_bucket.setdefault(task["data"]["sampling_bucket"], []).append(task)

    rng = random.Random(seed)
    stratified_pool: list[dict[str, Any]] = []
    for bucket_name in sorted(by_bucket.keys()):
        bucket_tasks = sorted(by_bucket[bucket_name], key=lambda t: t["data"]["comment_id"])
        rng.shuffle(bucket_tasks)
        stratified_pool.extend(bucket_tasks)

    member_buckets: list[list[dict[str, Any]]] = [[] for _ in MEMBER_EXPORTS]
    for i, task in enumerate(stratified_pool):
        member_buckets[i % len(MEMBER_EXPORTS)].append(task)

    member_counts: dict[str, int] = {}
    for (_, filename), tasks in zip(MEMBER_EXPORTS, member_buckets):
        tasks.sort(key=lambda t: (float(t["data"]["llm_confidence"]), t["data"]["comment_id"]))
        _write_json_atomic(label_studio_dir / filename, tasks)
        member_counts[filename] = len(tasks)

    bucket_counts = dict(Counter(r["sampling_bucket"] for r in rows))
    kappa_bucket_counts = dict(Counter(t["data"]["sampling_bucket"] for t in kappa_tasks))
    llm_labels = [int(r["llm_label"]) for r in rows]
    confidences = [float(r["llm_confidence"]) for r in rows]
    mon_labels = [int(r["monitor_est_judol"]) for r in rows]

    tp = sum(1 for m, l in zip(mon_labels, llm_labels) if m == 1 and l == 1)
    fp = sum(1 for m, l in zip(mon_labels, llm_labels) if m == 1 and l == 0)
    fn = sum(1 for m, l in zip(mon_labels, llm_labels) if m == 0 and l == 1)
    tn = sum(1 for m, l in zip(mon_labels, llm_labels) if m == 0 and l == 0)
    agree = tp + tn
    total = len(rows)

    summary = {
        "generated_at": utc_now_iso(),
        "seed": seed,
        "model_version": model_version,
        "total_rows": total,
        "bucket_counts": bucket_counts,
        "kappa_subset_count": len(kappa_tasks),
        "kappa_bucket_counts": kappa_bucket_counts,
        "member_task_counts": member_counts,
        "llm_label_distribution": {
            "0": sum(1 for x in llm_labels if x == 0),
            "1": sum(1 for x in llm_labels if x == 1),
            "positive_rate": round(sum(llm_labels) / total, 6),
        },
        "llm_confidence_stats": {
            "min": round(min(confidences), 6),
            "max": round(max(confidences), 6),
            "mean": round(statistics.mean(confidences), 6),
            "median": round(statistics.median(confidences), 6),
            "below_0_7": sum(1 for c in confidences if c < 0.7),
            "below_0_8": sum(1 for c in confidences if c < 0.8),
        },
        "monitor_vs_llm_agreement": {
            "total": total,
            "agree_count": agree,
            "disagree_count": total - agree,
            "agreement_rate": round(agree / total, 6),
            "cohen_kappa": round(_compute_binary_kappa(tp, fp, fn, tn), 6),
            "confusion_counts": {
                "monitor_0_llm_0": tn,
                "monitor_0_llm_1": fn,
                "monitor_1_llm_0": fp,
                "monitor_1_llm_1": tp,
            },
        },
        "conflict_cases": _select_conflict_cases(rows, max_cases=15),
    }
    _write_json_atomic(summary_json, summary)
    return summary


def compile_prelabeling_results(
    working_csv: Path = WORKING_SAMPLE_CSV,
    checkpoint_jsonl: Path = CHECKPOINT_JSONL,
    chunks_done_dir: Path = CHUNKS_DONE_DIR,
    out_csv: Path = PRELABELED_CSV,
    label_studio_dir: Path = LABEL_STUDIO_DIR,
    summary_json: Path = PRELABELING_SUMMARY_JSON,
    model_version: str = DEFAULT_MODEL,
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Merge real LLM predictions with working_sample_5000.csv and generate Label Studio exports."""
    working_rows = _read_csv_rows(working_csv)
    if not working_rows:
        raise RuntimeError(f"Working sample is missing or empty: {working_csv}")

    predictions = _load_predictions_from_sources(checkpoint_jsonl, chunks_done_dir)
    missing_cids = [r["comment_id"] for r in working_rows if r["comment_id"] not in predictions]
    if missing_cids:
        raise RuntimeError(
            f"Missing real LLM predictions for {len(missing_cids)} comments "
            f"(first 5: {missing_cids[:5]}). Refusing to fall back to regex monitor."
        )

    merged_rows: list[dict[str, Any]] = []
    for row in working_rows:
        pred = predictions[row["comment_id"]]
        merged = dict(row)
        merged["monitor_est_judol"] = int(row.get("monitor_est_judol") or 0)
        merged["is_kappa_subset"] = _parse_bool(row.get("is_kappa_subset"))
        merged["llm_label"] = int(pred["llm_label"])
        merged["llm_confidence"] = float(pred["llm_confidence"])
        merged["llm_reason"] = str(pred["llm_reason"])
        merged_rows.append(merged)

    _write_csv_atomic(out_csv, PRELABELED_COLUMNS, merged_rows)
    summary = export_label_studio_artifacts(
        prelabeled_rows=merged_rows,
        prelabeled_csv=out_csv,
        label_studio_dir=label_studio_dir,
        summary_json=summary_json,
        model_version=model_version,
        seed=seed,
    )
    return merged_rows, summary


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tahap 1-3: Stratified working sample & LLM zero-shot prelabeling."
    )
    parser.add_argument(
        "--mode",
        choices=["gemini_api", "agent_chunks", "compile_exports"],
        default="gemini_api",
    )
    parser.add_argument("--sample-only", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--v1-csv", type=Path, default=V1_COMMENTS_CSV)
    parser.add_argument("--v2-csv", type=Path, default=V2_COMMENTS_CSV)
    parser.add_argument("--out-dir", type=Path, default=INTERIM_DIR)
    parser.add_argument("--summary-json", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    args = _parse_args(argv)

    out_dir: Path = args.out_dir
    working_csv = out_dir / "working_sample_5000.csv"
    checkpoint_jsonl = out_dir / "prelabeling_checkpoint.jsonl"
    prelabeled_csv = out_dir / "prelabeled_llm_candidates.csv"
    chunks_dir = out_dir / "llm_chunks"
    chunks_done_dir = out_dir / "llm_chunks_done"
    label_studio_dir = out_dir / "label_studio"
    summary_json = (
        args.summary_json
        if args.summary_json is not None
        else (
            PRELABELING_SUMMARY_JSON
            if out_dir.resolve() == INTERIM_DIR.resolve()
            else out_dir / "prelabeling_summary.json"
        )
    )

    if args.sample_only or not working_csv.exists():
        _, sample_stats = build_working_sample(
            v1_csv=args.v1_csv,
            v2_csv=args.v2_csv,
            out_csv=working_csv,
            seed=SEED,
        )
        print(json.dumps(sample_stats, ensure_ascii=False, indent=2))
        if args.sample_only:
            return 0

    if args.mode == "agent_chunks":
        chunk_paths = export_agent_chunks(
            working_csv=working_csv,
            chunks_dir=chunks_dir,
            chunks_done_dir=chunks_done_dir,
            chunk_size=50,
            limit=args.limit,
        )
        print(f"Exported {len(chunk_paths)} chunks to {chunks_dir}")
        return 0

    if args.mode == "gemini_api":
        try:
            results = run_gemini_prelabeling(
                working_csv=working_csv,
                checkpoint_jsonl=checkpoint_jsonl,
                model=args.model,
                batch_size=args.batch_size,
                sleep_seconds=args.sleep,
                limit=args.limit,
            )
        except RuntimeError as exc:
            print(f"[INFO] {exc}", file=sys.stderr)
            return 1
        print(f"Completed/checkpointed Gemini predictions: {len(results)}")
        working_rows = _read_csv_rows(working_csv)
        completed = _load_checkpoint_jsonl(checkpoint_jsonl)
        if working_rows and all(r["comment_id"] in completed for r in working_rows):
            _, summary = compile_prelabeling_results(
                working_csv=working_csv,
                checkpoint_jsonl=checkpoint_jsonl,
                chunks_done_dir=chunks_done_dir,
                out_csv=prelabeled_csv,
                label_studio_dir=label_studio_dir,
                summary_json=summary_json,
                model_version=args.model,
                seed=SEED,
            )
            print(f"Compiled exports for {summary['total_rows']} rows -> {prelabeled_csv}")
        else:
            print(
                f"Partial checkpoint ({len(completed)}/{len(working_rows)}); "
                "skipping full Label Studio export until all rows are labeled."
            )
        return 0

    if args.mode == "compile_exports":
        _, summary = compile_prelabeling_results(
            working_csv=working_csv,
            checkpoint_jsonl=checkpoint_jsonl,
            chunks_done_dir=chunks_done_dir,
            out_csv=prelabeled_csv,
            label_studio_dir=label_studio_dir,
            summary_json=summary_json,
            model_version=args.model,
            seed=SEED,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
