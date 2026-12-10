import argparse
import csv
import hashlib
import importlib.util
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sklearn.metrics import cohen_kappa_score, confusion_matrix


PROJECT_ROOT = Path(__file__).resolve().parent.parent
V1_SCRAPER_PATH = PROJECT_ROOT / "src" / "01_scrape_youtube_raw.py"
NORM_PIPELINE_PATH = PROJECT_ROOT / "src" / "02_normalization_pipeline.py"

DEFAULT_PRELABELED_CSV = PROJECT_ROOT / "data" / "interim" / "prelabeled_llm_candidates.csv"
DEFAULT_EXPORTED_DIR = PROJECT_ROOT / "data" / "interim" / "label_studio" / "exported"
DEFAULT_OUTPUT_GOLD_CSV = PROJECT_ROOT / "data" / "processed" / "gold_standard_labeled.csv"
DEFAULT_AUDIT_JSON = PROJECT_ROOT / "outputs" / "metrics" / "gold_standard_audit.json"
DEFAULT_DISAGREEMENTS_CSV = (
    PROJECT_ROOT / "data" / "interim" / "label_studio" / "kappa_disagreements.csv"
)

GOLD_STANDARD_COLUMNS = [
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

DISAGREEMENTS_COLUMNS = [
    "comment_id",
    "raw_text",
    "domain_category",
    "sampling_bucket",
    "annotator_1",
    "label_1",
    "annotator_2",
    "label_2",
    "llm_label",
    "llm_confidence",
]

_CACHED_NORMALIZER: tuple[str, int, Any] | None = None


def _load_module_from_path(module_name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_text_normalizer():
    """Prefer 02_normalization_pipeline.normalize_4layer; fallback to v1 monitor normalization."""
    global _CACHED_NORMALIZER
    if NORM_PIPELINE_PATH.exists():
        mtime_ns = NORM_PIPELINE_PATH.stat().st_mtime_ns
        if _CACHED_NORMALIZER and _CACHED_NORMALIZER[:2] == ("02", mtime_ns):
            return _CACHED_NORMALIZER[2]
        mod = _load_module_from_path("normalization_pipeline_02", NORM_PIPELINE_PATH)
        fn = getattr(mod, "normalize_4layer", None)
        if callable(fn):
            _CACHED_NORMALIZER = ("02", mtime_ns, fn)
            return fn

    mtime_ns = V1_SCRAPER_PATH.stat().st_mtime_ns
    if _CACHED_NORMALIZER and _CACHED_NORMALIZER[:2] == ("01", mtime_ns):
        return _CACHED_NORMALIZER[2]
    v1_mod = _load_module_from_path("scrape_youtube_raw_v1_fallback", V1_SCRAPER_PATH)
    analyze_fn = getattr(v1_mod, "analyze_comment_in_memory")
    _CACHED_NORMALIZER = ("01", mtime_ns, lambda text: analyze_fn(text)["normalized_space_merged"])
    return _CACHED_NORMALIZER[2]


def _extract_normalized_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        return str(result.get("normalized_text") or result.get("text") or "")
    if isinstance(result, (tuple, list)) and result:
        return str(result[0])
    return str(result or "")


def compute_normalized_group_key(raw_text: str) -> str:
    text_str = raw_text if isinstance(raw_text, str) else str(raw_text or "")
    normalizer = _get_text_normalizer()
    norm_text = _extract_normalized_text(normalizer(text_str))
    return hashlib.sha256(norm_text.encode("utf-8")).hexdigest()[:16]


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def _parse_label_value(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if int(value) in (0, 1) and float(value) in (0.0, 1.0):
            return int(value)
        return None
    normalized = str(value).strip().lower()
    if normalized in {"1", "judol (1)", "judol"}:
        return 1
    if normalized in {"0", "non-judol (0)", "non-judol", "non judol", "normal"}:
        return 0
    return None


def _canonical_annotator_from_fallback(fallback: str) -> str:
    stem = str(fallback or "").strip()
    if not stem:
        return fallback
    stripped = re.sub(r"^export_", "", stem, flags=re.IGNORECASE)
    stripped = re.sub(r"(?:_kappa|_utama)$", "", stripped, flags=re.IGNORECASE)
    if stripped and stripped != stem:
        return stripped.lower()
    return fallback


def _meaningful_annotator_str(val: Any) -> str | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return None
    s = str(val).strip()
    if not s or re.fullmatch(r"\d+", s):
        return None
    return s


def _extract_annotator_id(completed_by: Any, fallback: str) -> str:
    if isinstance(completed_by, dict):
        for key in ("username", "email", "name", "first_name", "id"):
            meaningful = _meaningful_annotator_str(completed_by.get(key))
            if meaningful is not None:
                return meaningful
        return _canonical_annotator_from_fallback(fallback)
    meaningful = _meaningful_annotator_str(completed_by)
    if meaningful is not None:
        return meaningful
    return _canonical_annotator_from_fallback(fallback)


def _parse_single_annotation(ann: dict[str, Any], source_file: Path) -> dict[str, Any] | None:
    if bool(ann.get("was_cancelled", False)):
        return None

    label: int | None = None
    needs_discussion = bool(ann.get("needs_discussion", False))

    for item in ann.get("result") or []:
        if not isinstance(item, dict):
            continue
        from_name = str(item.get("from_name") or "").strip().lower()
        value = item.get("value") or {}
        choices = value.get("choices")
        if isinstance(choices, str):
            choices = [choices]
        elif not isinstance(choices, list):
            choices = []

        if from_name in {"needs_discussion", "discussion", "flag"}:
            if choices:
                needs_discussion = True
            continue

        for choice in choices:
            if str(choice).strip().lower() in {"needs_discussion", "needs discussion"}:
                needs_discussion = True
                continue
            parsed = _parse_label_value(choice)
            if parsed is not None:
                label = parsed

    if label is None and "label" in ann:
        label = _parse_label_value(ann.get("label"))

    if label is None:
        return None

    annotator_id = _extract_annotator_id(ann.get("completed_by"), fallback=source_file.stem)
    return {
        "label": label,
        "needs_discussion": needs_discussion,
        "annotator_id": annotator_id,
        "source_file": source_file.name,
        "updated_at": str(ann.get("updated_at") or ann.get("created_at") or ""),
    }


def parse_label_studio_exports(exported_path: Path | str) -> dict[str, list[dict[str, Any]]]:
    path = Path(exported_path)
    if not path.exists():
        raise FileNotFoundError(f"Label Studio export path not found: {path}")

    json_files = [path] if path.is_file() else sorted(path.glob("*.json"))
    by_comment_id: dict[str, list[dict[str, Any]]] = {}

    for json_file in json_files:
        payload = json.loads(json_file.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            tasks = payload["tasks"] if isinstance(payload.get("tasks"), list) else [payload]
        elif isinstance(payload, list):
            tasks = payload
        else:
            raise ValueError(f"Unexpected JSON root type in {json_file}: {type(payload).__name__}")

        for task in tasks:
            if not isinstance(task, dict):
                continue
            data = task.get("data") or {}
            comment_id = str(data.get("comment_id") or "").strip()
            if not comment_id:
                raise ValueError(f"Label Studio task missing data.comment_id in {json_file}")

            task_anns = by_comment_id.setdefault(comment_id, [])
            raw_anns = task.get("annotations") or task.get("completions") or []
            for ann in raw_anns:
                if not isinstance(ann, dict):
                    continue
                parsed = _parse_single_annotation(ann, json_file)
                if parsed is not None:
                    task_anns.append({"comment_id": comment_id, **parsed})

    return by_comment_id


def _dedupe_and_sort_annotations(annotations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Keep latest annotation per annotator_id so re-exported files do not double-count.
    latest_by_annotator: dict[str, dict[str, Any]] = {}
    for ann in annotations:
        aid = str(ann["annotator_id"])
        prev = latest_by_annotator.get(aid)
        if prev is None or str(ann.get("updated_at", "")) >= str(prev.get("updated_at", "")):
            latest_by_annotator[aid] = ann
    return [latest_by_annotator[k] for k in sorted(latest_by_annotator)]


def compute_kappa_and_disagreements(
    kappa_records: list[dict[str, Any]],
    disagreements_csv_path: Path | str,
) -> dict[str, Any]:
    y1: list[int] = []
    y2: list[int] = []
    disagreements: list[dict[str, Any]] = []

    for record in kappa_records:
        if "is_kappa_subset" in record and not _parse_bool(record["is_kappa_subset"]):
            continue
        distinct_anns = _dedupe_and_sort_annotations(record.get("annotations") or [])
        if len(distinct_anns) < 2:
            continue

        ann1, ann2 = distinct_anns[0], distinct_anns[1]
        label1, label2 = int(ann1["label"]), int(ann2["label"])
        y1.append(label1)
        y2.append(label2)

        if label1 != label2:
            disagreements.append(
                {
                    "comment_id": record.get("comment_id", ""),
                    "raw_text": record.get("raw_text", ""),
                    "domain_category": record.get("domain_category", ""),
                    "sampling_bucket": record.get("sampling_bucket", ""),
                    "annotator_1": ann1["annotator_id"],
                    "label_1": label1,
                    "annotator_2": ann2["annotator_id"],
                    "label_2": label2,
                    "llm_label": record.get("llm_label", ""),
                    "llm_confidence": record.get("llm_confidence", ""),
                }
            )

    out_csv = Path(disagreements_csv_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=DISAGREEMENTS_COLUMNS)
        writer.writeheader()
        writer.writerows(disagreements)

    if not y1:
        return {
            "kappa": None,
            "n_overlap": 0,
            "n_disagreements": 0,
            "confusion_matrix": [[0, 0], [0, 0]],
            "meets_target_085": False,
        }

    cm = confusion_matrix(y1, y2, labels=[0, 1]).tolist()
    # sklearn returns NaN when all ratings fall into a single constant class.
    if len(set(y1) | set(y2)) == 1:
        kappa = 1.0
    else:
        raw_kappa = float(cohen_kappa_score(y1, y2))
        kappa = 1.0 if math.isnan(raw_kappa) and y1 == y2 else raw_kappa

    return {
        "kappa": kappa,
        "n_overlap": len(y1),
        "n_disagreements": len(disagreements),
        "confusion_matrix": cm,
        "meets_target_085": bool(kappa >= 0.85),
    }


def _load_consensus_overrides(consensus_csv: Path | str | None) -> dict[str, tuple[int, str]]:
    if consensus_csv is None:
        return {}
    path = Path(consensus_csv)
    if not path.exists():
        raise FileNotFoundError(f"Consensus CSV not found: {path}")

    overrides: dict[str, tuple[int, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = str(row.get("comment_id") or "").strip()
            if not cid:
                continue
            label = _parse_label_value(row.get("gold_label"))
            if label is None:
                raise ValueError(
                    f"Invalid gold_label {row.get('gold_label')!r} for comment_id={cid} in {path}"
                )
            annotator = str(row.get("annotator_id") or "").strip() or "consensus"
            overrides[cid] = (label, annotator)
    return overrides


def _read_csv_rows(csv_path: Path | str) -> list[dict[str, str]]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Pre-labeled CSV not found: {path}")
    csv.field_size_limit(min(sys.maxsize, 10_000_000))
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def merge_gold_standard(
    prelabeled_csv: Path | str,
    exported_dir: Path | str,
    output_gold_csv: Path | str,
    audit_json_path: Path | str,
    disagreements_csv_path: Path | str,
    consensus_csv: Path | str | None = None,
) -> dict[str, Any]:
    prelabeled_rows = _read_csv_rows(prelabeled_csv)
    exports_by_cid = parse_label_studio_exports(exported_dir)
    consensus_map = _load_consensus_overrides(consensus_csv)

    kappa_records: list[dict[str, Any]] = []
    for row in prelabeled_rows:
        if _parse_bool(row.get("is_kappa_subset")):
            cid = str(row.get("comment_id") or "").strip()
            kappa_records.append(
                {
                    "comment_id": cid,
                    "raw_text": row.get("raw_text", ""),
                    "domain_category": row.get("domain_category", ""),
                    "sampling_bucket": row.get("sampling_bucket", ""),
                    "llm_label": row.get("llm_label", ""),
                    "llm_confidence": row.get("llm_confidence", ""),
                    "annotations": exports_by_cid.get(cid, []),
                }
            )

    kappa_summary = compute_kappa_and_disagreements(kappa_records, disagreements_csv_path)

    merged_rows: list[dict[str, Any]] = []
    missing_annotation_ids: list[str] = []
    unresolved_disagreement_ids: list[str] = []
    consensus_applied = 0
    needs_discussion_count = 0
    label_counts: Counter[str] = Counter()
    bucket_breakdown: dict[str, dict[str, int]] = {}
    domain_counts: Counter[str] = Counter()
    annotator_counts: Counter[str] = Counter()
    group_keys: set[str] = set()
    llm_compared = 0
    llm_agreed = 0

    for row in prelabeled_rows:
        cid = str(row.get("comment_id") or "").strip()
        raw_text = row.get("raw_text", "")
        bucket = row.get("sampling_bucket", "")
        domain = row.get("domain_category", "")
        raw_anns = exports_by_cid.get(cid, [])
        distinct_anns = _dedupe_and_sort_annotations(raw_anns)

        if any(a.get("needs_discussion") for a in distinct_anns):
            needs_discussion_count += 1

        gold_label: int | str = ""
        annotator_id = ""

        if cid in consensus_map:
            gold_label, annotator_id = consensus_map[cid]
            consensus_applied += 1
        elif distinct_anns:
            distinct_labels = {int(a["label"]) for a in distinct_anns}
            annotator_id = ";".join(str(a["annotator_id"]) for a in distinct_anns)
            if len(distinct_labels) == 1:
                gold_label = next(iter(distinct_labels))
            else:
                unresolved_disagreement_ids.append(cid)
        else:
            missing_annotation_ids.append(cid)

        group_key = compute_normalized_group_key(raw_text)
        group_keys.add(group_key)

        merged_rows.append(
            {
                "comment_id": cid,
                "video_id": row.get("video_id", ""),
                "domain_category": domain,
                "source_batch": row.get("source_batch", ""),
                "sampling_bucket": bucket,
                "raw_text": raw_text,
                "llm_label": row.get("llm_label", ""),
                "llm_confidence": row.get("llm_confidence", ""),
                "gold_label": gold_label,
                "annotator_id": annotator_id,
                "normalized_group_key": group_key,
            }
        )

        label_key = str(gold_label) if gold_label in (0, 1) else "missing"
        label_counts[label_key] += 1
        b_stats = bucket_breakdown.setdefault(bucket, {"total": 0, "0": 0, "1": 0, "missing": 0})
        b_stats["total"] += 1
        b_stats[label_key] += 1
        domain_counts[domain] += 1
        if annotator_id:
            annotator_counts[annotator_id] += 1

        llm_parsed = _parse_label_value(row.get("llm_label"))
        if gold_label in (0, 1) and llm_parsed is not None:
            llm_compared += 1
            if int(gold_label) == llm_parsed:
                llm_agreed += 1

    out_gold = Path(output_gold_csv)
    out_gold.parent.mkdir(parents=True, exist_ok=True)
    with out_gold.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=GOLD_STANDARD_COLUMNS)
        writer.writeheader()
        writer.writerows(merged_rows)

    total_rows = len(merged_rows)
    missing_count = label_counts["missing"]
    is_complete = missing_count == 0 and len(unresolved_disagreement_ids) == 0

    audit_summary: dict[str, Any] = {
        "total_rows": total_rows,
        "labeled_rows": total_rows - missing_count,
        "missing_gold_label_count": missing_count,
        "unresolved_disagreement_count": len(unresolved_disagreement_ids),
        "consensus_overrides_applied": consensus_applied,
        "needs_discussion_count": needs_discussion_count,
        "is_complete": is_complete,
        "label_distribution": {
            "0": label_counts["0"],
            "1": label_counts["1"],
            "missing": missing_count,
        },
        "bucket_breakdown": bucket_breakdown,
        "domain_breakdown": dict(sorted(domain_counts.items())),
        "annotator_counts": dict(sorted(annotator_counts.items())),
        "unique_normalized_group_keys": len(group_keys),
        "llm_vs_gold_agreement": {
            "n_compared": llm_compared,
            "agreement_count": llm_agreed,
            "agreement_rate": (llm_agreed / llm_compared) if llm_compared else None,
        },
        "kappa_summary": kappa_summary,
        "sample_missing_comment_ids": missing_annotation_ids[:20],
        "sample_unresolved_disagreement_ids": unresolved_disagreement_ids[:20],
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    out_audit = Path(audit_json_path)
    out_audit.parent.mkdir(parents=True, exist_ok=True)
    out_audit.write_text(json.dumps(audit_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return audit_summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Merge Label Studio human annotations with pre-labeled candidates and compute Cohen's Kappa."
    )
    parser.add_argument(
        "--prelabeled-csv",
        type=Path,
        default=DEFAULT_PRELABELED_CSV,
        help="Path to prelabeled_llm_candidates.csv",
    )
    parser.add_argument(
        "--exported-dir",
        type=Path,
        default=DEFAULT_EXPORTED_DIR,
        help="Path to exported Label Studio JSON file or directory",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_GOLD_CSV,
        help="Path to write gold_standard_labeled.csv",
    )
    parser.add_argument(
        "--audit-json",
        type=Path,
        default=DEFAULT_AUDIT_JSON,
        help="Path to write gold_standard_audit.json",
    )
    parser.add_argument(
        "--disagreements-csv",
        type=Path,
        default=DEFAULT_DISAGREEMENTS_CSV,
        help="Path to write kappa_disagreements.csv",
    )
    parser.add_argument(
        "--consensus-csv",
        type=Path,
        default=None,
        help="Optional CSV with columns comment_id,gold_label for disagreement overrides",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    audit = merge_gold_standard(
        prelabeled_csv=args.prelabeled_csv,
        exported_dir=args.exported_dir,
        output_gold_csv=args.output_csv,
        audit_json_path=args.audit_json,
        disagreements_csv_path=args.disagreements_csv,
        consensus_csv=args.consensus_csv,
    )
    kappa = audit["kappa_summary"]["kappa"]
    kappa_str = f"{kappa:.4f}" if kappa is not None else "N/A"
    print(
        f"Merged {audit['labeled_rows']}/{audit['total_rows']} labeled rows "
        f"(missing={audit['missing_gold_label_count']}, "
        f"unresolved_disagreements={audit['unresolved_disagreement_count']}, "
        f"kappa={kappa_str})."
    )
    if not audit["is_complete"]:
        print(
            "Warning: gold_standard_labeled.csv is partial or has unresolved disagreements.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
