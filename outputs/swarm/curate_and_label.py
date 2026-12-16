"""Curation, deduplication, anti-leakage, and validation utilities for external_test_set.csv."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GOLD_CSV = PROJECT_ROOT / "data" / "processed" / "gold_standard_labeled.csv"
X_CANDIDATES_CSV = PROJECT_ROOT / "outputs" / "swarm" / "x_candidates.csv"
TIKTOK_CANDIDATES_CSV = PROJECT_ROOT / "outputs" / "swarm" / "tiktok_candidates.csv"
EXTERNAL_TEST_CSV = PROJECT_ROOT / "data" / "processed" / "external_test_set.csv"

REQUIRED_COLUMNS = [
    "comment_id",
    "platform",
    "source_url",
    "raw_text",
    "gold_label",
    "notes",
    "label_reason",
]

VALID_PLATFORMS = {"TikTok", "X"}
VALID_NOTES_POS = {"judol_obfuscated", "judol_plain"}
VALID_NOTES_NEG = {
    "hard_negative_slang",
    "hard_negative_anti_judol",
    "hard_negative_entity_or_font",
    "normal",
}
VALID_NOTES = VALID_NOTES_POS | VALID_NOTES_NEG


def load_gold_leakage_sets(gold_path: Path = GOLD_CSV) -> tuple[set[str], set[str]]:
    """Return (exact_raw_texts, stripped_lower_texts) from gold_standard_labeled.csv."""
    df = pd.read_csv(gold_path, encoding="utf-8-sig", keep_default_na=False)
    if "raw_text" not in df.columns:
        raise ValueError(f"Expected 'raw_text' in {gold_path}, found {df.columns.tolist()}")
    raw_texts = df["raw_text"].astype(str).tolist()
    exact_set = set(raw_texts)
    norm_set = {t.strip().casefold() for t in raw_texts if t.strip()}
    return exact_set, norm_set


def deduplicate_and_filter_candidates(
    candidate_paths: list[Path],
    gold_exact: set[str],
    gold_norm: set[str],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load candidate CSVs, preserve verbatim raw_text, deduplicate, and remove gold leakage."""
    frames: list[pd.DataFrame] = []
    stats = {
        "total_loaded": 0,
        "dropped_empty_text": 0,
        "dropped_gold_exact_leakage": 0,
        "flagged_gold_near_match": 0,
        "dropped_duplicate_raw_text": 0,
        "kept_candidates": 0,
    }

    for path in candidate_paths:
        if not path.exists():
            raise FileNotFoundError(f"Candidate CSV not found: {path}")
        df = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
        stats["total_loaded"] += len(df)
        df["_source_file"] = path.name
        frames.append(df)

    merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if merged.empty:
        return merged, stats

    seen_exact: set[str] = set()
    keep_rows: list[dict[str, object]] = []

    for row in merged.to_dict(orient="records"):
        raw = str(row.get("raw_text", ""))
        if raw.strip() == "":
            stats["dropped_empty_text"] += 1
            continue
        if raw in gold_exact:
            stats["dropped_gold_exact_leakage"] += 1
            continue
        if raw in seen_exact:
            stats["dropped_duplicate_raw_text"] += 1
            continue
        if raw.strip().casefold() in gold_norm:
            stats["flagged_gold_near_match"] += 1
            row["_near_gold_match"] = True
        else:
            row["_near_gold_match"] = False
        seen_exact.add(raw)
        keep_rows.append(row)

    out_df = pd.DataFrame(keep_rows)
    stats["kept_candidates"] = len(out_df)
    return out_df, stats


def validate_external_test_set(
    external_path: Path = EXTERNAL_TEST_CSV,
    gold_path: Path = GOLD_CSV,
) -> dict[str, object]:
    """Run schema, anti-leakage, round-trip CSV, and composition checks."""
    if not external_path.exists():
        raise FileNotFoundError(f"External test set not found: {external_path}")

    raw_bytes = external_path.read_bytes()
    has_utf8_bom = raw_bytes.startswith(b"\xef\xbb\xbf")

    with external_path.open("r", encoding="utf-8-sig", newline="") as f:
        csv_rows = list(csv.DictReader(f))

    df = pd.read_csv(external_path, encoding="utf-8-sig", keep_default_na=False)
    gold_exact, gold_norm = load_gold_leakage_sets(gold_path)

    errors: list[str] = []
    if not has_utf8_bom:
        errors.append("File does not start with UTF-8 BOM (utf-8-sig).")
    if len(csv_rows) != len(df):
        errors.append(f"csv.DictReader rows ({len(csv_rows)}) != pandas rows ({len(df)}).")
    if df.columns.tolist() != REQUIRED_COLUMNS:
        errors.append(f"Columns mismatch: {df.columns.tolist()} != {REQUIRED_COLUMNS}")
    if not (200 <= len(df) <= 300):
        errors.append(f"Row count {len(df)} outside [200, 300].")

    if df["comment_id"].duplicated().any():
        errors.append("Duplicate comment_id found.")
    if (df["comment_id"].astype(str).str.strip() == "").any():
        errors.append("Empty comment_id found.")

    if not set(df["platform"].unique()).issubset(VALID_PLATFORMS):
        errors.append(f"Invalid platform values: {set(df['platform'].unique()) - VALID_PLATFORMS}")

    if (df["source_url"].astype(str).str.strip() == "").any():
        errors.append("Empty source_url found.")

    if (df["raw_text"].astype(str).str.strip() == "").any():
        errors.append("Empty raw_text found.")
    if df["raw_text"].duplicated().any():
        errors.append("Duplicate raw_text found.")

    leakage = set(df["raw_text"].astype(str)).intersection(gold_exact)
    if leakage:
        errors.append(f"Gold leakage detected: {len(leakage)} identical raw_text rows.")

    near_leakage = {
        t for t in df["raw_text"].astype(str) if t.strip().casefold() in gold_norm
    }

    parsed_labels = []
    for idx, val in enumerate(df["gold_label"]):
        if str(val).strip() not in {"0", "1"}:
            errors.append(f"Row {idx} invalid gold_label: {val!r}")
        else:
            parsed_labels.append(int(str(val).strip()))

    if not set(df["notes"].unique()).issubset(VALID_NOTES):
        errors.append(f"Invalid notes values: {set(df['notes'].unique()) - VALID_NOTES}")

    if (df["label_reason"].astype(str).str.strip() == "").any():
        errors.append("Empty label_reason found.")

    if len(parsed_labels) == len(df):
        for idx, (lbl, note) in enumerate(zip(parsed_labels, df["notes"])):
            if lbl == 1 and note not in VALID_NOTES_POS:
                errors.append(f"Row {idx} gold_label=1 incompatible with notes={note!r}")
            if lbl == 0 and note not in VALID_NOTES_NEG:
                errors.append(f"Row {idx} gold_label=0 incompatible with notes={note!r}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "has_utf8_bom": has_utf8_bom,
        "n_rows": len(df),
        "platform_counts": df["platform"].value_counts().to_dict(),
        "label_counts": df["gold_label"].value_counts().to_dict(),
        "notes_counts": df["notes"].value_counts().to_dict(),
        "gold_exact_overlap": len(leakage),
        "gold_near_overlap_count": len(near_leakage),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate and validate external_test_set.csv")
    parser.add_argument("--mode", choices=("phase1", "dedup", "validate"), default="phase1")
    args = parser.parse_args()

    if args.mode == "phase1":
        gold_exact, gold_norm = load_gold_leakage_sets()
        print(
            f"Phase 1 ready: loaded {len(gold_exact)} unique gold raw_text "
            f"({len(gold_norm)} normalized forms) from {GOLD_CSV.name}."
        )
        print(f"X candidates exists: {X_CANDIDATES_CSV.exists()}")
        print(f"TikTok candidates exists: {TIKTOK_CANDIDATES_CSV.exists()}")
    elif args.mode == "dedup":
        gold_exact, gold_norm = load_gold_leakage_sets()
        paths = [p for p in (X_CANDIDATES_CSV, TIKTOK_CANDIDATES_CSV) if p.exists()]
        dedup_df, stats = deduplicate_and_filter_candidates(paths, gold_exact, gold_norm)
        print("Dedup stats:", stats)
        if not dedup_df.empty:
            print("By platform:\n", dedup_df["platform"].value_counts().to_dict())
            if "suggested_bucket" in dedup_df.columns:
                print("By suggested_bucket:\n", dedup_df["suggested_bucket"].value_counts().to_dict())
    elif args.mode == "validate":
        report = validate_external_test_set()
        print(report)
        if not report["valid"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
