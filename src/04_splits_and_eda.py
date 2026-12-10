import argparse
import csv
import hashlib
import importlib.util
import json
import os
import random
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion


SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NORM_PIPELINE_PATH = PROJECT_ROOT / "src" / "02_normalization_pipeline.py"

DEFAULT_V1_CSV = PROJECT_ROOT / "data" / "raw" / "raw_youtube_comments.csv"
DEFAULT_V2_CSV = PROJECT_ROOT / "data" / "raw" / "raw_youtube_comments_v2_extra.csv"
DEFAULT_GOLD_CSV = PROJECT_ROOT / "data" / "processed" / "gold_standard_labeled.csv"
DEFAULT_SPLITS_CSV = PROJECT_ROOT / "data" / "processed" / "cv_splits_seed42.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

CV_SPLIT_COLUMNS = [
    "comment_id",
    "gold_label",
    "normalized_group_key",
    "domain_category",
    "sampling_bucket",
    "fold",
]

OBFUSCATION_TYPES: tuple[str, ...] = (
    "unicode_styling",
    "homoglyph",
    "combining_marks",
    "separator_split",
    "space_split",
    "camelcase_merge",
    "leetspeak",
)

DEFAULT_TARGET_WORDS: list[str] = [
    "pulau777",
    "pulauwin",
    "gacor",
    "sport77",
    "deposit",
]

SEMANTIC_HIJACKING_PROBES: list[str] = [
    "pulau",
    "gacor",
    "berkah",
    "menang",
    "jp",
    "wd",
    "pulauwin",
    "mona4d",
    "pulau777",
    "sport77",
    "deposit",
    "maxwin",
    "slot",
    "depo",
    "timnas",
    "persib",
]

_NORM_MODULE_CACHE: Any | None = None


def set_seed(seed: int = SEED) -> None:
    """Lock Python, hash, and NumPy RNG seeds for deterministic execution."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def _load_normalization_module() -> Any:
    """Dynamically load src/02_normalization_pipeline.py via importlib."""
    global _NORM_MODULE_CACHE
    if _NORM_MODULE_CACHE is not None:
        return _NORM_MODULE_CACHE
    if not NORM_PIPELINE_PATH.exists():
        raise FileNotFoundError(f"Normalization pipeline not found: {NORM_PIPELINE_PATH}")
    spec = importlib.util.spec_from_file_location("normalization_pipeline_02", NORM_PIPELINE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {NORM_PIPELINE_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _NORM_MODULE_CACHE = mod
    return mod


def get_normalizers():
    """Return (normalize_raw_minimal, normalize_4layer) loaded dynamically from 02_normalization_pipeline."""
    mod = _load_normalization_module()
    return mod.normalize_raw_minimal, mod.normalize_4layer


def _read_csv_rows(path: Path | str) -> list[dict[str, str]]:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    csv.field_size_limit(min(sys.maxsize, 10_000_000))
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv_atomic(path: Path | str, fieldnames: Sequence[str], rows: Sequence[dict[str, Any]]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(fieldnames),
            lineterminator="\n",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, out_path)


def _write_json_atomic(path: Path | str, payload: Any) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, out_path)


def _parse_binary_label(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    s = str(value).strip()
    if s in {"0", "1"}:
        return int(s)
    try:
        num = float(s)
    except ValueError:
        return None
    if num in (0.0, 1.0):
        return int(num)
    return None


def _compute_group_key_fallback(raw_text: str) -> str:
    _, normalize_4layer = get_normalizers()
    norm_text = str(normalize_4layer(raw_text, profile="neural", return_meta=False))
    return hashlib.sha256(norm_text.encode("utf-8")).hexdigest()[:16]


def build_cv_splits(
    gold_csv: Path | str,
    out_splits_csv: Path | str,
    out_summary_json: Path | str | None = None,
    n_splits: int = 5,
    seed: int = SEED,
) -> dict[str, Any]:
    """Generate deterministic StratifiedGroupKFold splits grouped by normalized_group_key."""
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")

    set_seed(seed)
    rows = _read_csv_rows(gold_csv)
    if not rows:
        raise ValueError(f"Gold CSV is empty: {gold_csv}")

    available_cols = set(rows[0].keys())
    base_required = {"comment_id", "gold_label", "domain_category", "sampling_bucket"}
    missing_cols = sorted(base_required - available_cols)
    if missing_cols:
        raise ValueError(f"Gold CSV missing required columns {missing_cols}: {gold_csv}")
    if "normalized_group_key" not in available_cols and "raw_text" not in available_cols:
        raise ValueError(
            "Gold CSV must contain 'normalized_group_key' (or 'raw_text' to derive it)."
        )

    seen_cids: set[str] = set()
    labels: list[int] = []
    groups: list[str] = []
    domains: list[str] = []
    buckets: list[str] = []
    prepared_rows: list[dict[str, Any]] = []
    invalid_label_rows: list[str] = []

    for idx, row in enumerate(rows):
        cid = str(row.get("comment_id") or "").strip()
        if not cid:
            raise ValueError(f"Row {idx} has empty comment_id in {gold_csv}")
        if cid in seen_cids:
            raise ValueError(f"Duplicate comment_id {cid!r} in {gold_csv}")
        seen_cids.add(cid)

        label = _parse_binary_label(row.get("gold_label"))
        if label is None:
            invalid_label_rows.append(cid)
            continue

        group_key = str(row.get("normalized_group_key") or "").strip()
        if not group_key:
            group_key = _compute_group_key_fallback(str(row.get("raw_text") or ""))

        domain = str(row.get("domain_category") or "").strip() or "Unknown"
        bucket = str(row.get("sampling_bucket") or "").strip() or "Unknown"

        labels.append(label)
        groups.append(group_key)
        domains.append(domain)
        buckets.append(bucket)
        prepared_rows.append(
            {
                "comment_id": cid,
                "gold_label": label,
                "normalized_group_key": group_key,
                "domain_category": domain,
                "sampling_bucket": bucket,
            }
        )

    if invalid_label_rows:
        sample_bad = invalid_label_rows[:5]
        raise ValueError(
            f"Found {len(invalid_label_rows)} rows with missing/invalid gold_label in {gold_csv} "
            f"(sample comment_ids: {sample_bad})"
        )

    unique_groups = sorted(set(groups))
    if len(unique_groups) < n_splits:
        raise ValueError(
            f"Cannot create {n_splits} group folds from only {len(unique_groups)} unique groups."
        )

    label_counts = Counter(labels)
    if label_counts[0] < n_splits or label_counts[1] < n_splits:
        raise ValueError(
            f"Insufficient samples per class for n_splits={n_splits}: {dict(label_counts)}"
        )

    X_dummy = np.zeros(len(prepared_rows), dtype=np.int8)
    y_arr = np.asarray(labels, dtype=np.int64)
    groups_arr = np.asarray(groups, dtype=object)

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.full(len(prepared_rows), -1, dtype=np.int64)

    for fold_idx, (train_idx, val_idx) in enumerate(sgkf.split(X_dummy, y_arr, groups_arr)):
        train_groups = set(groups_arr[train_idx].tolist())
        val_groups = set(groups_arr[val_idx].tolist())
        overlap = train_groups & val_groups
        if overlap:
            raise AssertionError(
                f"Group leakage detected in fold {fold_idx}: {len(overlap)} overlapping groups"
            )
        folds[val_idx] = fold_idx

    if np.any(folds < 0) or np.any(folds >= n_splits):
        raise AssertionError("Some rows were not assigned a valid fold index.")

    group_to_folds: dict[str, set[int]] = defaultdict(set)
    for g, f in zip(groups, folds.tolist()):
        group_to_folds[g].add(int(f))
    leaked_groups = {g: sorted(fs) for g, fs in group_to_folds.items() if len(fs) > 1}
    if leaked_groups:
        raise AssertionError(f"Cross-fold group leakage detected for {len(leaked_groups)} groups.")

    for row, fold_idx in zip(prepared_rows, folds.tolist()):
        row["fold"] = int(fold_idx)

    _write_csv_atomic(out_splits_csv, CV_SPLIT_COLUMNS, prepared_rows)

    fold_summaries: list[dict[str, Any]] = []
    for fold_idx in range(n_splits):
        val_mask = folds == fold_idx
        train_mask = ~val_mask
        val_indices = np.flatnonzero(val_mask)
        train_indices = np.flatnonzero(train_mask)

        val_labels = Counter(int(labels[i]) for i in val_indices)
        val_domains = Counter(domains[i] for i in val_indices)
        val_buckets = Counter(buckets[i] for i in val_indices)
        val_groups = {groups[i] for i in val_indices}
        train_groups = {groups[i] for i in train_indices}
        overlap_count = len(val_groups & train_groups)
        if overlap_count != 0:
            raise AssertionError(f"Non-zero group overlap ({overlap_count}) in fold {fold_idx}")

        val_n = int(len(val_indices))
        pos_n = int(val_labels.get(1, 0))
        fold_summaries.append(
            {
                "fold": fold_idx,
                "val_rows": val_n,
                "train_rows": int(len(train_indices)),
                "unique_val_groups": len(val_groups),
                "unique_train_groups": len(train_groups),
                "group_overlap_count": overlap_count,
                "label_distribution": {
                    "0": int(val_labels.get(0, 0)),
                    "1": pos_n,
                },
                "positive_rate": (pos_n / val_n) if val_n > 0 else 0.0,
                "domain_distribution": dict(sorted(val_domains.items())),
                "sampling_bucket_distribution": dict(sorted(val_buckets.items())),
            }
        )

    summary: dict[str, Any] = {
        "seed": seed,
        "n_splits": n_splits,
        "total_rows": len(prepared_rows),
        "unique_groups": len(unique_groups),
        "group_leakage_count": 0,
        "overall_label_distribution": {
            "0": int(label_counts.get(0, 0)),
            "1": int(label_counts.get(1, 0)),
        },
        "overall_domain_distribution": dict(sorted(Counter(domains).items())),
        "overall_bucket_distribution": dict(sorted(Counter(buckets).items())),
        "folds": fold_summaries,
        "gold_csv": str(Path(gold_csv)),
        "splits_csv": str(Path(out_splits_csv)),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    if out_summary_json is not None:
        _write_json_atomic(out_summary_json, summary)
    return summary


def tokenize_whitespace(texts: Sequence[str], lowercase: bool = False) -> list[list[str]]:
    """Tokenize texts on whitespace without stripping Unicode or obfuscated tokens."""
    tokenized: list[list[str]] = []
    for text in texts:
        s = "" if text is None else str(text)
        if lowercase:
            s = s.lower()
        tokenized.append(s.split())
    return tokenized


def compute_vocabulary_shrinkage(
    raw_texts: Sequence[str],
    norm_texts: Sequence[str],
    lowercase_raw: bool = False,
) -> dict[str, Any]:
    """Compute vocabulary size reduction (%) between raw and normalized texts."""
    if len(raw_texts) != len(norm_texts):
        raise ValueError(
            f"Length mismatch: raw_texts ({len(raw_texts)}) != norm_texts ({len(norm_texts)})"
        )

    raw_docs = tokenize_whitespace(raw_texts, lowercase=lowercase_raw)
    norm_docs = tokenize_whitespace(norm_texts, lowercase=False)

    raw_vocab = {tok for toks in raw_docs for tok in toks}
    norm_vocab = {tok for toks in norm_docs for tok in toks}

    raw_vocab_size = len(raw_vocab)
    norm_vocab_size = len(norm_vocab)
    reduction_count = raw_vocab_size - norm_vocab_size
    shrinkage_pct = (reduction_count / raw_vocab_size * 100.0) if raw_vocab_size > 0 else 0.0

    raw_total_tokens = sum(len(toks) for toks in raw_docs)
    norm_total_tokens = sum(len(toks) for toks in norm_docs)

    return {
        "n_docs": len(raw_texts),
        "raw_vocab_size": raw_vocab_size,
        "norm_vocab_size": norm_vocab_size,
        "vocab_reduction_count": reduction_count,
        "vocab_shrinkage_pct": shrinkage_pct,
        "raw_total_tokens": raw_total_tokens,
        "norm_total_tokens": norm_total_tokens,
        "type_token_ratio_raw": (raw_vocab_size / raw_total_tokens) if raw_total_tokens > 0 else 0.0,
        "type_token_ratio_norm": (norm_vocab_size / norm_total_tokens) if norm_total_tokens > 0 else 0.0,
    }


def _evaluate_fold_oov(docs_tokens: Sequence[Sequence[str]], folds: Sequence[int]) -> list[dict[str, Any]]:
    unique_folds = sorted({int(f) for f in folds})
    fold_stats: list[dict[str, Any]] = []
    for fold_idx in unique_folds:
        train_vocab = {
            tok
            for toks, f in zip(docs_tokens, folds)
            if int(f) != fold_idx
            for tok in toks
        }
        val_tokens = [
            tok
            for toks, f in zip(docs_tokens, folds)
            if int(f) == fold_idx
            for tok in toks
        ]
        val_unique = set(val_tokens)
        oov_tokens = sum(1 for tok in val_tokens if tok not in train_vocab)
        oov_types = len(val_unique - train_vocab)
        fold_stats.append(
            {
                "fold": fold_idx,
                "train_vocab_size": len(train_vocab),
                "val_token_count": len(val_tokens),
                "val_unique_types": len(val_unique),
                "oov_token_count": oov_tokens,
                "oov_token_rate": (oov_tokens / len(val_tokens)) if val_tokens else 0.0,
                "oov_type_count": oov_types,
                "oov_type_rate": (oov_types / len(val_unique)) if val_unique else 0.0,
            }
        )
    return fold_stats


def compute_cross_fold_oov_reduction(
    raw_texts: Sequence[str],
    norm_texts: Sequence[str],
    folds: Sequence[int],
    lowercase_raw: bool = False,
) -> dict[str, Any]:
    """Compute cross-fold OOV rate and relative OOV reduction (%) for raw vs normalized texts."""
    if not (len(raw_texts) == len(norm_texts) == len(folds)):
        raise ValueError("raw_texts, norm_texts, and folds must have identical lengths.")
    if not raw_texts:
        raise ValueError("Cannot compute cross-fold OOV reduction on empty input.")

    raw_docs = tokenize_whitespace(raw_texts, lowercase=lowercase_raw)
    norm_docs = tokenize_whitespace(norm_texts, lowercase=False)

    raw_fold_stats = _evaluate_fold_oov(raw_docs, folds)
    norm_fold_stats = _evaluate_fold_oov(norm_docs, folds)

    raw_tok_rates = [s["oov_token_rate"] for s in raw_fold_stats]
    norm_tok_rates = [s["oov_token_rate"] for s in norm_fold_stats]
    raw_type_rates = [s["oov_type_rate"] for s in raw_fold_stats]
    norm_type_rates = [s["oov_type_rate"] for s in norm_fold_stats]

    raw_mean_tok = float(statistics.fmean(raw_tok_rates))
    norm_mean_tok = float(statistics.fmean(norm_tok_rates))
    raw_mean_type = float(statistics.fmean(raw_type_rates))
    norm_mean_type = float(statistics.fmean(norm_type_rates))

    tok_reduction_pct = (
        ((raw_mean_tok - norm_mean_tok) / raw_mean_tok) * 100.0 if raw_mean_tok > 0 else 0.0
    )
    type_reduction_pct = (
        ((raw_mean_type - norm_mean_type) / raw_mean_type) * 100.0 if raw_mean_type > 0 else 0.0
    )

    per_fold = []
    for raw_s, norm_s in zip(raw_fold_stats, norm_fold_stats):
        per_fold.append(
            {
                "fold": raw_s["fold"],
                "raw_oov_token_rate": raw_s["oov_token_rate"],
                "norm_oov_token_rate": norm_s["oov_token_rate"],
                "raw_oov_type_rate": raw_s["oov_type_rate"],
                "norm_oov_type_rate": norm_s["oov_type_rate"],
                "raw_train_vocab_size": raw_s["train_vocab_size"],
                "norm_train_vocab_size": norm_s["train_vocab_size"],
            }
        )

    return {
        "n_folds": len(raw_fold_stats),
        "raw_mean_oov_token_rate": raw_mean_tok,
        "raw_std_oov_token_rate": float(statistics.pstdev(raw_tok_rates)),
        "norm_mean_oov_token_rate": norm_mean_tok,
        "norm_std_oov_token_rate": float(statistics.pstdev(norm_tok_rates)),
        "oov_token_reduction_pct": tok_reduction_pct,
        "oov_token_absolute_drop_pp": (raw_mean_tok - norm_mean_tok) * 100.0,
        "raw_mean_oov_type_rate": raw_mean_type,
        "norm_mean_oov_type_rate": norm_mean_type,
        "oov_type_reduction_pct": type_reduction_pct,
        "oov_type_absolute_drop_pp": (raw_mean_type - norm_mean_type) * 100.0,
        "per_fold": per_fold,
    }


def compute_obfuscation_by_domain(
    records: Sequence[dict[str, Any]],
    text_col: str = "raw_text",
    domain_col: str = "domain_category",
    label_col: str = "gold_label",
) -> dict[str, Any]:
    """Count all 7 obfuscation types across domains using normalize_4layer(..., return_meta=True)."""
    _, normalize_4layer = get_normalizers()

    domain_totals: Counter[str] = Counter()
    domain_obf_rows: Counter[str] = Counter()
    domain_zw_rows: Counter[str] = Counter()
    domain_type_counts: dict[str, Counter[str]] = defaultdict(Counter)
    overall_type_counts: Counter[str] = Counter()
    label_obf_counts: dict[str, Counter[str]] = defaultdict(Counter)
    label_totals: Counter[str] = Counter()

    for row in records:
        text = str(row.get(text_col) or "")
        domain = str(row.get(domain_col) or "").strip() or "Unknown"
        meta = normalize_4layer(text, profile="neural", return_meta=True)
        assert isinstance(meta, dict)

        domain_totals[domain] += 1
        if meta["zero_width_count"] > 0:
            domain_zw_rows[domain] += 1

        parsed_label = _parse_binary_label(row.get(label_col)) if label_col in row else None
        if parsed_label is not None:
            lkey = str(parsed_label)
            label_totals[lkey] += 1
            if meta["has_obfuscation"]:
                label_obf_counts[lkey]["_any"] += 1
            for obf_t in meta["obfuscation_types"]:
                label_obf_counts[lkey][obf_t] += 1

        if meta["has_obfuscation"]:
            domain_obf_rows[domain] += 1
            for obf_t in meta["obfuscation_types"]:
                domain_type_counts[domain][obf_t] += 1
                overall_type_counts[obf_t] += 1

    table_rows: list[dict[str, Any]] = []
    by_domain: dict[str, dict[str, Any]] = {}
    for domain in sorted(domain_totals):
        n_dom = domain_totals[domain]
        obf_n = domain_obf_rows[domain]
        counts = {obf_t: int(domain_type_counts[domain].get(obf_t, 0)) for obf_t in OBFUSCATION_TYPES}
        pcts = {
            f"{obf_t}_pct": (counts[obf_t] / n_dom * 100.0) if n_dom > 0 else 0.0
            for obf_t in OBFUSCATION_TYPES
        }
        entry = {
            "domain_category": domain,
            "total_rows": n_dom,
            "obfuscated_rows": obf_n,
            "obfuscated_pct": (obf_n / n_dom * 100.0) if n_dom > 0 else 0.0,
            "zero_width_nonzero_rows": int(domain_zw_rows[domain]),
            **counts,
            **pcts,
        }
        by_domain[domain] = entry
        table_rows.append(entry)

    total_n = sum(domain_totals.values())
    total_obf = sum(domain_obf_rows.values())
    overall_counts = {obf_t: int(overall_type_counts.get(obf_t, 0)) for obf_t in OBFUSCATION_TYPES}
    by_label = {}
    for lkey in sorted(label_totals):
        ln = label_totals[lkey]
        any_obf = int(label_obf_counts[lkey].get("_any", 0))
        by_label[lkey] = {
            "total_rows": ln,
            "obfuscated_rows": any_obf,
            "obfuscated_pct": (any_obf / ln * 100.0) if ln > 0 else 0.0,
            "type_counts": {obf_t: int(label_obf_counts[lkey].get(obf_t, 0)) for obf_t in OBFUSCATION_TYPES},
        }

    return {
        "total_rows": total_n,
        "obfuscated_rows": total_obf,
        "obfuscated_pct": (total_obf / total_n * 100.0) if total_n > 0 else 0.0,
        "overall_type_counts": overall_counts,
        "by_domain": by_domain,
        "by_label": by_label,
        "table_rows": table_rows,
    }


def _summarize_numeric_series(values: Sequence[int]) -> dict[str, float | int]:
    if not values:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0,
            "p25": 0.0,
            "median": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": int(np.min(arr)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.percentile(arr, 50)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": int(np.max(arr)),
    }


def compute_text_length_stats(
    raw_texts: Sequence[str],
    norm_texts: Sequence[str],
    labels: Sequence[int],
) -> dict[str, Any]:
    """Summarize character and word length distributions for Judol vs Non-Judol."""
    if not (len(raw_texts) == len(norm_texts) == len(labels)):
        raise ValueError("raw_texts, norm_texts, and labels must have the same length.")

    subsets = {
        "all": list(range(len(labels))),
        "non_judol_0": [i for i, y in enumerate(labels) if int(y) == 0],
        "judol_1": [i for i, y in enumerate(labels) if int(y) == 1],
    }

    result: dict[str, Any] = {}
    table_rows: list[dict[str, Any]] = []
    for subset_name, idxs in subsets.items():
        raw_chars = [len(raw_texts[i]) for i in idxs]
        raw_words = [len(raw_texts[i].split()) for i in idxs]
        norm_chars = [len(norm_texts[i]) for i in idxs]
        norm_words = [len(norm_texts[i].split()) for i in idxs]
        subset_metrics = {
            "raw_char_len": _summarize_numeric_series(raw_chars),
            "raw_word_len": _summarize_numeric_series(raw_words),
            "norm_char_len": _summarize_numeric_series(norm_chars),
            "norm_word_len": _summarize_numeric_series(norm_words),
        }
        result[subset_name] = subset_metrics
        for metric_name, stats_dict in subset_metrics.items():
            table_rows.append({"subset": subset_name, "metric": metric_name, **stats_dict})

    result["table_rows"] = table_rows
    return result


def plot_vocab_and_oov_shrinkage(
    vocab_stats: dict[str, Any],
    oov_stats: dict[str, Any],
    out_png: Path | str,
) -> dict[str, Any]:
    """Plot Vocabulary Shrinkage and Cross-Fold OOV Reduction (300 DPI PNG; lazy matplotlib)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        return {"status": "skipped_missing_dependency", "figure": str(out_png), "reason": str(exc)}

    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)

    bars1 = axes[0].bar(
        ["Raw Minimal", "4-Layer Norm"],
        [vocab_stats["raw_vocab_size"], vocab_stats["norm_vocab_size"]],
        color=["#C0392B", "#1F618D"],
        width=0.55,
    )
    axes[0].set_title(f"Vocabulary Size (Shrinkage: {vocab_stats['vocab_shrinkage_pct']:.2f}%)")
    axes[0].set_ylabel("Unique Whitespace Tokens")
    for bar in bars1:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, h, f"{int(h):,}", ha="center", va="bottom", fontsize=9)

    raw_oov_pct = oov_stats["raw_mean_oov_token_rate"] * 100.0
    norm_oov_pct = oov_stats["norm_mean_oov_token_rate"] * 100.0
    bars2 = axes[1].bar(
        ["Raw Minimal", "4-Layer Norm"],
        [raw_oov_pct, norm_oov_pct],
        color=["#C0392B", "#1F618D"],
        width=0.55,
    )
    axes[1].set_title(f"5-Fold Mean OOV Token Rate (Rel. Drop: {oov_stats['oov_token_reduction_pct']:.2f}%)")
    axes[1].set_ylabel("OOV Token Rate (%)")
    for bar in bars2:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, h, f"{h:.2f}%", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {"status": "saved", "figure": str(out_path), "dpi": 300}


def plot_obfuscation_by_domain(
    obf_summary: dict[str, Any],
    out_png: Path | str,
) -> dict[str, Any]:
    """Plot frequency heatmap of the 7 obfuscation types across domains (300 DPI PNG)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        return {"status": "skipped_missing_dependency", "figure": str(out_png), "reason": str(exc)}

    try:
        import seaborn as sns
    except ImportError:
        sns = None  # type: ignore[assignment]

    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    domains = sorted(obf_summary["by_domain"].keys())
    matrix = np.array(
        [[obf_summary["by_domain"][d][obf_t] for obf_t in OBFUSCATION_TYPES] for d in domains],
        dtype=np.float64,
    )

    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=300)
    if sns is not None:
        sns.heatmap(
            matrix,
            annot=True,
            fmt=".0f",
            cmap="YlOrRd",
            xticklabels=list(OBFUSCATION_TYPES),
            yticklabels=domains,
            ax=ax,
        )
    else:
        im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")
        fig.colorbar(im, ax=ax)
        ax.set_xticks(range(len(OBFUSCATION_TYPES)))
        ax.set_xticklabels(list(OBFUSCATION_TYPES), rotation=30, ha="right")
        ax.set_yticks(range(len(domains)))
        ax.set_yticklabels(domains)
        for i in range(len(domains)):
            for j in range(len(OBFUSCATION_TYPES)):
                ax.text(j, i, f"{int(matrix[i, j])}", ha="center", va="center", color="black", fontsize=8)

    ax.set_title("Frequency of 7 Obfuscation Types Across YouTube Domains")
    ax.set_xlabel("Obfuscation Type")
    ax.set_ylabel("Domain Category")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {"status": "saved", "figure": str(out_path), "dpi": 300}


def plot_text_length_distribution(
    raw_texts: Sequence[str],
    norm_texts: Sequence[str],
    labels: Sequence[int],
    out_png: Path | str,
) -> dict[str, Any]:
    """Plot character and word length distributions for Judol vs Non-Judol (300 DPI PNG)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        return {"status": "skipped_missing_dependency", "figure": str(out_png), "reason": str(exc)}

    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    judol_words = [len(norm_texts[i].split()) for i, y in enumerate(labels) if int(y) == 1]
    non_judol_words = [len(norm_texts[i].split()) for i, y in enumerate(labels) if int(y) == 0]
    judol_chars = [len(raw_texts[i]) for i, y in enumerate(labels) if int(y) == 1]
    non_judol_chars = [len(raw_texts[i]) for i, y in enumerate(labels) if int(y) == 0]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)
    max_words = max([10, *(judol_words or [0]), *(non_judol_words or [0])])
    bins_w = np.linspace(0, min(100, max_words), 30)
    if non_judol_words:
        axes[0].hist(non_judol_words, bins=bins_w, alpha=0.6, density=True, label="Non-Judol (0)", color="#2E86C1")
    if judol_words:
        axes[0].hist(judol_words, bins=bins_w, alpha=0.6, density=True, label="Judol (1)", color="#C0392B")
    axes[0].set_title("Normalized Word Count Distribution")
    axes[0].set_xlabel("Word Count (4-Layer Normalized)")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    max_chars = max([50, *(judol_chars or [0]), *(non_judol_chars or [0])])
    bins_c = np.linspace(0, min(500, max_chars), 30)
    if non_judol_chars:
        axes[1].hist(non_judol_chars, bins=bins_c, alpha=0.6, density=True, label="Non-Judol (0)", color="#2E86C1")
    if judol_chars:
        axes[1].hist(judol_chars, bins=bins_c, alpha=0.6, density=True, label="Judol (1)", color="#C0392B")
    axes[1].set_title("Raw Character Length Distribution")
    axes[1].set_xlabel("Character Count (Raw Minimal)")
    axes[1].set_ylabel("Density")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {"status": "saved", "figure": str(out_path), "dpi": 300}


def plot_comparative_wordcloud(
    norm_lexical_texts: Sequence[str],
    labels: Sequence[int],
    raw_texts: Sequence[str],
    out_png: Path | str,
    seed: int = SEED,
) -> dict[str, Any]:
    """Plot comparative Word Clouds for Judol vs Non-Judol (300 DPI PNG; lazy wordcloud/matplotlib)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from wordcloud import WordCloud
    except ImportError as exc:
        return {"status": "skipped_missing_dependency", "figure": str(out_png), "reason": str(exc)}

    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    judol_norm_text = " ".join(norm_lexical_texts[i] for i, y in enumerate(labels) if int(y) == 1).strip()
    non_judol_norm_text = " ".join(norm_lexical_texts[i] for i, y in enumerate(labels) if int(y) == 0).strip()
    judol_raw_text = " ".join(raw_texts[i] for i, y in enumerate(labels) if int(y) == 1).strip()

    panels = [
        ("Judol (1) — Raw Minimal", judol_raw_text or "empty", "Reds"),
        ("Judol (1) — 4-Layer Normalized", judol_norm_text or "empty", "Oranges"),
        ("Non-Judol (0) — 4-Layer Normalized", non_judol_norm_text or "empty", "Blues"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=300)
    for ax, (title, corpus_str, cmap) in zip(axes, panels):
        wc = WordCloud(
            width=800,
            height=500,
            background_color="white",
            colormap=cmap,
            random_state=seed,
            collocations=False,
        ).generate(corpus_str)
        ax.imshow(wc, interpolation="bilinear")
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {"status": "saved", "figure": str(out_path), "dpi": 300}


def _build_tfidf_union(max_features_per_branch: int = 12500) -> FeatureUnion:
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        smooth_idf=True,
        sublinear_tf=True,
        max_features=max_features_per_branch,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        smooth_idf=True,
        sublinear_tf=True,
        max_features=max_features_per_branch,
    )
    return FeatureUnion([("word", word_vec), ("char", char_vec)])


def _measure_single_tfidf_sparsity(
    texts: Sequence[str],
    max_features_per_branch: int = 12500,
) -> dict[str, Any]:
    non_empty = [t if t.strip() else " " for t in texts]
    union = _build_tfidf_union(max_features_per_branch=max_features_per_branch)
    try:
        X = union.fit_transform(non_empty)
    except ValueError:
        return {
            "n_docs": len(non_empty),
            "n_features": 0,
            "word_n_features": 0,
            "char_n_features": 0,
            "nnz": 0,
            "density_pct": 0.0,
            "sparsity_pct": 100.0,
            "avg_nonzero_per_doc": 0.0,
        }

    n_docs, n_features = X.shape
    total_cells = n_docs * n_features
    nnz = int(X.nnz)
    density_pct = (nnz / total_cells * 100.0) if total_cells > 0 else 0.0
    sparsity_pct = (1.0 - (nnz / total_cells)) * 100.0 if total_cells > 0 else 100.0

    word_tr = union.transformer_list[0][1]
    char_tr = union.transformer_list[1][1]
    word_n = len(getattr(word_tr, "vocabulary_", {}))
    char_n = len(getattr(char_tr, "vocabulary_", {}))

    return {
        "n_docs": int(n_docs),
        "n_features": int(n_features),
        "word_n_features": int(word_n),
        "char_n_features": int(char_n),
        "nnz": nnz,
        "density_pct": density_pct,
        "sparsity_pct": sparsity_pct,
        "avg_nonzero_per_doc": (nnz / n_docs) if n_docs > 0 else 0.0,
    }


def compute_tfidf_sparsity_comparison(
    raw_texts: Sequence[str],
    norm_lexical_texts: Sequence[str],
    max_features_per_branch: int = 12500,
) -> dict[str, Any]:
    """Compare TF-IDF Word+Char FeatureUnion sparsity (%) between raw and normalized texts."""
    if len(raw_texts) != len(norm_lexical_texts):
        raise ValueError("raw_texts and norm_lexical_texts must have the same length.")
    if not raw_texts:
        raise ValueError("Cannot compute TF-IDF sparsity on empty input.")

    raw_stats = _measure_single_tfidf_sparsity(raw_texts, max_features_per_branch=max_features_per_branch)
    norm_stats = _measure_single_tfidf_sparsity(
        norm_lexical_texts,
        max_features_per_branch=max_features_per_branch,
    )

    raw_feat = raw_stats["n_features"]
    norm_feat = norm_stats["n_features"]
    feature_reduction_pct = ((raw_feat - norm_feat) / raw_feat * 100.0) if raw_feat > 0 else 0.0

    return {
        "max_features_per_branch": max_features_per_branch,
        "raw": raw_stats,
        "normalized_lexical": norm_stats,
        "sparsity_delta_pp": norm_stats["sparsity_pct"] - raw_stats["sparsity_pct"],
        "density_ratio_norm_over_raw": (
            norm_stats["density_pct"] / raw_stats["density_pct"]
            if raw_stats["density_pct"] > 0
            else 0.0
        ),
        "feature_count_reduction_pct": feature_reduction_pct,
    }


def plot_tfidf_sparsity(sparsity_summary: dict[str, Any], out_png: Path | str) -> dict[str, Any]:
    """Plot TF-IDF density/sparsity comparison (300 DPI PNG; lazy matplotlib)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        return {"status": "skipped_missing_dependency", "figure": str(out_png), "reason": str(exc)}

    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_s = sparsity_summary["raw"]
    norm_s = sparsity_summary["normalized_lexical"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)
    b1 = axes[0].bar(
        ["Raw Minimal", "Normalized Lexical"],
        [raw_s["sparsity_pct"], norm_s["sparsity_pct"]],
        color=["#C0392B", "#1F618D"],
        width=0.5,
    )
    axes[0].set_title("TF-IDF FeatureUnion Matrix Sparsity (%)")
    axes[0].set_ylabel("Sparsity (%)")
    axes[0].set_ylim(min(90.0, raw_s["sparsity_pct"], norm_s["sparsity_pct"]) - 1.0, 100.2)
    for bar in b1:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, h, f"{h:.4f}%", ha="center", va="bottom", fontsize=9)

    b2 = axes[1].bar(
        ["Raw Minimal", "Normalized Lexical"],
        [raw_s["avg_nonzero_per_doc"], norm_s["avg_nonzero_per_doc"]],
        color=["#C0392B", "#1F618D"],
        width=0.5,
    )
    axes[1].set_title("Mean Non-Zero TF-IDF Entries per Comment")
    axes[1].set_ylabel("Avg NNZ / Doc")
    for bar in b2:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, h, f"{h:.1f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {"status": "saved", "figure": str(out_path), "dpi": 300}


def load_unsupervised_corpus(
    input_csv: Path | str | None = None,
    v1_csv: Path | str = DEFAULT_V1_CSV,
    v2_csv: Path | str = DEFAULT_V2_CSV,
    limit: int | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Load non-empty raw comments (default: v1 + v2_extra deduplicated by comment_id) read-only."""
    sources = [Path(input_csv)] if input_csv is not None else [Path(v1_csv), Path(v2_csv)]
    raw_texts: list[str] = []
    seen_cids: set[str] = set()
    total_input_rows = 0
    dropped_empty_rows = 0
    dropped_duplicate_rows = 0

    csv.field_size_limit(min(sys.maxsize, 10_000_000))
    for src in sources:
        if not src.exists():
            raise FileNotFoundError(f"CSV file not found: {src}")
        with src.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                total_input_rows += 1
                cid = str(row.get("comment_id") or "").strip()
                if cid:
                    if cid in seen_cids:
                        dropped_duplicate_rows += 1
                        continue
                    seen_cids.add(cid)

                text = str(row.get("raw_text") or "")
                if not text.strip():
                    dropped_empty_rows += 1
                    continue
                raw_texts.append(text)
                if limit is not None and len(raw_texts) >= limit:
                    break
        if limit is not None and len(raw_texts) >= limit:
            break

    meta = {
        "sources": [str(s) for s in sources],
        "total_input_rows": total_input_rows,
        "dropped_empty_rows": dropped_empty_rows,
        "dropped_duplicate_rows": dropped_duplicate_rows,
        "loaded_rows": len(raw_texts),
        "limit": limit,
    }
    return raw_texts, meta


def top_k_cosine_neighbors(
    query_word: str,
    embeddings: dict[str, np.ndarray] | tuple[Sequence[str], np.ndarray],
    k: int = 5,
) -> list[dict[str, Any]]:
    """Compute Top-K cosine similarity nearest neighbors in pure NumPy."""
    if isinstance(embeddings, dict):
        words = list(embeddings.keys())
        if not words:
            return []
        matrix = np.vstack([np.asarray(embeddings[w], dtype=np.float64) for w in words])
    else:
        words = list(embeddings[0])
        matrix = np.asarray(embeddings[1], dtype=np.float64)

    if query_word not in words:
        raise KeyError(f"Query word {query_word!r} not found in embeddings.")
    if k <= 0 or len(words) <= 1:
        return []

    q_idx = words.index(query_word)
    q_vec = matrix[q_idx]
    q_norm = float(np.linalg.norm(q_vec))
    if q_norm == 0.0:
        return []

    norms = np.linalg.norm(matrix, axis=1)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    sims = (matrix @ q_vec) / (safe_norms * q_norm)
    sims[norms == 0.0] = -1.0
    sims[q_idx] = -np.inf

    order = np.argsort(-sims, kind="mergesort")
    results: list[dict[str, Any]] = []
    for idx in order:
        if len(results) >= k:
            break
        if idx == q_idx or not np.isfinite(sims[idx]):
            continue
        results.append(
            {
                "rank": len(results) + 1,
                "word": words[int(idx)],
                "cosine_similarity": float(sims[int(idx)]),
            }
        )
    return results


def train_eda_fasttext_and_hijacking(
    raw_texts: Sequence[str],
    target_words: Sequence[str] = DEFAULT_TARGET_WORDS,
    probe_words: Sequence[str] = SEMANTIC_HIJACKING_PROBES,
    vector_size: int = 200,
    window: int = 5,
    min_count: int = 3,
    epochs: int = 10,
    seed: int = SEED,
    save_model_path: Path | None = None,
    out_neighbors_csv: Path | None = None,
    out_plot_png: Path | None = None,
) -> dict[str, Any]:
    """Train unsupervised Custom FastText (lazy gensim) and produce Top-5 neighbors + 2D projection."""
    try:
        from gensim.models import FastText
    except ImportError as exc:
        return {
            "status": "skipped_missing_dependency",
            "missing": ["gensim"],
            "reason": str(exc),
        }

    set_seed(seed)
    _, normalize_4layer = get_normalizers()

    tokenized_docs: list[list[str]] = []
    for text in raw_texts:
        norm = str(normalize_4layer(text, profile="neural", return_meta=False))
        toks = norm.split()
        if toks:
            tokenized_docs.append(toks)

    if not tokenized_docs:
        raise ValueError("No non-empty normalized documents available for FastText training.")

    model = FastText(
        sentences=tokenized_docs,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=1,
        min_n=3,
        max_n=5,
        epochs=epochs,
        workers=1,
        seed=seed,
    )

    if save_model_path is not None:
        save_p = Path(save_model_path)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(save_p))

    neighbors_by_target: dict[str, list[dict[str, Any]]] = {}
    neighbor_rows: list[dict[str, Any]] = []
    for target in target_words:
        try:
            top5 = model.wv.most_similar(target, topn=5)
            items = [
                {"rank": idx + 1, "neighbor": w, "cosine_similarity": float(sim)}
                for idx, (w, sim) in enumerate(top5)
            ]
        except KeyError:
            items = []
        neighbors_by_target[target] = items
        for item in items:
            neighbor_rows.append(
                {
                    "target_word": target,
                    "rank": item["rank"],
                    "neighbor": item["neighbor"],
                    "cosine_similarity": item["cosine_similarity"],
                }
            )

    if out_neighbors_csv is not None:
        _write_csv_atomic(
            out_neighbors_csv,
            ["target_word", "rank", "neighbor", "cosine_similarity"],
            neighbor_rows,
        )

    probe_vocab: list[str] = []
    seen_words: set[str] = set()
    for w in probe_words:
        if w not in seen_words:
            try:
                _ = model.wv[w]
                probe_vocab.append(w)
                seen_words.add(w)
                for nb, _ in model.wv.most_similar(w, topn=3):
                    if nb not in seen_words:
                        probe_vocab.append(nb)
                        seen_words.add(nb)
            except KeyError:
                continue

    plot_status: dict[str, Any] = {"status": "skipped_no_plot_path"}
    projection_method = "none"
    coords_2d: list[dict[str, Any]] = []

    if len(probe_vocab) >= 4:
        vectors = np.vstack([model.wv[w] for w in probe_vocab])
        try:
            from umap import UMAP

            reducer = UMAP(
                n_components=2,
                n_neighbors=min(10, len(probe_vocab) - 1),
                min_dist=0.15,
                metric="cosine",
                random_state=seed,
            )
            proj = reducer.fit_transform(vectors)
            projection_method = "umap"
        except ImportError:
            from sklearn.manifold import TSNE

            perplexity = min(15, max(2, len(probe_vocab) // 3))
            if perplexity >= len(probe_vocab):
                perplexity = max(1, len(probe_vocab) - 1)
            reducer = TSNE(
                n_components=2,
                perplexity=perplexity,
                metric="cosine",
                init="pca",
                learning_rate="auto",
                random_state=seed,
            )
            proj = reducer.fit_transform(vectors)
            projection_method = "tsne"

        probe_set = set(probe_words)
        coords_2d = [
            {
                "word": w,
                "x": float(proj[i, 0]),
                "y": float(proj[i, 1]),
                "is_probe": w in probe_set,
            }
            for i, w in enumerate(probe_vocab)
        ]

        if out_plot_png is not None:
            try:
                import matplotlib

                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                plot_path = Path(out_plot_png)
                plot_path.parent.mkdir(parents=True, exist_ok=True)
                fig, ax = plt.subplots(figsize=(10, 7), dpi=300)
                for item in coords_2d:
                    is_p = item["is_probe"]
                    ax.scatter(
                        item["x"],
                        item["y"],
                        c="#C0392B" if is_p else "#2E86C1",
                        s=90 if is_p else 35,
                        alpha=0.9 if is_p else 0.7,
                    )
                    ax.annotate(
                        item["word"],
                        (item["x"], item["y"]),
                        fontsize=9 if is_p else 7.5,
                        fontweight="bold" if is_p else "normal",
                        xytext=(4, 3),
                        textcoords="offset points",
                    )
                ax.set_title(f"Semantic Hijacking Embedding Map ({projection_method.upper()} 2D, FastText)")
                ax.set_xlabel("Dimension 1")
                ax.set_ylabel("Dimension 2")
                fig.tight_layout()
                fig.savefig(plot_path, dpi=300, bbox_inches="tight")
                plt.close(fig)
                plot_status = {"status": "saved", "figure": str(plot_path), "dpi": 300}
            except ImportError as exc:
                plot_status = {
                    "status": "skipped_missing_dependency",
                    "figure": str(out_plot_png),
                    "reason": str(exc),
                }

    return {
        "status": "completed",
        "corpus_docs": len(tokenized_docs),
        "vocab_size": len(model.wv),
        "vector_size": vector_size,
        "epochs": epochs,
        "neighbors": neighbors_by_target,
        "projection_method": projection_method,
        "projection_points": len(coords_2d),
        "plot_status": plot_status,
        "model_path": str(save_model_path) if save_model_path is not None else None,
    }


def _load_gold_and_splits_joined(gold_csv: Path, splits_csv: Path) -> list[dict[str, Any]]:
    gold_rows = {str(r["comment_id"]).strip(): r for r in _read_csv_rows(gold_csv)}
    split_rows = _read_csv_rows(splits_csv)
    joined: list[dict[str, Any]] = []
    for srow in split_rows:
        cid = str(srow["comment_id"]).strip()
        grow = gold_rows.get(cid)
        if grow is None:
            raise KeyError(f"comment_id {cid!r} in splits CSV missing from gold CSV {gold_csv}")
        joined.append(
            {
                "comment_id": cid,
                "gold_label": int(srow["gold_label"]),
                "normalized_group_key": srow["normalized_group_key"],
                "domain_category": srow["domain_category"],
                "sampling_bucket": srow["sampling_bucket"],
                "fold": int(srow["fold"]),
                "raw_text": str(grow.get("raw_text") or ""),
            }
        )
    return joined


def run_eda_stage1(
    gold_csv: Path | str,
    splits_csv: Path | str,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run Stage 1 EDA (vocab shrinkage, OOV reduction, 7 obfuscations, length stats, plots)."""
    set_seed(seed)
    out_root = Path(output_dir)
    metrics_dir = out_root / "metrics"
    figures_dir = out_root / "figures"

    records = _load_gold_and_splits_joined(Path(gold_csv), Path(splits_csv))
    normalize_raw_minimal, normalize_4layer = get_normalizers()

    raw_texts = [normalize_raw_minimal(r["raw_text"]) for r in records]
    norm_neural_texts = [str(normalize_4layer(r["raw_text"], profile="neural")) for r in records]
    norm_lexical_texts = [str(normalize_4layer(r["raw_text"], profile="lexical")) for r in records]
    folds = [r["fold"] for r in records]
    labels = [r["gold_label"] for r in records]

    vocab_neural = compute_vocabulary_shrinkage(raw_texts, norm_neural_texts)
    vocab_lexical = compute_vocabulary_shrinkage(raw_texts, norm_lexical_texts)
    oov_neural = compute_cross_fold_oov_reduction(raw_texts, norm_neural_texts, folds)
    oov_lexical = compute_cross_fold_oov_reduction(raw_texts, norm_lexical_texts, folds)
    obf_summary = compute_obfuscation_by_domain(records)
    length_stats = compute_text_length_stats(raw_texts, norm_neural_texts, labels)

    obf_fieldnames = [
        "domain_category",
        "total_rows",
        "obfuscated_rows",
        "obfuscated_pct",
        "zero_width_nonzero_rows",
        *OBFUSCATION_TYPES,
        *(f"{t}_pct" for t in OBFUSCATION_TYPES),
    ]
    _write_csv_atomic(metrics_dir / "eda_obfuscation_by_domain.csv", obf_fieldnames, obf_summary["table_rows"])
    _write_csv_atomic(
        metrics_dir / "eda_text_length_stats.csv",
        ["subset", "metric", "count", "mean", "std", "min", "p25", "median", "p75", "p90", "p95", "p99", "max"],
        length_stats["table_rows"],
    )

    figures = {
        "vocab_oov_shrinkage": plot_vocab_and_oov_shrinkage(
            vocab_neural,
            oov_neural,
            figures_dir / "eda_vocab_oov_shrinkage.png",
        ),
        "obfuscation_by_domain": plot_obfuscation_by_domain(
            obf_summary,
            figures_dir / "eda_obfuscation_by_domain.png",
        ),
        "text_length_distribution": plot_text_length_distribution(
            raw_texts,
            norm_neural_texts,
            labels,
            figures_dir / "eda_text_length_distribution.png",
        ),
        "comparative_wordcloud": plot_comparative_wordcloud(
            norm_lexical_texts,
            labels,
            raw_texts,
            figures_dir / "eda_wordcloud_comparative.png",
            seed=seed,
        ),
    }

    summary = {
        "stage": "stage1",
        "seed": seed,
        "n_rows": len(records),
        "vocab_shrinkage_neural": vocab_neural,
        "vocab_shrinkage_lexical": vocab_lexical,
        "cross_fold_oov_neural": oov_neural,
        "cross_fold_oov_lexical": oov_lexical,
        "obfuscation_summary": {k: v for k, v in obf_summary.items() if k != "table_rows"},
        "text_length_stats": {k: v for k, v in length_stats.items() if k != "table_rows"},
        "figures": figures,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_json_atomic(metrics_dir / "eda_stage1_summary.json", summary)
    return summary


def run_eda_stage2(
    gold_csv: Path | str,
    splits_csv: Path | str,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    input_csv: Path | str | None = None,
    seed: int = SEED,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Run Stage 2 EDA (TF-IDF sparsity comparison, Custom FastText Top-5 neighbors & 2D map)."""
    set_seed(seed)
    out_root = Path(output_dir)
    metrics_dir = out_root / "metrics"
    figures_dir = out_root / "figures"
    models_dir = out_root / "models"

    records = _load_gold_and_splits_joined(Path(gold_csv), Path(splits_csv))
    normalize_raw_minimal, normalize_4layer = get_normalizers()

    raw_texts = [normalize_raw_minimal(r["raw_text"]) for r in records]
    norm_lexical_texts = [str(normalize_4layer(r["raw_text"], profile="lexical")) for r in records]

    sparsity = compute_tfidf_sparsity_comparison(raw_texts, norm_lexical_texts)
    _write_json_atomic(metrics_dir / "eda_tfidf_sparsity.json", sparsity)

    sparsity_plot = plot_tfidf_sparsity(sparsity, figures_dir / "eda_tfidf_sparsity_comparison.png")

    corpus_limit = 300 if smoke_test else None
    effective_input_csv = input_csv
    if smoke_test and effective_input_csv is None and not DEFAULT_V1_CSV.exists() and not DEFAULT_V2_CSV.exists():
        unsupervised_texts = [r["raw_text"] for r in records]
        corpus_meta = {
            "sources": [str(gold_csv)],
            "total_input_rows": len(unsupervised_texts),
            "dropped_empty_rows": 0,
            "dropped_duplicate_rows": 0,
            "loaded_rows": len(unsupervised_texts),
            "limit": corpus_limit,
        }
    else:
        if smoke_test and effective_input_csv is None and DEFAULT_V2_CSV.exists():
            effective_input_csv = DEFAULT_V2_CSV
        unsupervised_texts, corpus_meta = load_unsupervised_corpus(
            input_csv=effective_input_csv,
            limit=corpus_limit,
        )

    fasttext_result = train_eda_fasttext_and_hijacking(
        unsupervised_texts,
        target_words=DEFAULT_TARGET_WORDS,
        probe_words=SEMANTIC_HIJACKING_PROBES,
        vector_size=64 if smoke_test else 200,
        min_count=1 if smoke_test else 3,
        epochs=3 if smoke_test else 10,
        seed=seed,
        save_model_path=models_dir / "eda_fasttext_neural.model",
        out_neighbors_csv=metrics_dir / "eda_fasttext_nearest_neighbors.csv",
        out_plot_png=figures_dir / "eda_semantic_hijacking_2d.png",
    )

    summary = {
        "stage": "stage2",
        "seed": seed,
        "tfidf_sparsity": sparsity,
        "tfidf_sparsity_plot": sparsity_plot,
        "unsupervised_corpus": corpus_meta,
        "fasttext_analysis": fasttext_result,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_json_atomic(metrics_dir / "eda_stage2_summary.json", summary)
    return summary


def _prepare_smoke_gold_csv(gold_csv: Path, output_dir: Path, max_rows: int = 120, seed: int = SEED) -> Path:
    rows = _read_csv_rows(gold_csv)
    if len(rows) <= max_rows:
        return gold_csv

    rng = random.Random(seed)
    pos_rows = [r for r in rows if _parse_binary_label(r.get("gold_label")) == 1]
    neg_rows = [r for r in rows if _parse_binary_label(r.get("gold_label")) == 0]
    n_pos = min(len(pos_rows), max(15, max_rows // 3))
    n_neg = min(len(neg_rows), max_rows - n_pos)
    rng.shuffle(pos_rows)
    rng.shuffle(neg_rows)
    sampled = pos_rows[:n_pos] + neg_rows[:n_neg]
    rng.shuffle(sampled)

    smoke_gold = output_dir / "smoke_gold_subset.csv"
    _write_csv_atomic(smoke_gold, list(rows[0].keys()), sampled)
    return smoke_gold


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build leakage-free StratifiedGroupKFold CV splits and run Stage 1 & Stage 2 EDA."
    )
    parser.add_argument(
        "--only-splits",
        action="store_true",
        help="Only generate CV splits and summary JSON; skip Stage 1 and Stage 2 EDA.",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "stage1", "stage2"],
        default="all",
        help="Which EDA stage to run when --only-splits is not set (default: all).",
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Optional raw CSV override for Custom FastText unsupervised corpus (default: combined v1 + v2_extra).",
    )
    parser.add_argument(
        "--gold-csv",
        type=Path,
        default=DEFAULT_GOLD_CSV,
        help="Path to gold_standard_labeled.csv (default: data/processed/gold_standard_labeled.csv).",
    )
    parser.add_argument(
        "--splits-csv",
        type=Path,
        default=None,
        help="Path to cv_splits_seed42.csv (default: data/processed/cv_splits_seed42.csv, or inside --output-dir in --smoke-test).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for metrics/, figures/, and models/ outputs (default: outputs).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run fast smoke test on a small slice without overwriting production outputs/.",
    )
    parser.add_argument("--n-splits", type=int, default=5, help="Number of CV folds (default: 5).")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed (default: 42).")
    return parser


def _resolve_splits_csv_path(args: argparse.Namespace) -> Path:
    if args.splits_csv is not None:
        return Path(args.splits_csv)
    if args.smoke_test:
        return Path(args.output_dir) / "cv_splits_seed42.csv"
    if args.only_splits and Path(args.output_dir).resolve() != DEFAULT_OUTPUT_DIR.resolve():
        return Path(args.output_dir) / "cv_splits_seed42.csv"
    return DEFAULT_SPLITS_CSV


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    splits_csv = _resolve_splits_csv_path(args)
    effective_gold_csv = Path(args.gold_csv)
    if args.smoke_test:
        output_dir.mkdir(parents=True, exist_ok=True)
        effective_gold_csv = _prepare_smoke_gold_csv(effective_gold_csv, output_dir, seed=args.seed)

    splits_summary_path = output_dir / "metrics" / "cv_splits_summary.json"
    if args.only_splits or args.smoke_test or not splits_csv.exists():
        split_summary = build_cv_splits(
            gold_csv=effective_gold_csv,
            out_splits_csv=splits_csv,
            out_summary_json=splits_summary_path,
            n_splits=args.n_splits,
            seed=args.seed,
        )
        print(
            f"Built {split_summary['n_splits']}-fold StratifiedGroupKFold splits: "
            f"rows={split_summary['total_rows']}, unique_groups={split_summary['unique_groups']}, "
            f"leakage={split_summary['group_leakage_count']} -> {splits_csv}"
        )
        if args.only_splits:
            return 0

    if args.stage in ("all", "stage1"):
        s1 = run_eda_stage1(
            gold_csv=effective_gold_csv,
            splits_csv=splits_csv,
            output_dir=output_dir,
            seed=args.seed,
        )
        print(
            f"EDA Stage 1 complete: vocab_shrinkage_neural={s1['vocab_shrinkage_neural']['vocab_shrinkage_pct']:.2f}%, "
            f"oov_reduction_neural={s1['cross_fold_oov_neural']['oov_token_reduction_pct']:.2f}%, "
            f"obfuscated_rows={s1['obfuscation_summary']['obfuscated_rows']}/{s1['n_rows']}"
        )

    if args.stage in ("all", "stage2"):
        s2 = run_eda_stage2(
            gold_csv=effective_gold_csv,
            splits_csv=splits_csv,
            output_dir=output_dir,
            input_csv=args.input_csv,
            seed=args.seed,
            smoke_test=args.smoke_test,
        )
        print(
            f"EDA Stage 2 complete: tfidf_raw_sparsity={s2['tfidf_sparsity']['raw']['sparsity_pct']:.4f}%, "
            f"tfidf_norm_sparsity={s2['tfidf_sparsity']['normalized_lexical']['sparsity_pct']:.4f}%, "
            f"fasttext_status={s2['fasttext_analysis']['status']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
