"""Train and evaluate Generation 3 Fine-Tuned IndoBERT (Raw vs 4-Layer Normalized).

This module implements 5-fold StratifiedGroupKFold cross-validation for
``indobenchmark/indobert-base-p1`` (and a zero-download tiny ``BertConfig``
smoke-test mode). PyTorch and Hugging Face ``transformers`` are imported lazily
inside model/training helpers so module imports, pure-Python/NumPy helpers,
CLI parsing, and unit tests run cleanly in lightweight CPU environments.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import importlib.util
import json
import math
import os
import random
import re
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NORM_PIPELINE_PATH = PROJECT_ROOT / "src" / "02_normalization_pipeline.py"
DEFAULT_GOLD_CSV = PROJECT_ROOT / "data" / "processed" / "gold_standard_labeled.csv"
DEFAULT_SPLITS_CSV = PROJECT_ROOT / "data" / "processed" / "cv_splits_seed42.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_SMOKE_OUTPUT_DIR = DEFAULT_OUTPUT_DIR / "_smoke_test"

DEFAULT_MODEL_NAME = "indobenchmark/indobert-base-p1"
DEFAULT_MAX_LENGTH = 128
DEFAULT_EPOCHS = 4
DEFAULT_SMOKE_EPOCHS = 2
DEFAULT_LR = 2e-5
DEFAULT_BATCH_SIZE = 16
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_WARMUP_RATIO = 0.10
DEFAULT_FOCAL_GAMMA = 2.0
DEFAULT_PATIENCE = 2

TUNE_LR_GRID: tuple[float, ...] = (2e-5, 3e-5)
TUNE_BATCH_SIZE_GRID: tuple[int, ...] = (16, 32)

VALID_VARIANTS: tuple[str, ...] = ("raw", "normalized", "both")
VALID_LOSSES: tuple[str, ...] = ("weighted_ce", "focal")

OOF_COLUMNS: list[str] = [
    "comment_id",
    "fold",
    "y_true",
    "y_prob",
    "y_pred",
    "domain_category",
    "sampling_bucket",
]

METRIC_KEYS: tuple[str, ...] = (
    "mcc",
    "f1_pos",
    "f1_macro",
    "precision_pos",
    "recall_pos",
    "pr_auc",
    "roc_auc",
)

_CACHED_NORMALIZERS: tuple[str, int, Callable[[str], str], Callable[..., Any]] | None = None


def has_torch() -> bool:
    """Return True if PyTorch is discoverable without importing it."""
    return importlib.util.find_spec("torch") is not None


def has_transformers() -> bool:
    """Return True if Hugging Face transformers is discoverable without importing it."""
    return importlib.util.find_spec("transformers") is not None


def has_torch_and_transformers() -> bool:
    """Return True only when both torch and transformers are installed."""
    return has_torch() and has_transformers()


def _lazy_import_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, Dataset
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for IndoBERT training/inference but is not installed "
            "in this environment. Install torch and transformers on a training machine."
        ) from exc
    return torch, nn, F, DataLoader, Dataset


def _lazy_import_transformers():
    try:
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            BertConfig,
            BertForSequenceClassification,
            BertTokenizer,
            get_linear_schedule_with_warmup,
        )
    except ImportError as exc:
        raise ImportError(
            "Hugging Face transformers is required for IndoBERT training/inference but is "
            "not installed in this environment."
        ) from exc
    return (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        BertConfig,
        BertForSequenceClassification,
        BertTokenizer,
        get_linear_schedule_with_warmup,
    )


def set_seed(seed: int = SEED) -> None:
    """Lock Python, NumPy, and (when installed) PyTorch/CUDA RNG seeds."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if has_torch():
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def load_normalizers(
    norm_path: Path | str = NORM_PIPELINE_PATH,
) -> tuple[Callable[[str], str], Callable[..., Any]]:
    """Dynamically load normalize_raw_minimal and normalize_4layer via importlib."""
    global _CACHED_NORMALIZERS
    path = Path(norm_path)
    if not path.exists():
        raise FileNotFoundError(f"Normalization pipeline not found: {path}")

    mtime_ns = path.stat().st_mtime_ns
    resolved = str(path.resolve())
    if _CACHED_NORMALIZERS is not None and _CACHED_NORMALIZERS[:2] == (resolved, mtime_ns):
        return _CACHED_NORMALIZERS[2], _CACHED_NORMALIZERS[3]

    spec = importlib.util.spec_from_file_location("normalization_pipeline_02", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    raw_fn = getattr(module, "normalize_raw_minimal", None)
    norm_fn = getattr(module, "normalize_4layer", None)
    if not callable(raw_fn) or not callable(norm_fn):
        raise AttributeError(
            f"{path} must expose callable normalize_raw_minimal and normalize_4layer"
        )
    _CACHED_NORMALIZERS = (resolved, mtime_ns, raw_fn, norm_fn)
    return raw_fn, norm_fn


def _coerce_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def preprocess_texts(
    texts: Iterable[Any],
    variant: str,
    norm_path: Path | str = NORM_PIPELINE_PATH,
) -> list[str]:
    """Preprocess texts strictly according to the raw or normalized IndoBERT variant."""
    if variant not in {"raw", "normalized"}:
        raise ValueError(f"Unsupported variant {variant!r}; expected 'raw' or 'normalized'.")
    raw_fn, norm_fn = load_normalizers(norm_path)
    if variant == "raw":
        return [raw_fn(_coerce_text(t)) for t in texts]
    return [str(norm_fn(_coerce_text(t), profile="neural")) for t in texts]


def _write_csv_atomic(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        df.to_csv(f, index=False, lineterminator="\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def verify_no_group_leakage(df: pd.DataFrame) -> None:
    """Assert that non-empty normalized_group_key values never span multiple folds."""
    if "normalized_group_key" not in df.columns or "fold" not in df.columns:
        return
    valid_mask = df["normalized_group_key"].notna() & (
        df["normalized_group_key"].astype(str).str.strip() != ""
    )
    sub = df.loc[valid_mask, ["normalized_group_key", "fold"]]
    if sub.empty:
        return
    n_folds_per_group = sub.groupby("normalized_group_key")["fold"].nunique()
    leaked = n_folds_per_group[n_folds_per_group > 1]
    if not leaked.empty:
        raise ValueError(
            f"Group leakage detected across CV folds for {len(leaked)} normalized_group_key values."
        )


def load_joined_dataset(
    splits_csv: Path | str = DEFAULT_SPLITS_CSV,
    gold_csv: Path | str = DEFAULT_GOLD_CSV,
) -> pd.DataFrame:
    """Load and inner-join cv_splits_seed42.csv with gold_standard_labeled.csv on comment_id."""
    splits_path = Path(splits_csv)
    gold_path = Path(gold_csv)
    if not splits_path.exists():
        raise FileNotFoundError(f"CV splits CSV not found: {splits_path}")
    if not gold_path.exists():
        raise FileNotFoundError(f"Gold standard CSV not found: {gold_path}")

    splits_df = pd.read_csv(splits_path, dtype={"comment_id": str})
    gold_df = pd.read_csv(gold_path, dtype={"comment_id": str})

    if "comment_id" not in splits_df.columns or "fold" not in splits_df.columns:
        raise ValueError(f"{splits_path} must contain 'comment_id' and 'fold' columns.")
    if "comment_id" not in gold_df.columns or "raw_text" not in gold_df.columns:
        raise ValueError(f"{gold_path} must contain 'comment_id' and 'raw_text' columns.")

    if splits_df["comment_id"].duplicated().any():
        raise ValueError(f"Duplicate comment_id found in {splits_path}")
    if gold_df["comment_id"].duplicated().any():
        raise ValueError(f"Duplicate comment_id found in {gold_path}")

    gold_cols = ["comment_id", "raw_text"]
    for optional_col in ("gold_label", "domain_category", "sampling_bucket", "normalized_group_key"):
        if optional_col in gold_df.columns:
            gold_cols.append(optional_col)

    merged = splits_df.merge(
        gold_df[gold_cols],
        on="comment_id",
        how="inner",
        suffixes=("", "_gold"),
    )
    if len(merged) != len(splits_df):
        raise ValueError(
            f"Split/gold join mismatch: splits={len(splits_df)}, matched={len(merged)}."
        )
    if merged.empty:
        raise ValueError("Joined dataset is empty.")

    for col in ("gold_label", "domain_category", "sampling_bucket", "normalized_group_key"):
        gold_col = f"{col}_gold"
        if col not in merged.columns and gold_col in merged.columns:
            merged[col] = merged[gold_col]
        elif col in merged.columns and gold_col in merged.columns:
            if col == "gold_label":
                left = pd.to_numeric(merged[col], errors="coerce")
                right = pd.to_numeric(merged[gold_col], errors="coerce")
                mismatch = (left.notna() & right.notna()) & (left != right)
                if mismatch.any():
                    raise ValueError(
                        f"gold_label mismatch between {splits_path} and {gold_path} on {int(mismatch.sum())} rows."
                    )
            merged[col] = merged[col].fillna(merged[gold_col])
            merged = merged.drop(columns=[gold_col])

    for req_col in ("gold_label", "domain_category", "sampling_bucket", "normalized_group_key"):
        if req_col not in merged.columns:
            raise ValueError(f"Joined dataset is missing required column {req_col!r}.")

    if merged["gold_label"].isna().any():
        raise ValueError("Joined dataset contains missing gold_label values.")
    merged["gold_label"] = pd.to_numeric(merged["gold_label"], errors="raise").astype(int)
    if not set(merged["gold_label"].unique()).issubset({0, 1}):
        raise ValueError("gold_label must contain only binary values {0, 1}.")

    if merged["fold"].isna().any():
        raise ValueError("Joined dataset contains missing fold values.")
    merged["fold"] = pd.to_numeric(merged["fold"], errors="raise").astype(int)
    merged["raw_text"] = merged["raw_text"].map(_coerce_text)
    merged["domain_category"] = merged["domain_category"].fillna("").astype(str)
    merged["sampling_bucket"] = merged["sampling_bucket"].fillna("").astype(str)
    merged["normalized_group_key"] = merged["normalized_group_key"].fillna("").astype(str)

    verify_no_group_leakage(merged)
    return merged.reset_index(drop=True)


def compute_inverse_class_weights(y_train: Sequence[int] | np.ndarray) -> np.ndarray:
    """Compute balanced inverse-frequency weights: w_c = N / (2 * count_c)."""
    y = np.asarray(y_train, dtype=np.int64)
    if y.ndim != 1 or len(y) == 0:
        raise ValueError("y_train must be a non-empty 1D array of binary labels {0, 1}.")
    n_total = len(y)
    c0 = int(np.sum(y == 0))
    c1 = int(np.sum(y == 1))
    if c0 + c1 != n_total:
        raise ValueError("y_train must contain only binary labels 0 and 1.")
    w0 = float(n_total / (2.0 * c0)) if c0 > 0 else 1.0
    w1 = float(n_total / (2.0 * c1)) if c1 > 0 else 1.0
    return np.array([w0, w1], dtype=np.float64)


def _log_softmax_and_ce_numpy(
    logits: np.ndarray,
    targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    if z.ndim != 2 or z.shape[1] < 2:
        raise ValueError(f"Expected 2D logits with >=2 classes, got shape {z.shape}.")
    if y.ndim != 1 or len(y) != len(z):
        raise ValueError("targets must be 1D with the same batch length as logits.")
    max_z = np.max(z, axis=1, keepdims=True)
    shifted = z - max_z
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_probs = shifted - log_sum_exp
    ce = -log_probs[np.arange(len(y)), y]
    return log_probs, ce


def weighted_cross_entropy_numpy(
    logits: np.ndarray,
    targets: np.ndarray,
    class_weights: Sequence[float] | np.ndarray | None = None,
) -> float:
    """Pure-NumPy reference matching torch.nn.CrossEntropyLoss(weight=..., reduction='mean')."""
    _, ce = _log_softmax_and_ce_numpy(logits, targets)
    y = np.asarray(targets, dtype=np.int64)
    if class_weights is None:
        return float(np.mean(ce))
    weights = np.asarray(class_weights, dtype=np.float64)
    sample_weights = weights[y]
    denom = float(np.sum(sample_weights))
    if denom <= 0.0:
        return 0.0
    return float(np.sum(sample_weights * ce) / denom)


def focal_loss_numpy(
    logits: np.ndarray,
    targets: np.ndarray,
    gamma: float = DEFAULT_FOCAL_GAMMA,
    alpha: Sequence[float] | np.ndarray | None = None,
) -> float:
    """Pure-NumPy reference for 2-class Focal Loss: mean(alpha_t * (1 - p_t)^gamma * CE)."""
    if gamma < 0.0:
        raise ValueError(f"Focal gamma must be >= 0, got {gamma}.")
    _, ce = _log_softmax_and_ce_numpy(logits, targets)
    y = np.asarray(targets, dtype=np.int64)
    pt = np.exp(-ce)
    losses = ((1.0 - pt) ** float(gamma)) * ce
    if alpha is not None:
        alpha_arr = np.asarray(alpha, dtype=np.float64)
        losses = alpha_arr[y] * losses
    return float(np.mean(losses))


def compute_unk_token_stats(
    input_ids: Sequence[Sequence[int]] | np.ndarray,
    unk_token_id: int,
    special_token_ids: Iterable[int] | None = None,
    attention_mask: Sequence[Sequence[int]] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute [UNK] token rate over non-special tokens and % samples containing >=1 [UNK].

    Note: ``unk_token_id`` is explicitly removed from ``special_token_ids`` if present
    (since Hugging Face ``tokenizer.all_special_ids`` includes ``unk_token_id``).
    """
    excluded_ids = {int(x) for x in (special_token_ids or ())}
    excluded_ids.discard(int(unk_token_id))
    unk_id = int(unk_token_id)

    total_samples = len(input_ids)
    total_non_special_tokens = 0
    unk_token_count = 0
    samples_with_unk = 0

    for idx, seq in enumerate(input_ids):
        mask_seq = attention_mask[idx] if attention_mask is not None else None
        sample_unks = 0
        for pos, tok in enumerate(seq):
            if mask_seq is not None and int(mask_seq[pos]) == 0:
                continue
            tok_int = int(tok)
            if tok_int in excluded_ids:
                continue
            total_non_special_tokens += 1
            if tok_int == unk_id:
                unk_token_count += 1
                sample_unks += 1
        if sample_unks >= 1:
            samples_with_unk += 1

    unk_token_rate = (
        float(unk_token_count / total_non_special_tokens)
        if total_non_special_tokens > 0
        else 0.0
    )
    sample_with_unk_rate = (
        float(samples_with_unk / total_samples) if total_samples > 0 else 0.0
    )
    return {
        "unk_token_rate": unk_token_rate,
        "sample_with_unk_rate": sample_with_unk_rate,
        "sample_with_unk_pct": 100.0 * sample_with_unk_rate,
        "unk_token_pct": 100.0 * unk_token_rate,
        "total_non_special_tokens": int(total_non_special_tokens),
        "unk_token_count": int(unk_token_count),
        "samples_with_unk": int(samples_with_unk),
        "total_samples": int(total_samples),
    }


def compute_binary_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary classification metrics + 2x2 confusion matrix [[tn, fp], [fn, tp]]."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    y_pred = (yp >= float(threshold)).astype(np.int64)

    cm = confusion_matrix(yt, y_pred, labels=[0, 1]).tolist()
    tn, fp = int(cm[0][0]), int(cm[0][1])
    fn, tp = int(cm[1][0]), int(cm[1][1])
    denom_sq = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    mcc = float((tp * tn - fp * fn) / math.sqrt(denom_sq)) if denom_sq > 0 else 0.0

    f1_pos = float(f1_score(yt, y_pred, pos_label=1, zero_division=0))
    f1_macro = float(f1_score(yt, y_pred, average="macro", zero_division=0))
    precision_pos = float(precision_score(yt, y_pred, pos_label=1, zero_division=0))
    recall_pos = float(recall_score(yt, y_pred, pos_label=1, zero_division=0))

    has_two_classes = len(np.unique(yt)) == 2
    pr_auc = (
        float(average_precision_score(yt, yp))
        if has_two_classes
        else float(np.mean(yt == 1))
    )
    roc_auc = float(roc_auc_score(yt, yp)) if has_two_classes else 0.5

    return {
        "mcc": mcc,
        "f1_pos": f1_pos,
        "f1_macro": f1_macro,
        "precision_pos": precision_pos,
        "recall_pos": recall_pos,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
    }


def summarize_fold_metrics(per_fold: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Aggregate Mean and sample SD (ddof=1 when n>1) across CV folds."""
    summary: dict[str, dict[str, float]] = {}
    for key in METRIC_KEYS:
        vals = [float(fold_rec[key]) for fold_rec in per_fold]
        summary[key] = {
            "mean": float(np.mean(vals)) if vals else 0.0,
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        }
    return summary


def build_oof_dataframe(
    comment_ids: Sequence[str],
    folds: Sequence[int],
    y_true: Sequence[int],
    y_prob: Sequence[float],
    domain_categories: Sequence[str],
    sampling_buckets: Sequence[str],
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Build OOF predictions DataFrame conforming strictly to OOF_COLUMNS."""
    probs = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    preds = (probs >= float(threshold)).astype(np.int64)
    df = pd.DataFrame(
        {
            "comment_id": [str(c) for c in comment_ids],
            "fold": [int(f) for f in folds],
            "y_true": [int(y) for y in y_true],
            "y_prob": probs.astype(float),
            "y_pred": preds.astype(int),
            "domain_category": [str(d) for d in domain_categories],
            "sampling_bucket": [str(b) for b in sampling_buckets],
        }
    )
    return df[OOF_COLUMNS]


def build_eval_payload(
    variant: str,
    seed: int,
    best_hyperparams: dict[str, Any],
    per_fold: Sequence[dict[str, Any]],
    oof_df: pd.DataFrame,
    extra: dict[str, Any],
) -> dict[str, Any]:
    """Assemble eval_indobert_{variant}.json conforming to the Shared Interface Contract."""
    if list(oof_df.columns) != OOF_COLUMNS:
        raise ValueError(f"OOF columns {list(oof_df.columns)} != {OOF_COLUMNS}")

    overall_metrics = compute_binary_metrics(
        oof_df["y_true"].to_numpy(),
        oof_df["y_prob"].to_numpy(),
    )
    overall_metrics["n_samples"] = int(len(oof_df))

    required_extra = {
        "unk_token_rate",
        "sample_with_unk_rate",
        "total_non_special_tokens",
        "unk_token_count",
    }
    missing_extra = required_extra - set(extra.keys())
    if missing_extra:
        raise ValueError(f"extra dict missing required keys: {sorted(missing_extra)}")

    return {
        "model": "indobert",
        "variant": variant,
        "seed": int(seed),
        "best_hyperparams": best_hyperparams,
        "per_fold": list(per_fold),
        "summary_mean_std": summarize_fold_metrics(per_fold),
        "oof_overall": overall_metrics,
        "extra": extra,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def save_variant_outputs(
    output_dir: Path | str,
    variant: str,
    oof_df: pd.DataFrame,
    eval_payload: dict[str, Any],
) -> tuple[Path, Path]:
    """Write OOF CSV and Eval JSON atomically under <output_dir>/metrics/."""
    metrics_dir = Path(output_dir) / "metrics"
    oof_path = metrics_dir / f"oof_indobert_{variant}.csv"
    eval_path = metrics_dir / f"eval_indobert_{variant}.json"
    _write_csv_atomic(oof_path, oof_df[OOF_COLUMNS])
    _write_json_atomic(eval_path, eval_payload)
    return oof_path, eval_path


def _subsample_smoke_dataframe(df: pd.DataFrame, max_per_fold: int = 24, seed: int = SEED) -> pd.DataFrame:
    """Create a small group-intact stratified subsample for fast --smoke-test on large datasets."""
    if len(df) <= max_per_fold * max(1, df["fold"].nunique()):
        return df.reset_index(drop=True)

    rng = np.random.default_rng(seed)
    selected_parts: list[pd.DataFrame] = []
    for _, fold_df in df.groupby("fold", sort=True):
        if len(fold_df) <= max_per_fold:
            selected_parts.append(fold_df)
            continue
        chosen_indices: list[Any] = []
        per_class = max(2, max_per_fold // 2)
        for cls_val in (0, 1):
            cls_df = fold_df[fold_df["gold_label"] == cls_val]
            if cls_df.empty:
                continue
            groups = cls_df["normalized_group_key"].unique()
            if len(groups) > per_class:
                picked_groups = rng.choice(groups, size=per_class, replace=False)
                cls_sub = cls_df[cls_df["normalized_group_key"].isin(picked_groups)]
                if len(cls_sub) > per_class:
                    cls_sub = cls_sub.sample(n=per_class, random_state=seed)
            else:
                cls_sub = cls_df.sample(n=min(len(cls_df), per_class), random_state=seed)
            chosen_indices.extend(cls_sub.index.tolist())
        selected_parts.append(fold_df.loc[sorted(set(chosen_indices))])

    out = pd.concat(selected_parts, axis=0).sort_index().reset_index(drop=True)
    verify_no_group_leakage(out)
    return out


def _build_smoke_vocab(texts: Sequence[str], max_vocab_words: int = 250) -> list[str]:
    """Build a minimal in-memory WordPiece vocab keeping Unicode/obfuscated forms as [UNK]."""
    vocab: list[str] = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "<user>", "<url>"]
    seen = set(vocab)

    for ch in "abcdefghijklmnopqrstuvwxyz0123456789.,!?/-":
        if ch not in seen:
            vocab.append(ch)
            seen.add(ch)
    for ch in "abcdefghijklmnopqrstuvwxyz0123456789":
        sub = f"##{ch}"
        if sub not in seen:
            vocab.append(sub)
            seen.add(sub)

    word_counts: Counter[str] = Counter()
    ascii_word_re = re.compile(r"^[a-z0-9]{2,20}$")
    for text in texts:
        for tok in _coerce_text(text).lower().split():
            cleaned = tok.strip(".,!?\"'()[]{}:;")
            if ascii_word_re.fullmatch(cleaned):
                word_counts[cleaned] += 1

    for word, _ in word_counts.most_common(max_vocab_words):
        if word not in seen:
            vocab.append(word)
            seen.add(word)
    return vocab


def _load_tokenizer_and_model_factory(
    model_name: str,
    texts: Sequence[str],
    max_length: int,
    smoke_test: bool,
    tmp_vocab_dir: Path,
):
    """Return (tokenizer, model_factory) using tiny BertConfig in smoke mode or HF Hub otherwise."""
    (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        BertConfig,
        BertForSequenceClassification,
        BertTokenizer,
        _,
    ) = _lazy_import_transformers()

    if smoke_test:
        vocab_tokens = _build_smoke_vocab(texts)
        vocab_file = tmp_vocab_dir / "vocab.txt"
        vocab_file.write_text("\n".join(vocab_tokens) + "\n", encoding="utf-8")
        tokenizer = BertTokenizer(
            vocab_file=str(vocab_file),
            do_lower_case=True,
            unk_token="[UNK]",
            pad_token="[PAD]",
            cls_token="[CLS]",
            sep_token="[SEP]",
            mask_token="[MASK]",
        )
        tiny_config = BertConfig(
            vocab_size=len(tokenizer),
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=64,
            max_position_embeddings=max(max_length, 128),
            num_labels=2,
            pad_token_id=tokenizer.pad_token_id,
        )

        def _make_smoke_model():
            return BertForSequenceClassification(tiny_config)

        return tokenizer, _make_smoke_model

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def _make_pretrained_model():
        return AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2,
        )

    return tokenizer, _make_pretrained_model


def _build_torch_loss(
    loss_name: str,
    class_weights: np.ndarray,
    gamma: float,
    torch_mod,
    nn_mod,
    F_mod,
    device,
):
    weights_tensor = torch_mod.tensor(class_weights, dtype=torch_mod.float32, device=device)
    if loss_name == "weighted_ce":
        return nn_mod.CrossEntropyLoss(weight=weights_tensor)
    if loss_name == "focal":

        class _FocalLoss(nn_mod.Module):
            def __init__(self, alpha_tensor, gamma_val: float) -> None:
                super().__init__()
                self.register_buffer("alpha", alpha_tensor)
                self.gamma = float(gamma_val)

            def forward(self, logits, targets):
                ce_loss = F_mod.cross_entropy(logits, targets, reduction="none")
                pt = torch_mod.exp(-ce_loss)
                focal_weight = (1.0 - pt) ** self.gamma
                if self.alpha is not None:
                    focal_weight = self.alpha[targets] * focal_weight
                return (focal_weight * ce_loss).mean()

        return _FocalLoss(weights_tensor, gamma).to(device)
    raise ValueError(f"Unsupported loss {loss_name!r}; expected one of {VALID_LOSSES}.")


def _tokenize_texts(
    tokenizer,
    texts: Sequence[str],
    max_length: int,
) -> list[list[int]]:
    enc = tokenizer(
        list(texts),
        truncation=True,
        padding=False,
        max_length=int(max_length),
    )
    return [list(ids) for ids in enc["input_ids"]]


def _make_dataloader(
    input_ids_list: Sequence[Sequence[int]],
    labels: Sequence[int] | None,
    batch_size: int,
    pad_token_id: int,
    shuffle: bool,
    seed: int,
    torch_mod,
    DataLoader_cls,
    Dataset_cls,
):
    class _TokenDataset(Dataset_cls):
        def __init__(self, ids: Sequence[Sequence[int]], ys: Sequence[int] | None) -> None:
            self.ids = ids
            self.ys = ys

        def __len__(self) -> int:
            return len(self.ids)

        def __getitem__(self, idx: int):
            if self.ys is None:
                return self.ids[idx], None
            return self.ids[idx], int(self.ys[idx])

    def _collate(batch):
        max_len = max(len(item[0]) for item in batch)
        bsz = len(batch)
        padded = torch_mod.full((bsz, max_len), int(pad_token_id), dtype=torch_mod.long)
        mask = torch_mod.zeros((bsz, max_len), dtype=torch_mod.long)
        ys_out = []
        for i, (seq, lbl) in enumerate(batch):
            seq_len = len(seq)
            padded[i, :seq_len] = torch_mod.tensor(seq, dtype=torch_mod.long)
            mask[i, :seq_len] = 1
            if lbl is not None:
                ys_out.append(lbl)
        if labels is None:
            return padded, mask, None
        return padded, mask, torch_mod.tensor(ys_out, dtype=torch_mod.long)

    dataset = _TokenDataset(input_ids_list, labels)
    generator = None
    if shuffle:
        generator = torch_mod.Generator()
        generator.manual_seed(int(seed))
    return DataLoader_cls(
        dataset,
        batch_size=int(batch_size),
        shuffle=shuffle,
        collate_fn=_collate,
        generator=generator,
    )


def _predict_probs(
    model,
    loader,
    device,
    autocast_fn,
    torch_mod,
    F_mod,
) -> np.ndarray:
    model.eval()
    probs_parts: list[np.ndarray] = []
    with torch_mod.inference_mode():
        for input_ids, attention_mask, _ in loader:
            input_ids = input_ids.to(device, non_blocking=(device.type == "cuda"))
            attention_mask = attention_mask.to(device, non_blocking=(device.type == "cuda"))
            with autocast_fn():
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = F_mod.softmax(logits.float(), dim=-1)[:, 1]
            probs_parts.append(probs.detach().cpu().numpy())
    if not probs_parts:
        return np.zeros((0,), dtype=np.float64)
    return np.concatenate(probs_parts, axis=0).astype(np.float64)


def _train_and_eval_split(
    train_ids: Sequence[Sequence[int]],
    y_train: np.ndarray,
    val_ids: Sequence[Sequence[int]],
    y_val: np.ndarray,
    model_factory: Callable[[], Any],
    pad_token_id: int,
    lr: float,
    batch_size: int,
    epochs: int,
    weight_decay: float,
    warmup_ratio: float,
    loss_name: str,
    focal_gamma: float,
    patience: int,
    seed: int,
    return_model: bool = True,
) -> dict[str, Any]:
    """Train IndoBERT on one train/val split with early stopping & checkpoint selection on Val MCC."""
    torch, nn, F, DataLoader, Dataset = _lazy_import_torch()
    (_, _, _, _, _, get_linear_schedule_with_warmup) = _lazy_import_transformers()

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(device.type == "cuda")

    if use_fp16:
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            scaler = torch.amp.GradScaler("cuda", enabled=True)
            autocast_fn = lambda: torch.amp.autocast("cuda", enabled=True)
        else:
            scaler = torch.cuda.amp.GradScaler(enabled=True)
            autocast_fn = lambda: torch.cuda.amp.autocast(enabled=True)
    else:
        scaler = None
        autocast_fn = contextlib.nullcontext

    model = model_factory().to(device)
    class_weights = compute_inverse_class_weights(y_train)
    criterion = _build_torch_loss(
        loss_name=loss_name,
        class_weights=class_weights,
        gamma=focal_gamma,
        torch_mod=torch,
        nn_mod=nn,
        F_mod=F,
        device=device,
    )

    train_loader = _make_dataloader(
        train_ids,
        y_train,
        batch_size=batch_size,
        pad_token_id=pad_token_id,
        shuffle=True,
        seed=seed,
        torch_mod=torch,
        DataLoader_cls=DataLoader,
        Dataset_cls=Dataset,
    )
    val_loader = _make_dataloader(
        val_ids,
        y_val,
        batch_size=max(batch_size, 32),
        pad_token_id=pad_token_id,
        shuffle=False,
        seed=seed,
        torch_mod=torch,
        DataLoader_cls=DataLoader,
        Dataset_cls=Dataset,
    )

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    grouped_params = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            "weight_decay": float(weight_decay),
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=float(lr))
    total_steps = max(1, len(train_loader) * int(epochs))
    warmup_steps = max(1, int(round(float(warmup_ratio) * total_steps))) if total_steps > 1 else 0
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    best_val_mcc = -float("inf")
    best_epoch = 0
    best_probs: np.ndarray | None = None
    best_metrics: dict[str, Any] | None = None
    best_state_dict: dict[str, Any] | None = None
    no_improve_epochs = 0

    for epoch in range(1, int(epochs) + 1):
        model.train()
        for input_ids, attention_mask, batch_labels in train_loader:
            input_ids = input_ids.to(device, non_blocking=(device.type == "cuda"))
            attention_mask = attention_mask.to(device, non_blocking=(device.type == "cuda"))
            batch_labels = batch_labels.to(device, non_blocking=(device.type == "cuda"))

            optimizer.zero_grad(set_to_none=True)
            with autocast_fn():
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits, batch_labels)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            scheduler.step()

        val_probs = _predict_probs(model, val_loader, device, autocast_fn, torch, F)
        val_metrics = compute_binary_metrics(y_val, val_probs)
        val_mcc = float(val_metrics["mcc"])

        if best_state_dict is None or val_mcc > best_val_mcc + 1e-6:
            best_val_mcc = val_mcc
            best_epoch = epoch
            best_probs = val_probs.copy()
            best_metrics = val_metrics
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        if patience > 0 and no_improve_epochs >= patience:
            break

    assert best_state_dict is not None
    assert best_probs is not None
    assert best_metrics is not None

    if return_model:
        model.load_state_dict(best_state_dict)
        model.cpu()
    else:
        del model
        model = None

    del optimizer, scheduler, criterion, train_loader, val_loader, best_state_dict
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "best_val_mcc": float(best_val_mcc),
        "best_epoch": int(best_epoch),
        "val_probs": best_probs,
        "val_metrics": best_metrics,
        "class_weights": [float(w) for w in class_weights],
        "device": device.type,
        "fp16_used": use_fp16,
        "model": model,
    }


def _make_inner_tune_indices(train_df: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Build a group-aware inner train/val split inside fold-0 training data (zero val leakage)."""
    y = train_df["gold_label"].to_numpy(dtype=np.int64)
    groups = train_df["normalized_group_key"].to_numpy()
    n_groups = len(np.unique(groups))
    n_classes = len(np.unique(y))

    if n_groups >= 5 and n_classes == 2:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr_idx, va_idx in splitter.split(np.zeros(len(train_df)), y, groups):
            if len(np.unique(y[tr_idx])) == 2 and len(np.unique(y[va_idx])) == 2:
                return tr_idx, va_idx

    if n_groups >= 2 and n_classes == 2:
        splitter = StratifiedGroupKFold(
            n_splits=min(3, n_groups),
            shuffle=True,
            random_state=seed,
        )
        for tr_idx, va_idx in splitter.split(np.zeros(len(train_df)), y, groups):
            if len(tr_idx) > 0 and len(va_idx) > 0:
                return tr_idx, va_idx

    if len(train_df) >= 4 and n_classes == 2:
        skf = StratifiedKFold(n_splits=min(5, len(train_df)), shuffle=True, random_state=seed)
        tr_idx, va_idx = next(skf.split(np.zeros(len(train_df)), y))
        return tr_idx, va_idx

    split_pt = max(1, int(0.8 * len(train_df)))
    indices = np.arange(len(train_df))
    return indices[:split_pt], indices[split_pt:]


def _tune_hyperparams(
    train_df: pd.DataFrame,
    train_input_ids: Sequence[Sequence[int]],
    model_factory: Callable[[], Any],
    pad_token_id: int,
    epochs: int,
    weight_decay: float,
    warmup_ratio: float,
    loss_name: str,
    focal_gamma: float,
    patience: int,
    seed: int,
) -> tuple[float, int, list[dict[str, Any]]]:
    """Tune (lr, batch_size) on an inner group-aware split of Fold-0 train data."""
    inner_tr_idx, inner_va_idx = _make_inner_tune_indices(train_df, seed=seed)
    y_all = train_df["gold_label"].to_numpy(dtype=np.int64)
    inner_tr_ids = [train_input_ids[i] for i in inner_tr_idx]
    inner_va_ids = [train_input_ids[i] for i in inner_va_idx]
    y_inner_tr = y_all[inner_tr_idx]
    y_inner_va = y_all[inner_va_idx]

    trials: list[dict[str, Any]] = []
    best_mcc = -float("inf")
    best_lr = TUNE_LR_GRID[0]
    best_bs = TUNE_BATCH_SIZE_GRID[0]

    for lr in TUNE_LR_GRID:
        for bs in TUNE_BATCH_SIZE_GRID:
            res = _train_and_eval_split(
                train_ids=inner_tr_ids,
                y_train=y_inner_tr,
                val_ids=inner_va_ids,
                y_val=y_inner_va,
                model_factory=model_factory,
                pad_token_id=pad_token_id,
                lr=lr,
                batch_size=bs,
                epochs=epochs,
                weight_decay=weight_decay,
                warmup_ratio=warmup_ratio,
                loss_name=loss_name,
                focal_gamma=focal_gamma,
                patience=patience,
                seed=seed,
                return_model=False,
            )
            trials.append(
                {
                    "lr": float(lr),
                    "batch_size": int(bs),
                    "inner_val_mcc": float(res["best_val_mcc"]),
                    "best_epoch": int(res["best_epoch"]),
                }
            )
            if float(res["best_val_mcc"]) > best_mcc + 1e-6:
                best_mcc = float(res["best_val_mcc"])
                best_lr = float(lr)
                best_bs = int(bs)

    return best_lr, best_bs, trials


def run_indobert_variant(
    df: pd.DataFrame,
    variant: str,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    model_name: str = DEFAULT_MODEL_NAME,
    loss_name: str = "weighted_ce",
    max_length: int = DEFAULT_MAX_LENGTH,
    epochs: int = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    warmup_ratio: float = DEFAULT_WARMUP_RATIO,
    focal_gamma: float = DEFAULT_FOCAL_GAMMA,
    patience: int = DEFAULT_PATIENCE,
    tune: bool = False,
    smoke_test: bool = False,
    seed: int = SEED,
    norm_path: Path | str = NORM_PIPELINE_PATH,
) -> dict[str, Any]:
    """Run 5-fold CV training, OOF evaluation, UNK tracking, and artifact export for one variant."""
    if variant not in {"raw", "normalized"}:
        raise ValueError(f"Unsupported variant {variant!r}; expected 'raw' or 'normalized'.")
    if loss_name not in VALID_LOSSES:
        raise ValueError(f"Unsupported loss {loss_name!r}; expected one of {VALID_LOSSES}.")

    set_seed(seed)
    work_df = _subsample_smoke_dataframe(df, seed=seed) if smoke_test else df.copy()
    work_df = work_df.reset_index(drop=True)
    processed_texts = preprocess_texts(work_df["raw_text"].tolist(), variant=variant, norm_path=norm_path)

    out_root = Path(output_dir)
    model_save_dir = out_root / "models" / f"indobert_{variant}"
    model_save_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tokenizer, model_factory = _load_tokenizer_and_model_factory(
            model_name=model_name,
            texts=processed_texts,
            max_length=max_length,
            smoke_test=smoke_test,
            tmp_vocab_dir=Path(tmp_dir_str),
        )
        all_input_ids = _tokenize_texts(tokenizer, processed_texts, max_length=max_length)
        pad_token_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        unk_token_id = int(tokenizer.unk_token_id)
        special_ids = list(tokenizer.all_special_ids)

        folds = sorted(int(f) for f in work_df["fold"].unique())
        tuning_trials: list[dict[str, Any]] = []
        chosen_lr = float(lr)
        chosen_bs = int(batch_size)

        if tune and folds:
            first_fold = folds[0]
            tr_mask = work_df["fold"].to_numpy() != first_fold
            tr_indices = np.flatnonzero(tr_mask)
            chosen_lr, chosen_bs, tuning_trials = _tune_hyperparams(
                train_df=work_df.iloc[tr_indices].reset_index(drop=True),
                train_input_ids=[all_input_ids[i] for i in tr_indices],
                model_factory=model_factory,
                pad_token_id=pad_token_id,
                epochs=epochs,
                weight_decay=weight_decay,
                warmup_ratio=warmup_ratio,
                loss_name=loss_name,
                focal_gamma=focal_gamma,
                patience=patience,
                seed=seed,
            )

        oof_probs = np.zeros(len(work_df), dtype=np.float64)
        per_fold_records: list[dict[str, Any]] = []
        per_fold_unk_stats: list[dict[str, Any]] = []
        oof_val_input_ids: list[list[int]] = []

        global_best_mcc = -float("inf")
        global_best_fold = folds[0] if folds else 0
        last_device = "cpu"
        last_fp16 = False

        for fold_id in folds:
            tr_indices = np.flatnonzero(work_df["fold"].to_numpy() != fold_id)
            va_indices = np.flatnonzero(work_df["fold"].to_numpy() == fold_id)

            tr_ids = [all_input_ids[i] for i in tr_indices]
            va_ids = [all_input_ids[i] for i in va_indices]
            y_tr = work_df.iloc[tr_indices]["gold_label"].to_numpy(dtype=np.int64)
            y_va = work_df.iloc[va_indices]["gold_label"].to_numpy(dtype=np.int64)

            fold_unk = compute_unk_token_stats(
                va_ids,
                unk_token_id=unk_token_id,
                special_token_ids=special_ids,
            )
            per_fold_unk_stats.append({"fold": fold_id, **fold_unk})
            oof_val_input_ids.extend(va_ids)

            fold_res = _train_and_eval_split(
                train_ids=tr_ids,
                y_train=y_tr,
                val_ids=va_ids,
                y_val=y_va,
                model_factory=model_factory,
                pad_token_id=pad_token_id,
                lr=chosen_lr,
                batch_size=chosen_bs,
                epochs=epochs,
                weight_decay=weight_decay,
                warmup_ratio=warmup_ratio,
                loss_name=loss_name,
                focal_gamma=focal_gamma,
                patience=patience,
                seed=seed + fold_id,
                return_model=True,
            )

            oof_probs[va_indices] = fold_res["val_probs"]
            last_device = str(fold_res["device"])
            last_fp16 = bool(fold_res["fp16_used"])

            fold_record = {
                "fold": int(fold_id),
                **fold_res["val_metrics"],
                "n_train": int(len(tr_indices)),
                "n_val": int(len(va_indices)),
                "best_epoch": int(fold_res["best_epoch"]),
                "best_val_mcc": float(fold_res["best_val_mcc"]),
                "lr": float(chosen_lr),
                "batch_size": int(chosen_bs),
                "class_weights": fold_res["class_weights"],
                "unk_token_rate": float(fold_unk["unk_token_rate"]),
                "sample_with_unk_rate": float(fold_unk["sample_with_unk_rate"]),
            }
            per_fold_records.append(fold_record)

            if fold_res["best_val_mcc"] > global_best_mcc:
                global_best_mcc = float(fold_res["best_val_mcc"])
                global_best_fold = int(fold_id)
                fold_model = fold_res["model"]
                assert fold_model is not None
                fold_model.save_pretrained(model_save_dir)
                tokenizer.save_pretrained(model_save_dir)
                _write_json_atomic(
                    model_save_dir / "indobert_meta.json",
                    {
                        "model": "indobert",
                        "variant": variant,
                        "model_name": "smoke_tiny_bert" if smoke_test else model_name,
                        "best_fold": global_best_fold,
                        "best_val_mcc": global_best_mcc,
                        "max_length": int(max_length),
                        "loss": loss_name,
                        "focal_gamma": float(focal_gamma),
                        "lr": float(chosen_lr),
                        "batch_size": int(chosen_bs),
                        "seed": int(seed),
                        "smoke_test": bool(smoke_test),
                    },
                )

            del fold_res

        overall_unk = compute_unk_token_stats(
            oof_val_input_ids,
            unk_token_id=unk_token_id,
            special_token_ids=special_ids,
        )

    oof_df = build_oof_dataframe(
        comment_ids=work_df["comment_id"].tolist(),
        folds=work_df["fold"].tolist(),
        y_true=work_df["gold_label"].tolist(),
        y_prob=oof_probs,
        domain_categories=work_df["domain_category"].tolist(),
        sampling_buckets=work_df["sampling_bucket"].tolist(),
    )

    best_hyperparams = {
        "model_name": "smoke_tiny_bert" if smoke_test else model_name,
        "max_length": int(max_length),
        "epochs": int(epochs),
        "lr": float(chosen_lr),
        "batch_size": int(chosen_bs),
        "weight_decay": float(weight_decay),
        "warmup_ratio": float(warmup_ratio),
        "loss": loss_name,
        "focal_gamma": float(focal_gamma),
        "patience": int(patience),
        "fp16": last_fp16,
        "tuned": bool(tune),
        "best_fold": int(global_best_fold),
        "tuning_trials": tuning_trials,
    }

    extra = {
        **overall_unk,
        "smoke_test": bool(smoke_test),
        "device": last_device,
        "best_model_dir": str(model_save_dir),
        "per_fold_unk_stats": per_fold_unk_stats,
    }

    eval_payload = build_eval_payload(
        variant=variant,
        seed=seed,
        best_hyperparams=best_hyperparams,
        per_fold=per_fold_records,
        oof_df=oof_df,
        extra=extra,
    )
    oof_path, eval_path = save_variant_outputs(
        output_dir=out_root,
        variant=variant,
        oof_df=oof_df,
        eval_payload=eval_payload,
    )
    return {
        "variant": variant,
        "oof_csv": str(oof_path),
        "eval_json": str(eval_path),
        "model_dir": str(model_save_dir),
        "eval_payload": eval_payload,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for IndoBERT training."""
    parser = argparse.ArgumentParser(
        description="Fine-tune IndoBERT (indobenchmark/indobert-base-p1) across 5-fold CV."
    )
    parser.add_argument(
        "--variant",
        choices=VALID_VARIANTS,
        default="both",
        help="Input preprocessing variant: raw, normalized, or both (default: both).",
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL_NAME,
        help=f"Hugging Face pretrained model ID or local path (default: {DEFAULT_MODEL_NAME}).",
    )
    parser.add_argument(
        "--loss",
        choices=VALID_LOSSES,
        default="weighted_ce",
        help="Imbalance loss function: weighted_ce or focal (gamma=2.0) (default: weighted_ce).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Use tiny local BertConfig + in-memory WordPiece tokenizer (zero internet download).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Root output directory for metrics/ and models/ (default: outputs, or outputs/_smoke_test with --smoke-test).",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Tune lr in {2e-5, 3e-5} and batch_size in {16, 32} on inner Fold-0 train split.",
    )
    parser.add_argument(
        "--splits-csv",
        type=Path,
        default=DEFAULT_SPLITS_CSV,
        help="Path to StratifiedGroupKFold cv_splits_seed42.csv.",
    )
    parser.add_argument(
        "--gold-csv",
        type=Path,
        default=DEFAULT_GOLD_CSV,
        help="Path to gold_standard_labeled.csv.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help=f"Max epochs per fold (default: {DEFAULT_EPOCHS}, or {DEFAULT_SMOKE_EPOCHS} with --smoke-test).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LR,
        help=f"Learning rate when --tune is not set (default: {DEFAULT_LR}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Batch size when --tune is not set (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=DEFAULT_MAX_LENGTH,
        help=f"Maximum sequence token length (default: {DEFAULT_MAX_LENGTH}).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=DEFAULT_WEIGHT_DECAY,
        help=f"AdamW weight decay (default: {DEFAULT_WEIGHT_DECAY}).",
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=DEFAULT_WARMUP_RATIO,
        help=f"Linear warmup step ratio (default: {DEFAULT_WARMUP_RATIO}).",
    )
    parser.add_argument(
        "--focal-gamma",
        type=float,
        default=DEFAULT_FOCAL_GAMMA,
        help=f"Focal loss gamma parameter (default: {DEFAULT_FOCAL_GAMMA}).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=DEFAULT_PATIENCE,
        help=f"Early stopping patience on validation MCC (default: {DEFAULT_PATIENCE}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Global deterministic random seed (default: {SEED}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for IndoBERT 5-fold CV training and evaluation."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    epochs = (
        int(args.epochs)
        if args.epochs is not None
        else (DEFAULT_SMOKE_EPOCHS if args.smoke_test else DEFAULT_EPOCHS)
    )
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else (DEFAULT_SMOKE_OUTPUT_DIR if args.smoke_test else DEFAULT_OUTPUT_DIR)
    )
    set_seed(args.seed)
    df = load_joined_dataset(splits_csv=args.splits_csv, gold_csv=args.gold_csv)
    variants = ["raw", "normalized"] if args.variant == "both" else [args.variant]

    for variant in variants:
        result = run_indobert_variant(
            df=df,
            variant=variant,
            output_dir=output_dir,
            model_name=args.model_name,
            loss_name=args.loss,
            max_length=args.max_length,
            epochs=epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            focal_gamma=args.focal_gamma,
            patience=args.patience,
            tune=args.tune,
            smoke_test=args.smoke_test,
            seed=args.seed,
        )
        oof_overall = result["eval_payload"]["oof_overall"]
        unk_rate = result["eval_payload"]["extra"]["unk_token_rate"]
        print(
            f"[indobert:{variant}] MCC={oof_overall['mcc']:.4f} "
            f"F1_pos={oof_overall['f1_pos']:.4f} PR-AUC={oof_overall['pr_auc']:.4f} "
            f"UNK_rate={unk_rate:.4%} -> {result['eval_json']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
