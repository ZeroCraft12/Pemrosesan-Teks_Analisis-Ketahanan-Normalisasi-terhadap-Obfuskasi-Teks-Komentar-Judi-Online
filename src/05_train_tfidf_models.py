import argparse
import csv
import importlib.util
import json
import math
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight


SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NORM_PIPELINE_PATH = PROJECT_ROOT / "src" / "02_normalization_pipeline.py"
DEFAULT_SPLITS_CSV = PROJECT_ROOT / "data" / "processed" / "cv_splits_seed42.csv"
DEFAULT_GOLD_CSV = PROJECT_ROOT / "data" / "processed" / "gold_standard_labeled.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_SMOKE_OUTPUT_DIR = DEFAULT_OUTPUT_DIR / "smoke_test_tfidf"

VALID_VARIANTS = ("raw", "normalized")
VALID_MODELS = ("tfidf_svm", "tfidf_mlp")
SVM_C_GRID = (0.1, 0.5, 1.0, 2.0)
SCALAR_METRICS = (
    "mcc",
    "f1_pos",
    "f1_macro",
    "precision_pos",
    "recall_pos",
    "pr_auc",
    "roc_auc",
)
OOF_COLUMNS = [
    "comment_id",
    "fold",
    "y_true",
    "y_prob",
    "y_pred",
    "domain_category",
    "sampling_bucket",
]

_NORM_MODULE_CACHE: Any | None = None


def set_seed(seed: int = SEED, include_torch: bool = False) -> None:
    """Lock Python, NumPy, and optionally PyTorch RNG states deterministically."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    if include_torch:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def is_torch_available() -> bool:
    """Return True if PyTorch can be imported lazily without installing it."""
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def resolve_mlp_backend(requested: str = "auto") -> str:
    """Resolve --mlp-backend into 'pytorch' or 'sklearn'."""
    req = str(requested).strip().lower()
    if req not in {"auto", "pytorch", "sklearn"}:
        raise ValueError(f"Unsupported --mlp-backend {requested!r}. Choose auto|pytorch|sklearn.")
    if req == "sklearn":
        return "sklearn"
    if req == "pytorch":
        if not is_torch_available():
            raise RuntimeError("PyTorch MLP backend requested, but torch is not installed in this environment.")
        return "pytorch"
    return "pytorch" if is_torch_available() else "sklearn"


def _load_normalization_module() -> Any:
    global _NORM_MODULE_CACHE
    if _NORM_MODULE_CACHE is not None:
        return _NORM_MODULE_CACHE
    if not NORM_PIPELINE_PATH.exists():
        raise FileNotFoundError(f"Normalization pipeline not found: {NORM_PIPELINE_PATH}")
    spec = importlib.util.spec_from_file_location("normalization_pipeline_02", NORM_PIPELINE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec from {NORM_PIPELINE_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _NORM_MODULE_CACHE = mod
    return mod


def _coerce_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def preprocess_texts(texts: list[str] | pd.Series, variant: str) -> list[str]:
    """Preprocess texts cleanly according to variant ('raw' or 'normalized')."""
    if variant not in VALID_VARIANTS:
        raise ValueError(f"Unsupported variant {variant!r}. Expected one of {VALID_VARIANTS}.")
    norm_mod = _load_normalization_module()
    if variant == "raw":
        fn = norm_mod.normalize_raw_minimal
        return [fn(_coerce_text(t)) for t in texts]
    fn = norm_mod.normalize_4layer
    return [str(fn(_coerce_text(t), profile="lexical")) for t in texts]


def build_tfidf_feature_union() -> FeatureUnion:
    """Construct the Word (1-2 gram) + Char (char_wb 3-5 gram) TF-IDF FeatureUnion."""
    return FeatureUnion(
        transformer_list=[
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    smooth_idf=True,
                    sublinear_tf=True,
                    max_features=12500,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    smooth_idf=True,
                    sublinear_tf=True,
                    max_features=12500,
                ),
            ),
        ]
    )


def _extract_feature_union_stats(feature_union: FeatureUnion, X_matrix: Any) -> dict[str, Any]:
    n_rows, n_cols = X_matrix.shape
    total_cells = n_rows * n_cols
    sparsity = 1.0 - (float(X_matrix.nnz) / float(total_cells)) if total_cells > 0 else 1.0
    transformers = dict(feature_union.transformer_list)
    word_vec = transformers.get("word")
    char_vec = transformers.get("char")
    word_vocab = len(getattr(word_vec, "vocabulary_", {}) or {})
    char_vocab = len(getattr(char_vec, "vocabulary_", {}) or {})
    return {
        "vocab_size": int(n_cols),
        "word_vocab_size": int(word_vocab),
        "char_vocab_size": int(char_vocab),
        "sparsity": float(sparsity),
    }


def _read_csv_df(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    csv.field_size_limit(min(sys.maxsize, 10_000_000))
    return pd.read_csv(path, encoding="utf-8-sig", dtype={"comment_id": str}, keep_default_na=False)


def _assert_zero_group_leakage(df: pd.DataFrame) -> None:
    if "normalized_group_key" not in df.columns:
        return
    folds = sorted(df["fold"].unique().tolist())
    for fold_id in folds:
        train_groups = {
            g for g in df.loc[df["fold"] != fold_id, "normalized_group_key"].astype(str) if g
        }
        val_groups = {
            g for g in df.loc[df["fold"] == fold_id, "normalized_group_key"].astype(str) if g
        }
        overlap = train_groups & val_groups
        if overlap:
            sample = sorted(overlap)[:5]
            raise ValueError(
                f"Group leakage detected in fold {fold_id}: {len(overlap)} overlapping "
                f"normalized_group_key values (sample: {sample})."
            )


def load_joined_dataset(splits_csv: Path | str, gold_csv: Path | str) -> pd.DataFrame:
    """Join cv_splits_seed42.csv with gold_standard_labeled.csv and validate schema & folds."""
    splits_df = _read_csv_df(Path(splits_csv))
    gold_df = _read_csv_df(Path(gold_csv))

    if "comment_id" not in splits_df.columns or "fold" not in splits_df.columns:
        raise ValueError("splits_csv must contain 'comment_id' and 'fold' columns.")
    if "comment_id" not in gold_df.columns or "raw_text" not in gold_df.columns:
        raise ValueError("gold_csv must contain 'comment_id' and 'raw_text' columns.")

    if splits_df["comment_id"].duplicated().any():
        raise ValueError("Duplicate comment_id found in splits_csv.")
    if gold_df["comment_id"].duplicated().any():
        raise ValueError("Duplicate comment_id found in gold_csv.")

    gold_cols = [
        c
        for c in (
            "comment_id",
            "raw_text",
            "gold_label",
            "normalized_group_key",
            "domain_category",
            "sampling_bucket",
        )
        if c in gold_df.columns
    ]
    merged = splits_df.merge(
        gold_df[gold_cols],
        on="comment_id",
        how="inner",
        suffixes=("", "_gold"),
    )
    if len(merged) != len(splits_df):
        raise ValueError(
            f"Join mismatch: splits_csv has {len(splits_df)} rows, joined result has {len(merged)} rows."
        )

    for col in ("gold_label", "normalized_group_key", "domain_category", "sampling_bucket"):
        gold_col = f"{col}_gold"
        if col not in merged.columns and gold_col in merged.columns:
            merged[col] = merged[gold_col]
        elif col in merged.columns and gold_col in merged.columns:
            empty_mask = merged[col].astype(str).str.strip() == ""
            merged.loc[empty_mask, col] = merged.loc[empty_mask, gold_col]
        if gold_col in merged.columns:
            merged = merged.drop(columns=[gold_col])

    required_cols = (
        "comment_id",
        "fold",
        "gold_label",
        "raw_text",
        "normalized_group_key",
        "domain_category",
        "sampling_bucket",
    )
    missing = [c for c in required_cols if c not in merged.columns]
    if missing:
        raise ValueError(f"Joined dataset missing required columns: {missing}")

    try:
        merged["fold"] = merged["fold"].astype(int)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid non-integer fold values in splits_csv.") from exc

    try:
        merged["gold_label"] = merged["gold_label"].astype(int)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid or missing gold_label values in joined dataset.") from exc

    invalid_labels = set(merged["gold_label"].unique()) - {0, 1}
    if invalid_labels:
        raise ValueError(f"gold_label must be binary 0/1, found {sorted(invalid_labels)}.")

    _assert_zero_group_leakage(merged)
    return merged


def subsample_for_smoke_test(df: pd.DataFrame, max_per_fold: int = 40, seed: int = SEED) -> pd.DataFrame:
    """Deterministically subsample by group per fold for fast smoke tests."""
    if len(df) <= max_per_fold * max(df["fold"].nunique(), 1):
        return df.reset_index(drop=True)

    rng = np.random.default_rng(seed)
    selected_indices: list[int] = []
    for fold_id in sorted(df["fold"].unique().tolist()):
        fold_df = df[df["fold"] == fold_id]
        chosen: list[int] = []
        for label in (0, 1):
            cls_df = fold_df[fold_df["gold_label"] == label]
            groups = sorted(cls_df["normalized_group_key"].astype(str).unique().tolist())
            rng.shuffle(groups)
            quota = max_per_fold // 2
            cnt = 0
            for grp in groups:
                grp_idx = cls_df[cls_df["normalized_group_key"].astype(str) == grp].index.tolist()
                chosen.extend(grp_idx)
                cnt += len(grp_idx)
                if cnt >= quota:
                    break
        selected_indices.extend(chosen)

    sub = df.loc[sorted(set(selected_indices))].reset_index(drop=True)
    _assert_zero_group_leakage(sub)
    return sub


def build_synthetic_grouped_dataset(n_per_fold: int = 30, n_folds: int = 5, seed: int = SEED) -> pd.DataFrame:
    """Create deterministic synthetic grouped 5-fold comments when no CSV exists for smoke test."""
    rng = np.random.default_rng(seed)
    judol_templates = [
        "Daftar sekarang di 𝑴0𝑵𝑨4𝑫 gacor maxwin jp tiap hari",
        "Main di diPulau777 auto wede cepat gachor parah",
        "P/U/L/A/U/W/I/N situs tergacor jepey terus modal receh",
        "𝘼𝐸ЯО88 resmi pasti cair bonus member baru",
        "P͟͟U͟͟L͟͟A͟͟U͟͟W͟͟I͟͟N͟͟ langsung jakpot wede gacor hari ini",
    ]
    normal_templates = [
        "Timnas main gacor banget menang 2-1 lawan rival",
        "Nonton sport77 bareng temen sambil makan mie ayam",
        "Stop deposit judi online, jangan jadi korban bot judol",
        "Seru banget match liga1 kemarin cr7 main bagus",
        "@user\u200b video pembahasannya jelas dan edukatif sekali",
    ]
    domains = ["Gaming Esports", "Sepak Bola & Podcast Olahraga", "Umum / Snowball"]

    rows: list[dict[str, Any]] = []
    cid_idx = 0
    for fold_id in range(n_folds):
        n_pos = max(6, n_per_fold // 3)
        n_neg = max(10, n_per_fold - n_pos)
        for j in range(n_pos):
            cid_idx += 1
            tpl = judol_templates[(cid_idx + fold_id) % len(judol_templates)]
            rows.append(
                {
                    "comment_id": f"smoke_pos_{cid_idx:04d}",
                    "fold": fold_id,
                    "gold_label": 1,
                    "raw_text": f"{tpl} kode{cid_idx}",
                    "normalized_group_key": f"grp_pos_f{fold_id}_{j // 2}",
                    "domain_category": domains[int(rng.integers(0, len(domains)))],
                    "sampling_bucket": "judol_candidate_unique",
                }
            )
        for j in range(n_neg):
            cid_idx += 1
            tpl = normal_templates[(cid_idx + fold_id) % len(normal_templates)]
            rows.append(
                {
                    "comment_id": f"smoke_neg_{cid_idx:04d}",
                    "fold": fold_id,
                    "gold_label": 0,
                    "raw_text": f"{tpl} topik{cid_idx}",
                    "normalized_group_key": f"grp_neg_f{fold_id}_{j // 2}",
                    "domain_category": domains[int(rng.integers(0, len(domains)))],
                    "sampling_bucket": "hard_negative" if j % 3 == 0 else "normal_stratified",
                }
            )
    return pd.DataFrame(rows)


def make_inner_val_split(
    y_train: np.ndarray,
    groups_train: np.ndarray | None,
    seed: int,
    n_splits: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a group-aware inner train/val split strictly within outer train data."""
    n = len(y_train)
    if n < 4:
        raise ValueError("Outer train fold has too few samples to construct an inner validation split.")

    if groups_train is not None:
        unique_groups = len(set(str(g) for g in groups_train if str(g)))
        max_splits = min(n_splits, unique_groups)
        if max_splits >= 2:
            splitter = StratifiedGroupKFold(n_splits=max_splits, shuffle=True, random_state=seed)
            for tr_idx, va_idx in splitter.split(np.zeros(n), y_train, groups_train):
                if len(np.unique(y_train[tr_idx])) >= 2 and len(np.unique(y_train[va_idx])) >= 2:
                    return tr_idx, va_idx

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    for tr_idx, va_idx in sss.split(np.zeros(n), y_train):
        if len(np.unique(y_train[tr_idx])) >= 2 and len(np.unique(y_train[va_idx])) >= 2:
            return tr_idx, va_idx

    # Fallback when class counts are extremely skewed in synthetic tests.
    pos_idx = np.where(y_train == 1)[0]
    neg_idx = np.where(y_train == 0)[0]
    va_idx = np.array([pos_idx[0], neg_idx[0]], dtype=int)
    mask = np.ones(n, dtype=bool)
    mask[va_idx] = False
    tr_idx = np.where(mask)[0]
    return tr_idx, va_idx


def _make_calibration_cv(y_train: np.ndarray, seed: int) -> StratifiedKFold | int:
    counts = Counter(int(v) for v in y_train.tolist())
    min_count = min(counts.values()) if counts else 0
    if min_count < 2:
        raise ValueError("Training fold must have at least 2 samples per class for CalibratedClassifierCV.")
    n_splits = min(3, min_count)
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def evaluate_predictions(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    y_pred: np.ndarray | list[int] | None = None,
) -> dict[str, Any]:
    """Compute classification metrics and 2x2 confusion matrix without NaN."""
    yt = np.asarray(y_true, dtype=int)
    yp_prob = np.asarray(y_prob, dtype=float)
    yp = (yp_prob >= 0.5).astype(int) if y_pred is None else np.asarray(y_pred, dtype=int)

    has_two_classes = len(np.unique(yt)) >= 2
    mcc = float(matthews_corrcoef(yt, yp)) if len(np.unique(yp)) >= 1 else 0.0
    if math.isnan(mcc):
        mcc = 0.0

    pr_auc = float(average_precision_score(yt, yp_prob)) if has_two_classes else 0.0
    roc_auc = float(roc_auc_score(yt, yp_prob)) if has_two_classes else 0.0

    return {
        "mcc": float(mcc),
        "f1_pos": float(f1_score(yt, yp, pos_label=1, zero_division=0)),
        "f1_macro": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "precision_pos": float(precision_score(yt, yp, pos_label=1, zero_division=0)),
        "recall_pos": float(recall_score(yt, yp, pos_label=1, zero_division=0)),
        "pr_auc": float(0.0 if math.isnan(pr_auc) else pr_auc),
        "roc_auc": float(0.0 if math.isnan(roc_auc) else roc_auc),
        "confusion_matrix": confusion_matrix(yt, yp, labels=[0, 1]).tolist(),
    }


def summarize_per_fold_metrics(per_fold: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Compute mean and sample standard deviation across folds for each scalar metric."""
    summary: dict[str, dict[str, float]] = {}
    for metric in SCALAR_METRICS:
        vals = [float(row[metric]) for row in per_fold]
        mean_val = float(np.mean(vals)) if vals else 0.0
        std_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary[metric] = {"mean": mean_val, "std": std_val}
    return summary


def _positive_class_probs(estimator: Any, X: Any) -> np.ndarray:
    probs = estimator.predict_proba(X)
    classes = list(getattr(estimator, "classes_", [0, 1]))
    pos_idx = classes.index(1) if 1 in classes else probs.shape[1] - 1
    return np.asarray(probs[:, pos_idx], dtype=float)


def fit_predict_svm_fold(
    train_texts: list[str],
    y_train: np.ndarray,
    groups_train: np.ndarray | None,
    val_texts: list[str],
    seed: int = SEED,
    fold_id: int = 0,
    c_grid: tuple[float, ...] = SVM_C_GRID,
) -> tuple[np.ndarray, np.ndarray, Pipeline, dict[str, Any]]:
    """Tune LinearSVC C on inner train/val split, refit on outer train fold only, and predict val."""
    tr_idx, va_idx = make_inner_val_split(y_train, groups_train, seed=seed + fold_id)
    inner_train_texts = [train_texts[i] for i in tr_idx]
    inner_val_texts = [train_texts[i] for i in va_idx]
    y_inner_train = y_train[tr_idx]
    y_inner_val = y_train[va_idx]

    vec_inner = build_tfidf_feature_union()
    X_inner_train = vec_inner.fit_transform(inner_train_texts)
    X_inner_val = vec_inner.transform(inner_val_texts)
    inner_calib_cv = _make_calibration_cv(y_inner_train, seed=seed + fold_id)

    best_score = (-2.0, -2.0)
    best_c = float(c_grid[0])
    inner_scores: dict[str, float] = {}

    for c_val in c_grid:
        svc = LinearSVC(
            C=float(c_val),
            class_weight="balanced",
            random_state=seed,
            max_iter=5000,
        )
        calib = CalibratedClassifierCV(estimator=svc, method="sigmoid", cv=inner_calib_cv)
        calib.fit(X_inner_train, y_inner_train)
        prob_inner = _positive_class_probs(calib, X_inner_val)
        pred_inner = (prob_inner >= 0.5).astype(int)
        metrics_inner = evaluate_predictions(y_inner_val, prob_inner, pred_inner)
        inner_scores[str(c_val)] = metrics_inner["mcc"]
        candidate_score = (metrics_inner["mcc"], metrics_inner["pr_auc"])
        if candidate_score > best_score:
            best_score = candidate_score
            best_c = float(c_val)

    vec_outer = build_tfidf_feature_union()
    X_train_outer = vec_outer.fit_transform(train_texts)
    X_val_outer = vec_outer.transform(val_texts)
    outer_calib_cv = _make_calibration_cv(y_train, seed=seed + fold_id)

    best_svc = LinearSVC(
        C=best_c,
        class_weight="balanced",
        random_state=seed,
        max_iter=5000,
    )
    best_calib = CalibratedClassifierCV(estimator=best_svc, method="sigmoid", cv=outer_calib_cv)
    best_calib.fit(X_train_outer, y_train)

    y_prob = _positive_class_probs(best_calib, X_val_outer)
    y_pred = (y_prob >= 0.5).astype(int)

    pipeline = Pipeline([("features", vec_outer), ("classifier", best_calib)])
    feat_stats = _extract_feature_union_stats(vec_outer, X_train_outer)
    fold_info = {
        "best_C": best_c,
        "inner_val_mcc_by_C": inner_scores,
        **feat_stats,
    }
    return y_prob, y_pred, pipeline, fold_info


def _prepare_sklearn_mlp_data(
    X_train: Any,
    y_train: np.ndarray,
    seed: int,
) -> tuple[Any, np.ndarray, np.ndarray, float]:
    """Ensure MLPClassifier(early_stopping=True) has enough minority samples & valid split size."""
    counts = Counter(int(v) for v in y_train.tolist())
    min_count = min(counts.values()) if counts else 0

    X_fit = X_train
    y_fit = y_train
    if min_count < 3:
        # Duplicate minority samples minimally when tiny synthetic folds have <3 positives/negatives.
        from scipy import sparse

        rng = np.random.default_rng(seed)
        minority_cls = 1 if counts.get(1, 0) <= counts.get(0, 0) else 0
        min_idx = np.where(y_train == minority_cls)[0]
        needed = 3 - len(min_idx)
        extra_idx = rng.choice(min_idx, size=needed, replace=True)
        X_extra = X_train[extra_idx]
        X_fit = sparse.vstack([X_train, X_extra]) if sparse.issparse(X_train) else np.vstack([X_train, X_extra])
        y_fit = np.concatenate([y_train, y_train[extra_idx]])

    n_fit = len(y_fit)
    val_fraction = 0.1
    if int(math.floor(val_fraction * n_fit)) < 2:
        val_fraction = min(0.35, max(0.1, 3.0 / float(n_fit)))

    sample_weights = compute_sample_weight(class_weight="balanced", y=y_fit)
    return X_fit, y_fit, sample_weights, float(val_fraction)


def fit_predict_mlp_sklearn_fold(
    train_texts: list[str],
    y_train: np.ndarray,
    val_texts: list[str],
    seed: int = SEED,
    fold_id: int = 0,
    smoke_test: bool = False,
) -> tuple[np.ndarray, np.ndarray, Pipeline, dict[str, Any]]:
    """Train scikit-learn MLPClassifier fallback on train-only TF-IDF with balanced weights."""
    vec_outer = build_tfidf_feature_union()
    X_train_outer = vec_outer.fit_transform(train_texts)
    X_val_outer = vec_outer.transform(val_texts)

    X_fit, y_fit, sample_weights, val_fraction = _prepare_sklearn_mlp_data(
        X_train_outer, y_train, seed=seed + fold_id
    )

    max_iter = 60 if smoke_test else 200
    n_iter_no_change = 5 if smoke_test else 10
    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        alpha=1e-4,
        batch_size=min(64, max(8, len(y_fit) // 4)),
        learning_rate_init=1e-3,
        max_iter=max_iter,
        shuffle=True,
        random_state=seed,
        early_stopping=True,
        validation_fraction=val_fraction,
        n_iter_no_change=n_iter_no_change,
    )
    mlp.fit(X_fit, y_fit, sample_weight=sample_weights)

    y_prob = _positive_class_probs(mlp, X_val_outer)
    y_pred = (y_prob >= 0.5).astype(int)

    pipeline = Pipeline([("features", vec_outer), ("classifier", mlp)])
    feat_stats = _extract_feature_union_stats(vec_outer, X_train_outer)
    fold_info = {
        "backend": "sklearn",
        "device": "cpu",
        "n_iter": int(getattr(mlp, "n_iter_", 0)),
        "max_iter": max_iter,
        "validation_fraction": val_fraction,
        **feat_stats,
    }
    return y_prob, y_pred, pipeline, fold_info


def _build_pytorch_mlp_net(input_dim: int, dropout: float = 0.3) -> Any:
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(input_dim, 256),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(128, 1),
    )


def _eval_pytorch_split(
    model: Any,
    X_sparse: Any,
    y_true: np.ndarray | None,
    criterion: Any | None,
    device: Any,
    batch_size: int = 256,
) -> tuple[np.ndarray, float]:
    import torch

    n_rows = X_sparse.shape[0]
    if n_rows == 0:
        return np.zeros((0,), dtype=float), 0.0

    probs: list[np.ndarray] = []
    total_loss = 0.0
    model.eval()
    with torch.inference_mode():
        for start in range(0, n_rows, batch_size):
            end = min(start + batch_size, n_rows)
            chunk = X_sparse[start:end].toarray().astype(np.float32, copy=False)
            xb = torch.from_numpy(chunk).to(device)
            logits = model(xb).squeeze(-1)
            if criterion is not None and y_true is not None:
                yb = torch.from_numpy(y_true[start:end].astype(np.float32, copy=False)).to(device)
                total_loss += float(criterion(logits, yb).item()) * (end - start)
            batch_probs = torch.sigmoid(logits).detach().cpu().numpy()
            probs.append(np.atleast_1d(batch_probs))
    mean_loss = total_loss / float(n_rows) if (criterion is not None and y_true is not None) else 0.0
    return np.concatenate(probs).astype(float), float(mean_loss)


def _predict_pytorch_probs(
    model: Any,
    X_sparse: Any,
    device: Any,
    batch_size: int = 256,
) -> np.ndarray:
    probs, _ = _eval_pytorch_split(
        model=model,
        X_sparse=X_sparse,
        y_true=None,
        criterion=None,
        device=device,
        batch_size=batch_size,
    )
    return probs


def fit_predict_mlp_pytorch_fold(
    train_texts: list[str],
    y_train: np.ndarray,
    groups_train: np.ndarray | None,
    val_texts: list[str],
    seed: int = SEED,
    fold_id: int = 0,
    smoke_test: bool = False,
    tune: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    """Train PyTorch 2-hidden-layer MLP with BCEWithLogitsLoss(pos_weight), AdamW, and MCC early stopping."""
    import copy
    import torch
    import torch.nn as nn

    set_seed(seed + fold_id, include_torch=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_idx, va_idx = make_inner_val_split(y_train, groups_train, seed=seed + fold_id)
    inner_train_texts = [train_texts[i] for i in tr_idx]
    inner_val_texts = [train_texts[i] for i in va_idx]
    y_inner_train = y_train[tr_idx]
    y_inner_val = y_train[va_idx]

    vec_fold = build_tfidf_feature_union()
    X_inner_train = vec_fold.fit_transform(inner_train_texts)
    X_inner_val = vec_fold.transform(inner_val_texts)
    X_outer_val = vec_fold.transform(val_texts)

    input_dim = int(X_inner_train.shape[1])
    n_pos = int((y_inner_train == 1).sum())
    n_neg = int((y_inner_train == 0).sum())
    pos_weight_val = float(n_neg / max(n_pos, 1))
    pos_weight_tensor = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)

    lr_candidates = (1e-3, 5e-4) if tune else (1e-3,)
    batch_size = min(64, max(8, len(y_inner_train)))
    max_epochs = 4 if smoke_test else 30
    patience = 2 if smoke_test else 5
    dropout = 0.3
    weight_decay = 1e-4

    overall_best_score = (-2.0, -float("inf"))
    overall_best_state: dict[str, Any] | None = None
    overall_best_lr = lr_candidates[0]
    overall_best_epoch = 1

    for cand_idx, lr in enumerate(lr_candidates):
        set_seed(seed + fold_id * 100 + cand_idx, include_torch=True)
        model = _build_pytorch_mlp_net(input_dim=input_dim, dropout=dropout).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        best_val_score = (-2.0, -float("inf"))
        best_state: dict[str, Any] | None = None
        best_epoch = 1
        no_improve = 0

        for epoch in range(1, max_epochs + 1):
            model.train()
            rng = np.random.default_rng(seed + fold_id * 1000 + epoch)
            perm = rng.permutation(len(y_inner_train))
            for start in range(0, len(perm), batch_size):
                batch_idx = perm[start : start + batch_size]
                xb_np = X_inner_train[batch_idx].toarray().astype(np.float32, copy=False)
                yb_np = y_inner_train[batch_idx].astype(np.float32, copy=False)
                xb = torch.from_numpy(xb_np).to(device)
                yb = torch.from_numpy(yb_np).to(device)

                optimizer.zero_grad()
                logits = model(xb).squeeze(-1)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

            val_probs, val_loss = _eval_pytorch_split(
                model=model,
                X_sparse=X_inner_val,
                y_true=y_inner_val,
                criterion=criterion,
                device=device,
            )
            val_preds = (val_probs >= 0.5).astype(int)
            val_mcc = evaluate_predictions(y_inner_val, val_probs, val_preds)["mcc"]

            cand_score = (val_mcc, -val_loss)
            if best_state is None or cand_score > best_val_score:
                best_val_score = cand_score
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
                best_epoch = epoch
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        if overall_best_state is None or best_val_score > overall_best_score:
            overall_best_score = best_val_score
            overall_best_state = best_state
            overall_best_lr = lr
            overall_best_epoch = best_epoch

    assert overall_best_state is not None
    final_model = _build_pytorch_mlp_net(input_dim=input_dim, dropout=dropout).to(device)
    final_model.load_state_dict({k: v.to(device) for k, v in overall_best_state.items()})

    y_prob = _predict_pytorch_probs(final_model, X_outer_val, device=device)
    y_pred = (y_prob >= 0.5).astype(int)

    bundle = {
        "backend": "pytorch",
        "model_name": "tfidf_mlp",
        "seed": seed,
        "input_dim": input_dim,
        "hidden_dims": [256, 128],
        "dropout": dropout,
        "lr": overall_best_lr,
        "weight_decay": weight_decay,
        "pos_weight": pos_weight_val,
        "best_epoch": overall_best_epoch,
        "best_inner_val_mcc": float(overall_best_score[0]),
        "state_dict": overall_best_state,
        "vectorizer": vec_fold,
    }
    feat_stats = _extract_feature_union_stats(vec_fold, X_inner_train)
    fold_info = {
        "backend": "pytorch",
        "device": str(device),
        "lr": float(overall_best_lr),
        "best_epoch": int(overall_best_epoch),
        "inner_val_mcc": float(overall_best_score[0]),
        "pos_weight": pos_weight_val,
        **feat_stats,
    }
    return y_prob, y_pred, bundle, fold_info


def _write_oof_csv_atomic(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    out_df = df[OOF_COLUMNS].copy()
    out_df.to_csv(tmp_path, index=False, encoding="utf-8", lineterminator="\n")
    os.replace(tmp_path, path)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _save_joblib_atomic(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    joblib.dump(obj, tmp_path)
    os.replace(tmp_path, path)


def _save_pytorch_bundle_atomic(bundle: dict[str, Any], pt_path: Path, variant: str, best_fold: int) -> Path:
    import torch

    pt_path.parent.mkdir(parents=True, exist_ok=True)
    vec_path = pt_path.with_name(f"{pt_path.stem}_vectorizer.joblib")
    _save_joblib_atomic(bundle["vectorizer"], vec_path)

    checkpoint = {
        "backend": "pytorch",
        "model_name": "tfidf_mlp",
        "variant": variant,
        "seed": int(bundle["seed"]),
        "input_dim": int(bundle["input_dim"]),
        "hidden_dims": list(bundle["hidden_dims"]),
        "dropout": float(bundle["dropout"]),
        "lr": float(bundle["lr"]),
        "weight_decay": float(bundle["weight_decay"]),
        "pos_weight": float(bundle["pos_weight"]),
        "best_epoch": int(bundle["best_epoch"]),
        "best_fold": int(best_fold),
        "best_inner_val_mcc": float(bundle["best_inner_val_mcc"]),
        "vectorizer_filename": vec_path.name,
        "state_dict": bundle["state_dict"],
    }
    tmp_path = pt_path.with_name(pt_path.name + ".tmp")
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, pt_path)
    return vec_path


def load_tfidf_model(model_path: Path | str) -> dict[str, Any]:
    """Load a saved tfidf_svm (.joblib) or tfidf_mlp (.joblib or .pt) bundle for inference."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Saved model file not found: {path}")

    if path.suffix == ".joblib":
        pipeline = joblib.load(path)
        return {
            "backend": "sklearn",
            "model_path": str(path),
            "pipeline": pipeline,
        }

    if path.suffix == ".pt":
        import torch

        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            ckpt = torch.load(path, map_location="cpu")

        vec_name = ckpt.get("vectorizer_filename") or f"{path.stem}_vectorizer.joblib"
        vec_path = path.with_name(vec_name)
        if not vec_path.exists():
            raise FileNotFoundError(f"Companion vectorizer not found for PyTorch bundle: {vec_path}")
        vectorizer = joblib.load(vec_path)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = _build_pytorch_mlp_net(
            input_dim=int(ckpt["input_dim"]),
            dropout=float(ckpt.get("dropout", 0.3)),
        ).to(device)
        net.load_state_dict({k: v.to(device) for k, v in ckpt["state_dict"].items()})
        net.eval()
        return {
            "backend": "pytorch",
            "model_path": str(path),
            "vectorizer_path": str(vec_path),
            "vectorizer": vectorizer,
            "model": net,
            "device": device,
            "checkpoint": ckpt,
        }

    raise ValueError(f"Unsupported model file extension: {path.suffix}")


def predict_tfidf_model(
    loaded_bundle: dict[str, Any] | Pipeline,
    texts: list[str],
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference on already variant-preprocessed texts using a loaded model bundle or Pipeline."""
    if isinstance(loaded_bundle, Pipeline):
        probs = _positive_class_probs(loaded_bundle, texts)
        preds = (probs >= 0.5).astype(int)
        return probs, preds

    backend = loaded_bundle.get("backend")
    if backend == "sklearn":
        pipeline = loaded_bundle["pipeline"]
        probs = _positive_class_probs(pipeline, texts)
        preds = (probs >= 0.5).astype(int)
        return probs, preds

    if backend == "pytorch":
        X_mat = loaded_bundle["vectorizer"].transform(texts)
        probs = _predict_pytorch_probs(
            loaded_bundle["model"],
            X_mat,
            device=loaded_bundle["device"],
            batch_size=batch_size,
        )
        preds = (probs >= 0.5).astype(int)
        return probs, preds

    raise ValueError(f"Unsupported loaded bundle backend: {backend!r}")


def _run_cv_for_model(
    df: pd.DataFrame,
    preprocessed_texts: list[str],
    model_name: str,
    variant: str,
    output_dir: Path,
    seed: int = SEED,
    mlp_backend: str = "auto",
    smoke_test: bool = False,
    tune: bool = False,
) -> dict[str, Any]:
    start_time = time.perf_counter()
    set_seed(seed, include_torch=(model_name == "tfidf_mlp" and mlp_backend == "pytorch"))

    folds = sorted(df["fold"].unique().tolist())
    y_all = df["gold_label"].to_numpy(dtype=int)
    groups_all = df["normalized_group_key"].astype(str).to_numpy()

    oof_prob = np.zeros(len(df), dtype=float)
    oof_pred = np.zeros(len(df), dtype=int)
    per_fold_metrics: list[dict[str, Any]] = []
    fold_infos: list[dict[str, Any]] = []

    best_fold_id = folds[0]
    best_fold_score = (-2.0, -2.0)
    best_fold_artifact: Any = None

    for fold_id in folds:
        val_mask = (df["fold"] == fold_id).to_numpy()
        train_mask = ~val_mask
        train_idx = np.where(train_mask)[0]
        val_idx = np.where(val_mask)[0]

        train_texts = [preprocessed_texts[i] for i in train_idx]
        val_texts = [preprocessed_texts[i] for i in val_idx]
        y_train = y_all[train_idx]
        y_val = y_all[val_idx]
        groups_train = groups_all[train_idx]

        if model_name == "tfidf_svm":
            y_prob, y_pred, artifact, f_info = fit_predict_svm_fold(
                train_texts=train_texts,
                y_train=y_train,
                groups_train=groups_train,
                val_texts=val_texts,
                seed=seed,
                fold_id=int(fold_id),
            )
        elif mlp_backend == "pytorch":
            y_prob, y_pred, artifact, f_info = fit_predict_mlp_pytorch_fold(
                train_texts=train_texts,
                y_train=y_train,
                groups_train=groups_train,
                val_texts=val_texts,
                seed=seed,
                fold_id=int(fold_id),
                smoke_test=smoke_test,
                tune=tune,
            )
        else:
            y_prob, y_pred, artifact, f_info = fit_predict_mlp_sklearn_fold(
                train_texts=train_texts,
                y_train=y_train,
                val_texts=val_texts,
                seed=seed,
                fold_id=int(fold_id),
                smoke_test=smoke_test,
            )

        oof_prob[val_idx] = y_prob
        oof_pred[val_idx] = y_pred

        fold_eval = evaluate_predictions(y_val, y_prob, y_pred)
        per_fold_metrics.append({"fold": int(fold_id), **fold_eval})
        fold_infos.append({"fold": int(fold_id), **f_info})

        cand = (fold_eval["mcc"], fold_eval["f1_pos"])
        if best_fold_artifact is None or cand > best_fold_score:
            best_fold_score = cand
            best_fold_id = int(fold_id)
            best_fold_artifact = artifact

    oof_df = pd.DataFrame(
        {
            "comment_id": df["comment_id"].astype(str),
            "fold": df["fold"].astype(int),
            "y_true": y_all.astype(int),
            "y_prob": oof_prob.astype(float),
            "y_pred": oof_pred.astype(int),
            "domain_category": df["domain_category"].astype(str),
            "sampling_bucket": df["sampling_bucket"].astype(str),
        }
    )
    oof_path = output_dir / "metrics" / f"oof_{model_name}_{variant}.csv"
    _write_oof_csv_atomic(oof_path, oof_df)

    models_dir = output_dir / "models"
    vec_path: Path | None = None
    if model_name == "tfidf_svm":
        model_path = models_dir / f"tfidf_svm_{variant}.joblib"
        _save_joblib_atomic(best_fold_artifact, model_path)
    elif mlp_backend == "pytorch":
        model_path = models_dir / f"tfidf_mlp_{variant}.pt"
        vec_path = _save_pytorch_bundle_atomic(
            best_fold_artifact,
            pt_path=model_path,
            variant=variant,
            best_fold=best_fold_id,
        )
    else:
        model_path = models_dir / f"tfidf_mlp_{variant}.joblib"
        _save_joblib_atomic(best_fold_artifact, model_path)

    best_fold_info = next(item for item in fold_infos if item["fold"] == best_fold_id)
    vocab_per_fold = [int(item["vocab_size"]) for item in fold_infos]
    word_vocab_per_fold = [int(item["word_vocab_size"]) for item in fold_infos]
    char_vocab_per_fold = [int(item["char_vocab_size"]) for item in fold_infos]
    sparsity_per_fold = [float(item["sparsity"]) for item in fold_infos]

    if model_name == "tfidf_svm":
        c_counts = Counter(float(item["best_C"]) for item in fold_infos)
        mode_c = sorted(c_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        best_hyperparams: dict[str, Any] = {
            "C": float(mode_c),
            "best_fold_C": float(best_fold_info["best_C"]),
            "per_fold_C": {str(item["fold"]): float(item["best_C"]) for item in fold_infos},
            "c_grid": [float(c) for c in SVM_C_GRID],
            "class_weight": "balanced",
            "calibration_method": "sigmoid",
        }
        backend_label = "sklearn_linear_svc_calibrated"
    elif mlp_backend == "pytorch":
        best_hyperparams = {
            "backend": "pytorch",
            "hidden_dims": [256, 128],
            "dropout": 0.3,
            "lr": float(best_fold_info["lr"]),
            "weight_decay": 1e-4,
            "best_epoch": int(best_fold_info["best_epoch"]),
            "per_fold_best_epoch": {str(item["fold"]): int(item["best_epoch"]) for item in fold_infos},
        }
        backend_label = "pytorch"
    else:
        best_hyperparams = {
            "backend": "sklearn",
            "hidden_layer_sizes": [256, 128],
            "activation": "relu",
            "alpha": 1e-4,
            "early_stopping": True,
            "class_balance": "balanced_sample_weight",
            "per_fold_n_iter": {str(item["fold"]): int(item["n_iter"]) for item in fold_infos},
        }
        backend_label = "sklearn"

    summary_mean_std = summarize_per_fold_metrics(per_fold_metrics)
    oof_overall = evaluate_predictions(y_all, oof_prob, oof_pred)

    extra: dict[str, Any] = {
        "backend": backend_label,
        "vocab_size": int(best_fold_info["vocab_size"]),
        "vocab_size_mean": float(np.mean(vocab_per_fold)),
        "vocab_size_per_fold": vocab_per_fold,
        "word_vocab_size_per_fold": word_vocab_per_fold,
        "char_vocab_size_per_fold": char_vocab_per_fold,
        "sparsity": float(best_fold_info["sparsity"]),
        "sparsity_mean": float(np.mean(sparsity_per_fold)),
        "sparsity_per_fold": sparsity_per_fold,
        "best_fold": int(best_fold_id),
        "model_path": str(model_path),
        "oof_csv_path": str(oof_path),
        "n_samples": int(len(df)),
        "n_folds": int(len(folds)),
        "smoke_test": bool(smoke_test),
        "device": str(best_fold_info.get("device", "cpu")),
        "training_time_sec": round(time.perf_counter() - start_time, 4),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    if vec_path is not None:
        extra["vectorizer_path"] = str(vec_path)

    eval_payload: dict[str, Any] = {
        "model": model_name,
        "variant": variant,
        "seed": int(seed),
        "best_hyperparams": best_hyperparams,
        "per_fold": per_fold_metrics,
        "summary_mean_std": summary_mean_std,
        "oof_overall": oof_overall,
        "extra": extra,
    }
    eval_path = output_dir / "metrics" / f"eval_{model_name}_{variant}.json"
    _write_json_atomic(eval_path, eval_payload)
    return eval_payload


def run_tfidf_training(
    variant: str = "both",
    models: str = "both",
    mlp_backend: str = "auto",
    splits_csv: Path | str | None = None,
    gold_csv: Path | str | None = None,
    output_dir: Path | str | None = None,
    seed: int = SEED,
    smoke_test: bool = False,
    tune: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run 5-fold cross-validation training for requested TF-IDF variants and models."""
    resolved_output = Path(output_dir) if output_dir is not None else (
        DEFAULT_SMOKE_OUTPUT_DIR if smoke_test else DEFAULT_OUTPUT_DIR
    )
    if smoke_test and resolved_output.resolve() == DEFAULT_OUTPUT_DIR.resolve():
        raise ValueError(
            f"Refusing to write --smoke-test outputs into production directory {DEFAULT_OUTPUT_DIR}."
        )

    variants_to_run = list(VALID_VARIANTS) if variant == "both" else [variant]
    models_to_run = (
        ["tfidf_svm", "tfidf_mlp"]
        if models == "both"
        else (["tfidf_svm"] if models == "svm" else ["tfidf_mlp"])
    )
    resolved_mlp_backend = resolve_mlp_backend(mlp_backend) if "tfidf_mlp" in models_to_run else "sklearn"

    splits_path = Path(splits_csv) if splits_csv is not None else DEFAULT_SPLITS_CSV
    gold_path = Path(gold_csv) if gold_csv is not None else DEFAULT_GOLD_CSV

    if smoke_test and splits_csv is None and gold_csv is None and not (splits_path.exists() and gold_path.exists()):
        df = build_synthetic_grouped_dataset(n_per_fold=30, n_folds=5, seed=seed)
    else:
        df = load_joined_dataset(splits_path, gold_path)
        if smoke_test:
            df = subsample_for_smoke_test(df, max_per_fold=40, seed=seed)

    results: dict[str, dict[str, Any]] = {}
    raw_texts = df["raw_text"].tolist()

    for var in variants_to_run:
        preprocessed = preprocess_texts(raw_texts, variant=var)
        for model_name in models_to_run:
            key = f"{model_name}_{var}"
            results[key] = _run_cv_for_model(
                df=df,
                preprocessed_texts=preprocessed,
                model_name=model_name,
                variant=var,
                output_dir=resolved_output,
                seed=seed,
                mlp_backend=resolved_mlp_backend,
                smoke_test=smoke_test,
                tune=tune,
            )
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Generation 1 TF-IDF (Word + Char N-Gram) LinearSVM & MLP models across 5 CV folds."
    )
    parser.add_argument(
        "--variant",
        choices=("raw", "normalized", "both"),
        default="both",
        help="Input text preprocessing variant (default: both).",
    )
    parser.add_argument(
        "--models",
        choices=("svm", "mlp", "both"),
        default="both",
        help="Which classical TF-IDF model(s) to train (default: both).",
    )
    parser.add_argument(
        "--mlp-backend",
        choices=("auto", "pytorch", "sklearn"),
        default="auto",
        help="MLP backend: auto uses PyTorch if installed else sklearn MLPClassifier.",
    )
    parser.add_argument(
        "--splits-csv",
        type=Path,
        default=None,
        help=f"Path to CV splits CSV (default: {DEFAULT_SPLITS_CSV}).",
    )
    parser.add_argument(
        "--gold-csv",
        type=Path,
        default=None,
        help=f"Path to gold standard labeled CSV (default: {DEFAULT_GOLD_CSV}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output root directory (default: outputs/, or outputs/smoke_test_tfidf in --smoke-test mode).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Global random seed (default: 42).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast end-to-end smoke check without overwriting production outputs/.",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Enable PyTorch MLP learning-rate tuning across {1e-3, 5e-4}.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    results = run_tfidf_training(
        variant=args.variant,
        models=args.models,
        mlp_backend=args.mlp_backend,
        splits_csv=args.splits_csv,
        gold_csv=args.gold_csv,
        output_dir=args.output_dir,
        seed=args.seed,
        smoke_test=args.smoke_test,
        tune=args.tune,
    )
    for key, payload in results.items():
        mcc_mean = payload["summary_mean_std"]["mcc"]["mean"]
        f1_mean = payload["summary_mean_std"]["f1_pos"]["mean"]
        backend = payload["extra"]["backend"]
        print(
            f"[{key}] backend={backend} mcc_mean={mcc_mean:.4f} "
            f"f1_pos_mean={f1_mean:.4f} -> {payload['extra']['model_path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
