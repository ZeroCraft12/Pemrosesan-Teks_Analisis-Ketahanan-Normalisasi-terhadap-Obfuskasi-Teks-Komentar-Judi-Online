import argparse
import copy
import csv
import importlib.util
import itertools
import json
import os
import random
import sys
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
from sklearn.model_selection import StratifiedGroupKFold


SEED = 42
MAX_LEN = 96
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_IDX = 0
UNK_IDX = 1

DEFAULT_VECTOR_SIZE = 200
VECTOR_SIZE_CHOICES = (100, 200)
VALID_VARIANTS = ("raw", "normalized")

OOF_COLUMNS = [
    "comment_id",
    "fold",
    "y_true",
    "y_prob",
    "y_pred",
    "domain_category",
    "sampling_bucket",
]

METRIC_NAMES = (
    "mcc",
    "f1_pos",
    "f1_macro",
    "precision_pos",
    "recall_pos",
    "pr_auc",
    "roc_auc",
)

HYPERPARAM_GRID: dict[str, list[Any]] = {
    "num_layers": [1, 2],
    "hidden_size": [64, 128],
    "dropout": [0.2, 0.3, 0.5],
    "lr": [1e-3, 5e-4],
    "batch_size": [32, 64],
}

DEFAULT_HYPERPARAMS: dict[str, Any] = {
    "vector_size": DEFAULT_VECTOR_SIZE,
    "num_layers": 2,
    "hidden_size": 128,
    "dropout": 0.3,
    "lr": 1e-3,
    "batch_size": 32,
}

SMOKE_HYPERPARAMS: dict[str, Any] = {
    "vector_size": 32,
    "num_layers": 1,
    "hidden_size": 16,
    "dropout": 0.2,
    "lr": 1e-3,
    "batch_size": 8,
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_V1_CSV = RAW_DIR / "raw_youtube_comments.csv"
RAW_V2_CSV = RAW_DIR / "raw_youtube_comments_v2_extra.csv"
DEFAULT_SPLITS_CSV = PROCESSED_DIR / "cv_splits_seed42.csv"
DEFAULT_GOLD_CSV = PROCESSED_DIR / "gold_standard_labeled.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_SMOKE_OUTPUT_DIR = DEFAULT_OUTPUT_DIR / "_smoke_test"
NORM_PIPELINE_PATH = PROJECT_ROOT / "src" / "02_normalization_pipeline.py"

_NORM_MODULE_CACHE: tuple[int, Any] | None = None


def set_seed(seed: int = SEED) -> None:
    """Lock deterministic seeds across Python, NumPy, and PyTorch (when installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:
        torch = None

    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def load_normalization_module(norm_path: Path = NORM_PIPELINE_PATH) -> Any:
    """Dynamically import src/02_normalization_pipeline.py via importlib."""
    global _NORM_MODULE_CACHE
    path = Path(norm_path)
    if not path.exists():
        raise FileNotFoundError(f"Normalization module not found: {path}")

    mtime_ns = path.stat().st_mtime_ns
    if _NORM_MODULE_CACHE is not None and _NORM_MODULE_CACHE[0] == mtime_ns:
        return _NORM_MODULE_CACHE[1]

    spec = importlib.util.spec_from_file_location("normalization_pipeline_02", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _NORM_MODULE_CACHE = (mtime_ns, mod)
    return mod


def get_normalizer_functions(
    norm_path: Path = NORM_PIPELINE_PATH,
) -> tuple[Callable[[str], str], Callable[..., Any]]:
    """Return (normalize_raw_minimal, normalize_4layer) dynamically."""
    mod = load_normalization_module(norm_path)
    raw_fn = getattr(mod, "normalize_raw_minimal", None)
    norm_fn = getattr(mod, "normalize_4layer", None)
    if not callable(raw_fn) or not callable(norm_fn):
        raise AttributeError(f"Expected normalize_raw_minimal and normalize_4layer in {norm_path}")
    return raw_fn, norm_fn


def normalize_for_variant(text: Any, variant: str) -> str:
    """Normalize one comment according to the ablation variant ('raw' vs 'normalized')."""
    if variant not in VALID_VARIANTS:
        raise ValueError(f"Unsupported variant {variant!r}. Expected one of {VALID_VARIANTS}.")

    raw_fn, norm_fn = get_normalizer_functions()
    text_str = "" if text is None or (isinstance(text, float) and np.isnan(text)) else str(text)
    if variant == "raw":
        return str(raw_fn(text_str))
    res = norm_fn(text_str, profile="neural")
    return str(res.get("normalized_text", "") if isinstance(res, dict) else res)


def normalize_texts(texts: Iterable[Any], variant: str) -> list[str]:
    """Normalize an iterable of comments for the chosen ablation variant."""
    if variant not in VALID_VARIANTS:
        raise ValueError(f"Unsupported variant {variant!r}. Expected one of {VALID_VARIANTS}.")

    raw_fn, norm_fn = get_normalizer_functions()
    out: list[str] = []
    if variant == "raw":
        for text in texts:
            text_str = "" if text is None or (isinstance(text, float) and np.isnan(text)) else str(text)
            out.append(str(raw_fn(text_str)))
    else:
        for text in texts:
            text_str = "" if text is None or (isinstance(text, float) and np.isnan(text)) else str(text)
            res = norm_fn(text_str, profile="neural")
            out.append(str(res.get("normalized_text", "") if isinstance(res, dict) else res))
    return out


def tokenize_text(text: Any) -> list[str]:
    """Split normalized comment string into whitespace-delimited tokens."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return []
    return [tok for tok in str(text).strip().split() if tok]


def _write_csv_atomic(path: Path, df: pd.DataFrame, columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    out_df = df[columns] if columns is not None else df
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        out_df.to_csv(f, index=False, lineterminator="\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def load_unsupervised_corpus(
    input_csv: Path | str | None = None,
    v1_csv: Path | str = RAW_V1_CSV,
    v2_csv: Path | str = RAW_V2_CSV,
    limit: int | None = None,
    return_stats: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, Any]]:
    """Load deduplicated non-empty raw comments for unsupervised FastText pretraining.

    By default, combines v1 (`raw_youtube_comments.csv`) and v2_extra
    (`raw_youtube_comments_v2_extra.csv`), deduplicates by `comment_id` (keep first),
    and drops rows whose `raw_text` is empty or whitespace-only (81,044 rows total).
    Never modifies any file in `data/raw/`.
    """
    if input_csv is not None:
        source_specs = [("custom", Path(input_csv))]
    else:
        source_specs = [("v1", Path(v1_csv)), ("v2_extra", Path(v2_csv))]

    frames: list[pd.DataFrame] = []
    for batch_name, src_path in source_specs:
        if not src_path.exists():
            raise FileNotFoundError(f"Unsupervised corpus CSV not found: {src_path}")
        df_part = pd.read_csv(src_path, dtype=str, keep_default_na=False)
        if "raw_text" not in df_part.columns:
            raise ValueError(f"Missing required 'raw_text' column in {src_path}")
        if "comment_id" not in df_part.columns:
            df_part["comment_id"] = [f"{batch_name}_{idx}" for idx in range(len(df_part))]
        df_part = df_part[["comment_id", "raw_text"]].copy()
        df_part["source_batch"] = batch_name
        frames.append(df_part)

    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["comment_id", "raw_text", "source_batch"]
    )
    total_input_rows = int(len(combined))

    seen_cids: set[str] = set()
    keep_mask: list[bool] = []
    dedup_dropped_rows = 0
    for cid in combined["comment_id"].tolist():
        cid_clean = str(cid).strip()
        if cid_clean:
            if cid_clean in seen_cids:
                keep_mask.append(False)
                dedup_dropped_rows += 1
                continue
            seen_cids.add(cid_clean)
        keep_mask.append(True)

    dedup_df = combined.loc[keep_mask].reset_index(drop=True)
    non_empty_mask = dedup_df["raw_text"].astype(str).str.strip() != ""
    dropped_empty_rows = int((~non_empty_mask).sum())
    cleaned_df = dedup_df.loc[non_empty_mask].reset_index(drop=True)
    kept_rows_before_limit = int(len(cleaned_df))

    if limit is not None and limit > 0:
        cleaned_df = cleaned_df.iloc[:limit].reset_index(drop=True)

    stats = {
        "sources": [str(p) for _, p in source_specs],
        "total_input_rows": total_input_rows,
        "dedup_dropped_rows": dedup_dropped_rows,
        "dropped_empty_rows": dropped_empty_rows,
        "kept_rows": kept_rows_before_limit,
        "returned_rows": int(len(cleaned_df)),
    }
    if return_stats:
        return cleaned_df, stats
    return cleaned_df


def load_cv_dataset(
    splits_csv: Path | str = DEFAULT_SPLITS_CSV,
    gold_csv: Path | str = DEFAULT_GOLD_CSV,
) -> pd.DataFrame:
    """Join cv_splits_seed42.csv with gold_standard_labeled.csv and validate anti-leakage."""
    splits_path = Path(splits_csv)
    gold_path = Path(gold_csv)
    if not splits_path.exists():
        raise FileNotFoundError(f"CV splits CSV not found: {splits_path}")
    if not gold_path.exists():
        raise FileNotFoundError(f"Gold standard CSV not found: {gold_path}")

    splits_df = pd.read_csv(splits_path, dtype={"comment_id": str}, keep_default_na=False)
    gold_df = pd.read_csv(gold_path, dtype={"comment_id": str}, keep_default_na=False)

    for col in ("comment_id", "fold"):
        if col not in splits_df.columns:
            raise ValueError(f"Missing required column {col!r} in {splits_path}")
    for col in ("comment_id", "raw_text"):
        if col not in gold_df.columns:
            raise ValueError(f"Missing required column {col!r} in {gold_path}")

    splits_df = splits_df.copy()
    gold_df = gold_df.copy()
    splits_df["comment_id"] = splits_df["comment_id"].astype(str).str.strip()
    gold_df["comment_id"] = gold_df["comment_id"].astype(str).str.strip()

    if splits_df["comment_id"].duplicated().any():
        raise ValueError(f"Duplicate comment_id rows found in {splits_path}")
    if gold_df["comment_id"].duplicated().any():
        gold_df = gold_df.drop_duplicates(subset=["comment_id"], keep="first")

    gold_cols_to_bring = [
        col
        for col in ("comment_id", "raw_text", "gold_label", "normalized_group_key", "domain_category", "sampling_bucket")
        if col in gold_df.columns and (col == "comment_id" or col not in splits_df.columns)
    ]
    merged = splits_df.merge(gold_df[gold_cols_to_bring], on="comment_id", how="inner")
    if len(merged) != len(splits_df):
        raise ValueError(
            f"Inner join lost rows: splits={len(splits_df)}, matched={len(merged)}. "
            "Check comment_id alignment between splits CSV and gold CSV."
        )

    for req_col in ("gold_label", "domain_category", "sampling_bucket", "raw_text"):
        if req_col not in merged.columns:
            raise ValueError(f"Joined dataset missing required column {req_col!r}")

    merged["fold"] = pd.to_numeric(merged["fold"], errors="raise").astype(int)
    merged["gold_label"] = pd.to_numeric(merged["gold_label"], errors="raise").astype(int)
    if not set(merged["gold_label"].unique()).issubset({0, 1}):
        raise ValueError("gold_label must only contain binary values {0, 1}.")

    if "normalized_group_key" in merged.columns:
        non_empty_groups = merged[merged["normalized_group_key"].astype(str).str.strip() != ""]
        if not non_empty_groups.empty:
            folds_per_group = non_empty_groups.groupby("normalized_group_key")["fold"].nunique()
            leaking = folds_per_group[folds_per_group > 1]
            if not leaking.empty:
                raise ValueError(
                    f"Group leakage detected: {len(leaking)} normalized_group_key values span multiple folds."
                )

    return merged.reset_index(drop=True)


def build_vocab(
    tokenized_texts: Sequence[Sequence[str]],
    min_freq: int = 1,
    max_vocab_size: int | None = None,
) -> dict[str, int]:
    """Build deterministic token->index vocabulary reserving 0=<pad> and 1=<unk>."""
    counts: dict[str, int] = {}
    for tokens in tokenized_texts:
        for tok in tokens:
            if tok in (PAD_TOKEN, UNK_TOKEN):
                continue
            counts[tok] = counts.get(tok, 0) + 1

    sorted_tokens = sorted(
        ((tok, freq) for tok, freq in counts.items() if freq >= min_freq),
        key=lambda item: (-item[1], item[0]),
    )
    if max_vocab_size is not None and max_vocab_size >= 2:
        sorted_tokens = sorted_tokens[: max_vocab_size - 2]

    vocab: dict[str, int] = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
    for tok, _ in sorted_tokens:
        vocab[tok] = len(vocab)
    return vocab


def encode_and_pad(
    tokenized_texts: Sequence[Sequence[str]],
    vocab: dict[str, int],
    max_len: int = MAX_LEN,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Convert tokenized texts to fixed-length padded int64 ID arrays and OOV stats."""
    if max_len <= 0:
        raise ValueError(f"max_len must be positive, got {max_len}")

    n_samples = len(tokenized_texts)
    input_ids = np.full((n_samples, max_len), PAD_IDX, dtype=np.int64)
    lengths = np.zeros((n_samples,), dtype=np.int64)

    total_tokens = 0
    unk_tokens = 0
    truncated_sequences = 0
    empty_sequences = 0

    for row_idx, tokens in enumerate(tokenized_texts):
        if not tokens:
            empty_sequences += 1
            continue
        if len(tokens) > max_len:
            truncated_sequences += 1
        clipped = tokens[:max_len]
        lengths[row_idx] = len(clipped)
        for col_idx, tok in enumerate(clipped):
            total_tokens += 1
            tok_id = vocab.get(tok, UNK_IDX)
            if tok_id == UNK_IDX:
                unk_tokens += 1
            input_ids[row_idx, col_idx] = tok_id

    oov_rate = float(unk_tokens / total_tokens) if total_tokens > 0 else 0.0
    stats = {
        "n_samples": n_samples,
        "max_len": max_len,
        "total_tokens": total_tokens,
        "unk_tokens": unk_tokens,
        "oov_rate": oov_rate,
        "truncated_sequences": truncated_sequences,
        "empty_sequences": empty_sequences,
    }
    return input_ids, lengths, stats


def compute_oov_rate(
    tokenized_texts: Sequence[Sequence[str]],
    vocab: dict[str, int],
) -> dict[str, Any]:
    """Compute exact token-level and sample-level OOV rate against a vocabulary."""
    total_tokens = 0
    unk_tokens = 0
    samples_with_oov = 0

    for tokens in tokenized_texts:
        sample_has_oov = False
        for tok in tokens:
            total_tokens += 1
            if tok not in vocab or vocab[tok] == UNK_IDX:
                unk_tokens += 1
                sample_has_oov = True
        if sample_has_oov:
            samples_with_oov += 1

    n_samples = len(tokenized_texts)
    return {
        "total_tokens": total_tokens,
        "unk_tokens": unk_tokens,
        "oov_rate": float(unk_tokens / total_tokens) if total_tokens > 0 else 0.0,
        "samples_with_oov": samples_with_oov,
        "sample_oov_rate": float(samples_with_oov / n_samples) if n_samples > 0 else 0.0,
    }


def compute_pos_weight(y_train: Sequence[int] | np.ndarray) -> float:
    """Compute BCEWithLogitsLoss pos_weight = n_neg / n_pos safely."""
    arr = np.asarray(y_train, dtype=np.int64)
    if arr.size == 0:
        raise ValueError("Cannot compute pos_weight on empty label array.")
    n_pos = int(np.sum(arr == 1))
    n_neg = int(np.sum(arr == 0))
    if n_pos == 0:
        return 1.0
    return float(n_neg / n_pos)


def save_vocab_json(
    path: Path | str,
    vocab: dict[str, int],
    *,
    max_len: int = MAX_LEN,
    variant: str = "normalized",
    extra: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "token_to_idx": vocab,
        "vocab_size": len(vocab),
        "pad_token": PAD_TOKEN,
        "unk_token": UNK_TOKEN,
        "pad_idx": PAD_IDX,
        "unk_idx": UNK_IDX,
        "max_len": max_len,
        "variant": variant,
    }
    if extra:
        payload.update(extra)
    _write_json_atomic(Path(path), payload)


def load_vocab_json(path: Path | str) -> dict[str, int]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_vocab = payload["token_to_idx"] if "token_to_idx" in payload else payload
    return {str(k): int(v) for k, v in raw_vocab.items()}


def train_custom_fasttext(
    tokenized_sentences: Sequence[Sequence[str]],
    *,
    vector_size: int = DEFAULT_VECTOR_SIZE,
    window: int = 5,
    min_n: int = 3,
    max_n: int = 5,
    sg: int = 1,
    epochs: int = 10,
    min_count: int = 2,
    workers: int = 1,
    seed: int = SEED,
    save_path: Path | str | None = None,
) -> Any:
    """Train unsupervised FastText model (lazy-importing gensim) and optionally save."""
    non_empty = [list(sent) for sent in tokenized_sentences if sent]
    if not non_empty:
        raise ValueError("Cannot train FastText on an empty tokenized corpus.")

    try:
        from gensim.models import FastText
    except ImportError as exc:  # pragma: no cover - verified on non-GPU local env
        raise ImportError(
            "gensim is required to train Custom FastText. Install gensim on your training environment."
        ) from exc

    set_seed(seed)
    model = FastText(
        sentences=non_empty,
        sg=sg,
        min_n=min_n,
        max_n=max_n,
        vector_size=vector_size,
        window=window,
        epochs=epochs,
        min_count=min_count,
        workers=workers,
        seed=seed,
    )
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(out_path))
    return model


def build_embedding_matrix(
    vocab: dict[str, int],
    ft_model: Any,
    vector_size: int,
    seed: int = SEED,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build (vocab_size, vector_size) embedding matrix from a FastText-like object."""
    vocab_size = len(vocab)
    matrix = np.zeros((vocab_size, vector_size), dtype=np.float32)

    wv = getattr(ft_model, "wv", ft_model)
    key_to_index = getattr(wv, "key_to_index", None)

    known_vecs: list[np.ndarray] = []
    in_ft_vocab = 0
    subword_resolved = 0
    subword_missed = 0
    missing_indices: list[int] = []

    for tok, idx in vocab.items():
        if idx == PAD_IDX or idx == UNK_IDX:
            continue
        in_vocab = bool(key_to_index is not None and tok in key_to_index)
        try:
            vec = np.asarray(wv[tok], dtype=np.float32)
            if vec.shape != (vector_size,) or not np.all(np.isfinite(vec)):
                raise ValueError(f"Invalid FastText vector shape/values for {tok!r}")
            matrix[idx] = vec
            known_vecs.append(vec)
            if in_vocab:
                in_ft_vocab += 1
            else:
                subword_resolved += 1
        except (KeyError, ValueError):
            missing_indices.append(idx)
            subword_missed += 1

    rng = np.random.default_rng(seed)
    if known_vecs:
        unk_vec = np.mean(np.stack(known_vecs, axis=0), axis=0).astype(np.float32)
    else:
        unk_vec = rng.normal(0.0, 0.05, size=vector_size).astype(np.float32)

    if UNK_IDX < vocab_size:
        matrix[UNK_IDX] = unk_vec
    for idx in missing_indices:
        matrix[idx] = unk_vec

    # Guarantee padding index remains exact zeros.
    if PAD_IDX < vocab_size:
        matrix[PAD_IDX] = 0.0

    stats = {
        "vocab_size": vocab_size,
        "vector_size": vector_size,
        "in_ft_vocab": in_ft_vocab,
        "subword_resolved": subword_resolved,
        "subword_missed": subword_missed,
        "ft_vocab_size": len(key_to_index) if key_to_index is not None else None,
    }
    return matrix, stats


def build_bilstm_model(
    *,
    embedding_matrix: np.ndarray | None = None,
    vocab_size: int | None = None,
    embedding_dim: int | None = None,
    hidden_size: int = 128,
    num_layers: int = 2,
    dropout: float = 0.3,
    padding_idx: int = PAD_IDX,
    freeze_embeddings: bool = False,
) -> Any:
    """Construct the FastText + SpatialDropout1D + BiLSTM + Max/AvgPool classifier (lazy-importing torch)."""
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:  # pragma: no cover - verified on non-GPU local env
        raise ImportError(
            "PyTorch (torch) is required to build or run FastTextBiLSTM."
        ) from exc

    class SpatialDropout1D(nn.Module):
        def __init__(self, p: float = 0.2) -> None:
            super().__init__()
            self.p = float(p)
            self.drop = nn.Dropout1d(self.p) if hasattr(nn, "Dropout1d") else nn.Dropout2d(self.p)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if not self.training or self.p <= 0.0:
                return x
            # Input shape: (B, T, C) -> permute to (B, C, T) so entire channels drop across T.
            x_perm = x.permute(0, 2, 1)
            if isinstance(self.drop, nn.Dropout2d):
                x_perm = self.drop(x_perm.unsqueeze(-1)).squeeze(-1)
            else:
                x_perm = self.drop(x_perm)
            return x_perm.permute(0, 2, 1)

    class FastTextBiLSTM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            if embedding_matrix is not None:
                emb_tensor = torch.as_tensor(embedding_matrix, dtype=torch.float32)
                n_vocab, emb_dim = emb_tensor.shape
                self.embedding = nn.Embedding.from_pretrained(
                    emb_tensor,
                    freeze=freeze_embeddings,
                    padding_idx=padding_idx,
                )
            else:
                if vocab_size is None or embedding_dim is None:
                    raise ValueError("Provide either embedding_matrix or both vocab_size and embedding_dim.")
                n_vocab, emb_dim = int(vocab_size), int(embedding_dim)
                self.embedding = nn.Embedding(n_vocab, emb_dim, padding_idx=padding_idx)

            self.padding_idx = int(padding_idx)
            self.spatial_dropout = SpatialDropout1D(dropout)
            self.lstm = nn.LSTM(
                input_size=emb_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                bidirectional=True,
                batch_first=True,
                dropout=float(dropout) if num_layers > 1 else 0.0,
            )
            pool_dim = hidden_size * 4  # concat(2H max_pool, 2H avg_pool)
            self.classifier = nn.Sequential(
                nn.Linear(pool_dim, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, 1),
            )

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            mask = input_ids != self.padding_idx  # (B, T)
            emb = self.embedding(input_ids)
            emb = self.spatial_dropout(emb)

            lengths_cpu = mask.long().sum(dim=1).clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                emb,
                lengths_cpu,
                batch_first=True,
                enforce_sorted=False,
            )
            packed_out, _ = self.lstm(packed)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out,
                batch_first=True,
                total_length=input_ids.size(1),
            )  # (B, T, 2H)

            mask_expanded = mask.unsqueeze(-1)
            has_tokens = mask.any(dim=1)

            # Mask-aware Global Average Pooling
            masked_sum = (lstm_out * mask_expanded.to(lstm_out.dtype)).sum(dim=1)
            lengths = mask.sum(dim=1, keepdim=True).clamp(min=1).to(lstm_out.dtype)
            avg_pool = masked_sum / lengths

            # Mask-aware Global Max Pooling (replace pads with dtype minimum)
            neg_inf = torch.finfo(lstm_out.dtype).min
            masked_for_max = lstm_out.masked_fill(~mask_expanded, neg_inf)
            max_pool = masked_for_max.max(dim=1).values
            if not bool(has_tokens.all()):
                max_pool = torch.where(has_tokens.unsqueeze(-1), max_pool, torch.zeros_like(max_pool))

            pooled = torch.cat([max_pool, avg_pool], dim=1)
            return self.classifier(pooled).squeeze(-1)

    return FastTextBiLSTM()


def compute_binary_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute standardized binary classification metrics and 2x2 confusion matrix."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp_prob = np.asarray(y_prob, dtype=np.float64)
    yp = (yp_prob >= threshold).astype(np.int64)

    n_classes = len(np.unique(yt))
    mcc = float(matthews_corrcoef(yt, yp)) if n_classes >= 2 else 0.0
    f1_pos = float(f1_score(yt, yp, pos_label=1, zero_division=0))
    f1_macro = float(f1_score(yt, yp, average="macro", zero_division=0))
    precision_pos = float(precision_score(yt, yp, pos_label=1, zero_division=0))
    recall_pos = float(recall_score(yt, yp, pos_label=1, zero_division=0))
    pr_auc = float(average_precision_score(yt, yp_prob)) if n_classes >= 2 else float(np.mean(yt))
    roc_auc = float(roc_auc_score(yt, yp_prob)) if n_classes >= 2 else 0.0
    cm = confusion_matrix(yt, yp, labels=[0, 1]).tolist()

    return {
        "mcc": mcc,
        "f1_pos": f1_pos,
        "f1_macro": f1_macro,
        "precision_pos": precision_pos,
        "recall_pos": recall_pos,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "confusion_matrix": [[int(x) for x in row] for row in cm],
    }


def summarize_fold_metrics(per_fold: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Aggregate mean and sample std (ddof=1) across folds for each scalar metric."""
    summary: dict[str, dict[str, float]] = {}
    for metric in METRIC_NAMES:
        vals = [float(f[metric]) for f in per_fold]
        mean_val = float(np.mean(vals)) if vals else 0.0
        std_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary[metric] = {"mean": mean_val, "std": std_val}
    return summary


def build_eval_payload(
    *,
    variant: str,
    seed: int,
    best_hyperparams: dict[str, Any],
    per_fold: list[dict[str, Any]],
    oof_df: pd.DataFrame,
    extra: dict[str, Any],
) -> dict[str, Any]:
    """Assemble eval_fasttext_bilstm_{variant}.json conforming to the Shared Interface Contract."""
    oof_overall = compute_binary_metrics(
        oof_df["y_true"].to_numpy(dtype=np.int64),
        oof_df["y_prob"].to_numpy(dtype=np.float64),
    )
    oof_overall["n_samples"] = int(len(oof_df))

    return {
        "model": "fasttext_bilstm",
        "variant": variant,
        "seed": int(seed),
        "best_hyperparams": dict(best_hyperparams),
        "per_fold": sorted(per_fold, key=lambda item: int(item["fold"])),
        "summary_mean_std": summarize_fold_metrics(per_fold),
        "oof_overall": oof_overall,
        "extra": dict(extra),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def save_oof_and_eval(
    *,
    output_dir: Path | str,
    variant: str,
    oof_df: pd.DataFrame,
    eval_payload: dict[str, Any],
) -> tuple[Path, Path]:
    """Persist OOF CSV and Eval JSON atomically under <output_dir>/metrics/."""
    out_root = Path(output_dir)
    metrics_dir = out_root / "metrics"
    oof_path = metrics_dir / f"oof_fasttext_bilstm_{variant}.csv"
    eval_path = metrics_dir / f"eval_fasttext_bilstm_{variant}.json"

    for col in OOF_COLUMNS:
        if col not in oof_df.columns:
            raise ValueError(f"OOF DataFrame missing required column {col!r}")

    ordered_oof = oof_df[OOF_COLUMNS].copy()
    ordered_oof["fold"] = ordered_oof["fold"].astype(int)
    ordered_oof["y_true"] = ordered_oof["y_true"].astype(int)
    ordered_oof["y_prob"] = ordered_oof["y_prob"].astype(float)
    ordered_oof["y_pred"] = ordered_oof["y_pred"].astype(int)

    _write_csv_atomic(oof_path, ordered_oof, columns=OOF_COLUMNS)
    _write_json_atomic(eval_path, eval_payload)
    return oof_path, eval_path


def build_hyperparam_candidates(
    *,
    vector_sizes: Sequence[int] = VECTOR_SIZE_CHOICES,
    grid: dict[str, list[Any]] | None = None,
    max_trials: int | None = None,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Build deterministic hyperparameter combinations from the FastText + Bi-LSTM grid."""
    active_grid = grid or HYPERPARAM_GRID
    keys = ["num_layers", "hidden_size", "dropout", "lr", "batch_size"]
    combos: list[dict[str, Any]] = []
    for vec_size in vector_sizes:
        for values in itertools.product(*(active_grid[k] for k in keys)):
            cfg = {"vector_size": int(vec_size)}
            for k, val in zip(keys, values):
                cfg[k] = val
            combos.append(cfg)

    if max_trials is not None and max_trials > 0 and len(combos) > max_trials:
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(combos)), max_trials))
        combos = [combos[i] for i in indices]
    return combos


def _evaluate_logits_loader(
    model: Any,
    loader: Any,
    criterion: Any,
    device: Any,
) -> tuple[float, np.ndarray]:
    import torch

    model.eval()
    total_loss = 0.0
    total_items = 0
    probs_chunks: list[np.ndarray] = []

    with torch.inference_mode():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            bs = int(batch_x.shape[0])
            total_loss += float(loss.item()) * bs
            total_items += bs
            probs = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
            probs_chunks.append(probs)

    avg_loss = float(total_loss / total_items) if total_items > 0 else 0.0
    all_probs = np.concatenate(probs_chunks, axis=0) if probs_chunks else np.empty((0,), dtype=np.float32)
    return avg_loss, all_probs


def _train_single_fold(
    *,
    train_tokens: Sequence[Sequence[str]],
    y_train: np.ndarray,
    val_tokens: Sequence[Sequence[str]],
    y_val: np.ndarray,
    ft_model: Any,
    hyperparams: dict[str, Any],
    max_len: int,
    max_epochs: int,
    patience: int,
    grad_clip: float,
    min_vocab_freq: int,
    seed: int,
    device_str: str | None = None,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    set_seed(seed)
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))

    vocab = build_vocab(train_tokens, min_freq=min_vocab_freq)
    x_train_np, _, train_enc_stats = encode_and_pad(train_tokens, vocab, max_len=max_len)
    x_val_np, _, val_enc_stats = encode_and_pad(val_tokens, vocab, max_len=max_len)
    val_oov = compute_oov_rate(val_tokens, vocab)

    vector_size = int(hyperparams["vector_size"])
    emb_matrix, emb_stats = build_embedding_matrix(vocab, ft_model, vector_size=vector_size, seed=seed)

    model = build_bilstm_model(
        embedding_matrix=emb_matrix,
        hidden_size=int(hyperparams["hidden_size"]),
        num_layers=int(hyperparams["num_layers"]),
        dropout=float(hyperparams["dropout"]),
        padding_idx=PAD_IDX,
        freeze_embeddings=False,
    ).to(device)

    pos_weight = compute_pos_weight(y_train)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(hyperparams["lr"]), weight_decay=1e-4)

    batch_size = max(1, int(hyperparams["batch_size"]))
    train_ds = TensorDataset(
        torch.tensor(x_train_np, dtype=torch.long),
        torch.tensor(y_train, dtype=torch.float32),
    )
    val_ds = TensorDataset(
        torch.tensor(x_val_np, dtype=torch.long),
        torch.tensor(y_val, dtype=torch.float32),
    )

    loader_gen = torch.Generator()
    loader_gen.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=loader_gen)
    val_loader = DataLoader(val_ds, batch_size=max(batch_size, 64), shuffle=False)

    best_score = (-float("inf"), -float("inf"))
    best_val_mcc = -float("inf")
    best_epoch = 1
    best_state_dict: dict[str, Any] | None = None
    best_val_probs = np.zeros((len(y_val),), dtype=np.float64)
    epochs_no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

        val_loss, val_probs = _evaluate_logits_loader(model, val_loader, criterion, device)
        val_preds = (val_probs >= 0.5).astype(np.int64)
        val_mcc = float(matthews_corrcoef(y_val, val_preds)) if len(np.unique(y_val)) >= 2 else 0.0
        score = (val_mcc, -val_loss)

        if score > best_score:
            improved_mcc = val_mcc > best_val_mcc + 1e-6 or best_state_dict is None
            best_score = score
            best_val_mcc = max(best_val_mcc, val_mcc)
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_probs = val_probs.astype(np.float64)
            if improved_mcc:
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            break

    assert best_state_dict is not None
    return {
        "vocab": vocab,
        "state_dict": best_state_dict,
        "val_probs": best_val_probs,
        "val_preds": (best_val_probs >= 0.5).astype(np.int64),
        "best_epoch": best_epoch,
        "best_val_mcc": float(best_val_mcc),
        "pos_weight": float(pos_weight),
        "oov_stats": val_oov,
        "train_enc_stats": train_enc_stats,
        "val_enc_stats": val_enc_stats,
        "embed_stats": emb_stats,
        "device": str(device),
    }


def _select_inner_tuning_indices(
    fold0_train_df: pd.DataFrame,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Create a group-stratified inner train/val split inside Fold 0 train for leak-free tuning."""
    n = len(fold0_train_df)
    if n < 10:
        return None
    y = fold0_train_df["gold_label"].to_numpy(dtype=np.int64)
    if len(np.unique(y)) < 2:
        return None
    groups = (
        fold0_train_df["normalized_group_key"].astype(str).to_numpy()
        if "normalized_group_key" in fold0_train_df.columns
        else np.arange(n).astype(str)
    )
    min_class_count = int(np.bincount(y).min())
    n_inner = min(5, min_class_count)
    if n_inner < 2 or len(np.unique(groups)) < n_inner:
        return None
    try:
        sgkf = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed)
        inner_train, inner_val = next(sgkf.split(np.zeros(n), y, groups))
        if len(np.unique(y[inner_train])) < 2 or len(np.unique(y[inner_val])) < 2:
            return None
        return inner_train, inner_val
    except Exception:
        return None


def load_bilstm_checkpoint(
    checkpoint_path: Path | str,
    vocab_path: Path | str | None = None,
    device: str | None = None,
) -> tuple[Any, dict[str, int], dict[str, Any]]:
    """Load saved FastText-BiLSTM checkpoint + vocab JSON for inference/benchmarking."""
    import torch

    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(ckpt_file, map_location=target_device, weights_only=False)

    if vocab_path is not None:
        vocab = load_vocab_json(vocab_path)
    elif "vocab" in ckpt:
        vocab = {str(k): int(v) for k, v in ckpt["vocab"].items()}
    else:
        raise ValueError("Neither vocab_path provided nor 'vocab' key present in checkpoint.")

    cfg = ckpt["model_config"]
    model = build_bilstm_model(
        embedding_matrix=None,
        vocab_size=int(cfg["vocab_size"]),
        embedding_dim=int(cfg["embedding_dim"]),
        hidden_size=int(cfg["hidden_size"]),
        num_layers=int(cfg["num_layers"]),
        dropout=float(cfg["dropout"]),
        padding_idx=int(cfg.get("padding_idx", PAD_IDX)),
        freeze_embeddings=False,
    ).to(target_device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, vocab, ckpt


def predict_bilstm_probs(
    model: Any,
    texts: Sequence[str],
    vocab: dict[str, int],
    *,
    variant: str = "normalized",
    max_len: int = MAX_LEN,
    batch_size: int = 32,
    device: str | None = None,
    already_normalized: bool = False,
) -> np.ndarray:
    """Predict positive class probabilities on texts using a loaded FastTextBiLSTM model."""
    import torch

    target_device = torch.device(device or next(model.parameters()).device)
    normed = list(texts) if already_normalized else normalize_texts(texts, variant=variant)
    tokenized = [tokenize_text(t) for t in normed]
    input_ids_np, _, _ = encode_and_pad(tokenized, vocab, max_len=max_len)

    model.eval()
    probs_out: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(input_ids_np), max(1, batch_size)):
            batch_ids = torch.tensor(
                input_ids_np[start : start + batch_size],
                dtype=torch.long,
                device=target_device,
            )
            logits = model(batch_ids)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            probs_out.append(probs.reshape(-1))
    return np.concatenate(probs_out, axis=0) if probs_out else np.empty((0,), dtype=np.float64)


def run_variant_pipeline(
    *,
    variant: str,
    input_csv: Path | str | None = None,
    splits_csv: Path | str = DEFAULT_SPLITS_CSV,
    gold_csv: Path | str = DEFAULT_GOLD_CSV,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    smoke_test: bool = False,
    tune: bool = False,
    vector_size: int | None = None,
    max_epochs: int | None = None,
    patience: int | None = None,
    fasttext_epochs: int | None = None,
    max_len: int = MAX_LEN,
    grad_clip: float = 1.0,
    seed: int = SEED,
    max_tune_trials: int | None = None,
) -> dict[str, Any]:
    """Execute end-to-end unsupervised FastText + 5-fold Bi-LSTM training for one variant."""
    if variant not in VALID_VARIANTS:
        raise ValueError(f"Unsupported variant {variant!r}. Expected one of {VALID_VARIANTS}.")

    set_seed(seed)
    out_root = Path(output_dir)
    models_dir = out_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    corpus_limit = 300 if smoke_test else None
    corpus_df, corpus_stats = load_unsupervised_corpus(
        input_csv=input_csv,
        limit=corpus_limit,
        return_stats=True,
    )
    corpus_norm_texts = normalize_texts(corpus_df["raw_text"].tolist(), variant=variant)
    corpus_tokens = [tokenize_text(t) for t in corpus_norm_texts]
    non_empty_corpus_tokens = [toks for toks in corpus_tokens if toks]

    cv_df = load_cv_dataset(splits_csv=splits_csv, gold_csv=gold_csv)
    cv_norm_texts = normalize_texts(cv_df["raw_text"].tolist(), variant=variant)
    cv_tokens = [tokenize_text(t) for t in cv_norm_texts]

    resolved_epochs = max_epochs if max_epochs is not None else (3 if smoke_test else 25)
    resolved_patience = patience if patience is not None else (2 if smoke_test else 5)
    resolved_ft_epochs = fasttext_epochs if fasttext_epochs is not None else (2 if smoke_test else 10)
    ft_min_count = 1 if smoke_test else 2
    min_vocab_freq = 1

    base_hp = copy.deepcopy(SMOKE_HYPERPARAMS if smoke_test else DEFAULT_HYPERPARAMS)
    if vector_size is not None:
        base_hp["vector_size"] = int(vector_size)

    ft_cache: dict[int, Any] = {}

    def _get_or_train_ft(vec_size: int, save_to_disk: bool = False) -> Any:
        save_path = (models_dir / f"fasttext_{variant}.model") if save_to_disk else None
        if vec_size not in ft_cache:
            ft_cache[vec_size] = train_custom_fasttext(
                non_empty_corpus_tokens,
                vector_size=vec_size,
                window=5,
                min_n=3,
                max_n=5,
                sg=1,
                epochs=resolved_ft_epochs,
                min_count=ft_min_count,
                workers=1,
                seed=seed,
                save_path=save_path,
            )
        elif save_path is not None:
            ft_cache[vec_size].save(str(save_path))
        return ft_cache[vec_size]

    folds = sorted(int(f) for f in cv_df["fold"].unique().tolist())

    # Optional leak-free hyperparameter search
    if tune:
        if smoke_test:
            smoke_grid = {
                "num_layers": [1],
                "hidden_size": [16, 32],
                "dropout": [0.2],
                "lr": [1e-3],
                "batch_size": [8],
            }
            candidates = build_hyperparam_candidates(
                vector_sizes=[int(base_hp["vector_size"])],
                grid=smoke_grid,
                max_trials=max_tune_trials,
                seed=seed,
            )
        else:
            vec_choices = [int(vector_size)] if vector_size is not None else list(VECTOR_SIZE_CHOICES)
            candidates = build_hyperparam_candidates(
                vector_sizes=vec_choices,
                grid=HYPERPARAM_GRID,
                max_trials=max_tune_trials,
                seed=seed,
            )

        first_fold = folds[0]
        f0_train_mask = (cv_df["fold"] != first_fold).to_numpy()
        f0_train_df = cv_df.loc[f0_train_mask].reset_index(drop=True)
        inner_split = _select_inner_tuning_indices(f0_train_df, seed=seed)

        if inner_split is not None:
            in_tr_idx, in_val_idx = inner_split
            f0_train_global_idx = np.flatnonzero(f0_train_mask)
            tune_tr_idx = f0_train_global_idx[in_tr_idx]
            tune_val_idx = f0_train_global_idx[in_val_idx]
        else:
            tune_tr_idx = np.flatnonzero(f0_train_mask)
            tune_val_idx = np.flatnonzero((cv_df["fold"] == first_fold).to_numpy())

        tune_tr_tokens = [cv_tokens[i] for i in tune_tr_idx]
        tune_val_tokens = [cv_tokens[i] for i in tune_val_idx]
        tune_y_tr = cv_df["gold_label"].to_numpy(dtype=np.int64)[tune_tr_idx]
        tune_y_val = cv_df["gold_label"].to_numpy(dtype=np.int64)[tune_val_idx]

        best_tune_mcc = -float("inf")
        best_hp = copy.deepcopy(candidates[0])
        for cand_idx, cand in enumerate(candidates):
            ft_cand = _get_or_train_ft(int(cand["vector_size"]), save_to_disk=False)
            res = _train_single_fold(
                train_tokens=tune_tr_tokens,
                y_train=tune_y_tr,
                val_tokens=tune_val_tokens,
                y_val=tune_y_val,
                ft_model=ft_cand,
                hyperparams=cand,
                max_len=max_len,
                max_epochs=min(resolved_epochs, 15) if not smoke_test else resolved_epochs,
                patience=resolved_patience,
                grad_clip=grad_clip,
                min_vocab_freq=min_vocab_freq,
                seed=seed + cand_idx,
            )
            if res["best_val_mcc"] > best_tune_mcc:
                best_tune_mcc = res["best_val_mcc"]
                best_hp = copy.deepcopy(cand)
    else:
        best_hp = copy.deepcopy(base_hp)

    final_vec_size = int(best_hp["vector_size"])
    ft_model_path = models_dir / f"fasttext_{variant}.model"
    ft_model = _get_or_train_ft(final_vec_size, save_to_disk=True)

    per_fold_results: list[dict[str, Any]] = []
    oof_chunks: list[pd.DataFrame] = []
    best_fold_id = folds[0]
    best_fold_mcc = -float("inf")
    best_fold_bundle: dict[str, Any] | None = None
    fold_oov_rates: list[float] = []
    fold_vocab_sizes: list[int] = []
    fold_ft_oov_rates: list[float] = []

    for fold in folds:
        val_mask = (cv_df["fold"] == fold).to_numpy()
        train_mask = ~val_mask

        train_idx = np.flatnonzero(train_mask)
        val_idx = np.flatnonzero(val_mask)
        train_tokens = [cv_tokens[i] for i in train_idx]
        val_tokens = [cv_tokens[i] for i in val_idx]
        y_train = cv_df["gold_label"].to_numpy(dtype=np.int64)[train_idx]
        y_val = cv_df["gold_label"].to_numpy(dtype=np.int64)[val_idx]

        fold_res = _train_single_fold(
            train_tokens=train_tokens,
            y_train=y_train,
            val_tokens=val_tokens,
            y_val=y_val,
            ft_model=ft_model,
            hyperparams=best_hp,
            max_len=max_len,
            max_epochs=resolved_epochs,
            patience=resolved_patience,
            grad_clip=grad_clip,
            min_vocab_freq=min_vocab_freq,
            seed=seed + fold,
        )

        val_probs = fold_res["val_probs"]
        val_preds = fold_res["val_preds"]
        fold_metrics = compute_binary_metrics(y_val, val_probs, threshold=0.5)
        fold_metrics["fold"] = int(fold)
        fold_metrics["best_epoch"] = int(fold_res["best_epoch"])
        fold_metrics["pos_weight"] = float(fold_res["pos_weight"])
        fold_metrics["vocab_size"] = int(len(fold_res["vocab"]))
        fold_metrics["oov_rate"] = float(fold_res["oov_stats"]["oov_rate"])
        per_fold_results.append(fold_metrics)

        fold_oov_rates.append(float(fold_res["oov_stats"]["oov_rate"]))
        fold_vocab_sizes.append(int(len(fold_res["vocab"])))

        ft_key_to_idx = getattr(ft_model.wv, "key_to_index", {})
        ft_oov = compute_oov_rate(val_tokens, ft_key_to_idx)
        fold_ft_oov_rates.append(float(ft_oov["oov_rate"]))

        fold_oof = pd.DataFrame(
            {
                "comment_id": cv_df.loc[val_mask, "comment_id"].tolist(),
                "fold": int(fold),
                "y_true": y_val.astype(int),
                "y_prob": val_probs.astype(float),
                "y_pred": val_preds.astype(int),
                "domain_category": cv_df.loc[val_mask, "domain_category"].tolist(),
                "sampling_bucket": cv_df.loc[val_mask, "sampling_bucket"].tolist(),
            }
        )
        oof_chunks.append(fold_oof)

        if fold_metrics["mcc"] > best_fold_mcc or best_fold_bundle is None:
            best_fold_mcc = float(fold_metrics["mcc"])
            best_fold_id = int(fold)
            best_fold_bundle = fold_res

    assert best_fold_bundle is not None
    oof_df = pd.concat(oof_chunks, ignore_index=True)

    # Save best fold checkpoint + vocab JSON
    import torch

    ckpt_path = models_dir / f"fasttext_bilstm_{variant}.pt"
    vocab_path = models_dir / f"fasttext_bilstm_{variant}_vocab.json"
    best_vocab = best_fold_bundle["vocab"]
    save_vocab_json(
        vocab_path,
        best_vocab,
        max_len=max_len,
        variant=variant,
        extra={"best_fold": best_fold_id},
    )
    torch.save(
        {
            "model_state_dict": best_fold_bundle["state_dict"],
            "vocab": best_vocab,
            "model_config": {
                "vocab_size": len(best_vocab),
                "embedding_dim": final_vec_size,
                "hidden_size": int(best_hp["hidden_size"]),
                "num_layers": int(best_hp["num_layers"]),
                "dropout": float(best_hp["dropout"]),
                "max_len": int(max_len),
                "padding_idx": PAD_IDX,
                "bidirectional": True,
            },
            "variant": variant,
            "best_fold": best_fold_id,
            "best_fold_val_mcc": best_fold_mcc,
            "best_hyperparams": best_hp,
            "threshold": 0.5,
            "seed": int(seed),
        },
        ckpt_path,
    )

    extra = {
        "vocab_size": int(len(best_vocab)),
        "mean_vocab_size": float(np.mean(fold_vocab_sizes)) if fold_vocab_sizes else 0.0,
        "vector_size": final_vec_size,
        "oov_rate": float(np.mean(fold_oov_rates)) if fold_oov_rates else 0.0,
        "fasttext_vocab_oov_rate": float(np.mean(fold_ft_oov_rates)) if fold_ft_oov_rates else 0.0,
        "fasttext_vocab_size": int(len(getattr(ft_model.wv, "key_to_index", {}))),
        "unsupervised_corpus_rows": int(corpus_stats["returned_rows"]),
        "unsupervised_corpus_kept_rows": int(corpus_stats["kept_rows"]),
        "unsupervised_corpus_dropped_empty": int(corpus_stats["dropped_empty_rows"]),
        "max_len": int(max_len),
        "max_epochs": int(resolved_epochs),
        "patience": int(resolved_patience),
        "grad_clip": float(grad_clip),
        "best_fold": int(best_fold_id),
        "device": best_fold_bundle["device"],
        "smoke_test": bool(smoke_test),
        "tuned": bool(tune),
        "checkpoint_path": str(ckpt_path),
        "vocab_path": str(vocab_path),
        "fasttext_model_path": str(ft_model_path),
    }

    eval_payload = build_eval_payload(
        variant=variant,
        seed=seed,
        best_hyperparams={**best_hp, "max_len": max_len, "grad_clip": grad_clip},
        per_fold=per_fold_results,
        oof_df=oof_df,
        extra=extra,
    )
    oof_path, eval_path = save_oof_and_eval(
        output_dir=out_root,
        variant=variant,
        oof_df=oof_df,
        eval_payload=eval_payload,
    )

    return {
        "variant": variant,
        "oof_path": str(oof_path),
        "eval_path": str(eval_path),
        "checkpoint_path": str(ckpt_path),
        "vocab_path": str(vocab_path),
        "fasttext_model_path": str(ft_model_path),
        "eval_payload": eval_payload,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train unsupervised Custom FastText + Bi-LSTM (from scratch) on Raw vs 4-Layer Normalized comments."
    )
    parser.add_argument(
        "--variant",
        choices=["raw", "normalized", "both"],
        default="both",
        help="Input text representation variant (default: both).",
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Optional override CSV for unsupervised FastText corpus (default: combines v1 + v2_extra).",
    )
    parser.add_argument(
        "--splits-csv",
        type=Path,
        default=DEFAULT_SPLITS_CSV,
        help="Path to CV splits CSV (default: data/processed/cv_splits_seed42.csv).",
    )
    parser.add_argument(
        "--gold-csv",
        type=Path,
        default=DEFAULT_GOLD_CSV,
        help="Path to gold standard labeled CSV (default: data/processed/gold_standard_labeled.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Base output directory for metrics/ and models/ (default: outputs/, or outputs/_smoke_test when --smoke-test).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run fast tiny smoke test without overwriting production outputs/.",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run structured hyperparameter search over HYPERPARAM_GRID.",
    )
    parser.add_argument(
        "--vector-size",
        type=int,
        choices=list(VECTOR_SIZE_CHOICES),
        default=None,
        help="FastText embedding dimension (100 or 200; default: 200).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Max training epochs per fold (default: 25, or 3 for --smoke-test).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="Early stopping patience on Validation MCC (default: 5, or 2 for --smoke-test).",
    )
    parser.add_argument(
        "--fasttext-epochs",
        type=int,
        default=None,
        help="Unsupervised FastText epochs (default: 10, or 2 for --smoke-test).",
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=MAX_LEN,
        help="Maximum sequence length for Bi-LSTM padding/truncation (default: 96).",
    )
    parser.add_argument(
        "--max-tune-trials",
        type=int,
        default=None,
        help="Optional cap on hyperparameter tuning trials (sampled deterministically with --seed).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Global random seed (default: 42).",
    )
    return parser


def resolve_output_dir(output_dir: Path | None, smoke_test: bool) -> Path:
    """Resolve safe output directory so --smoke-test never clobbers production outputs/."""
    if output_dir is not None:
        return Path(output_dir)
    if smoke_test:
        return DEFAULT_SMOKE_OUTPUT_DIR
    return DEFAULT_OUTPUT_DIR


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    resolved_output_dir = resolve_output_dir(args.output_dir, args.smoke_test)

    variants = list(VALID_VARIANTS) if args.variant == "both" else [args.variant]
    for variant in variants:
        result = run_variant_pipeline(
            variant=variant,
            input_csv=args.input_csv,
            splits_csv=args.splits_csv,
            gold_csv=args.gold_csv,
            output_dir=resolved_output_dir,
            smoke_test=args.smoke_test,
            tune=args.tune,
            vector_size=args.vector_size,
            max_epochs=args.epochs,
            patience=args.patience,
            fasttext_epochs=args.fasttext_epochs,
            max_len=args.max_len,
            seed=args.seed,
            max_tune_trials=args.max_tune_trials,
        )
        oof_mcc = result["eval_payload"]["oof_overall"]["mcc"]
        mean_mcc = result["eval_payload"]["summary_mean_std"]["mcc"]["mean"]
        print(
            f"[fasttext_bilstm:{variant}] mean_fold_mcc={mean_mcc:.4f} "
            f"oof_mcc={oof_mcc:.4f} -> {result['eval_path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
