import argparse
import importlib.util
import json
import math
import os
import platform
import random
import sys
import threading
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


SEED = 42
MODELS = ("tfidf_svm", "tfidf_mlp", "fasttext_bilstm", "indobert")
VARIANTS = ("raw", "normalized")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NORM_PIPELINE_PATH = PROJECT_ROOT / "src" / "02_normalization_pipeline.py"
DEFAULT_GOLD_CSV = PROJECT_ROOT / "data" / "processed" / "gold_standard_labeled.csv"
DEFAULT_EXTERNAL_CSV = PROJECT_ROOT / "data" / "processed" / "external_test_set.csv"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_SMOKE_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "smoke_test_09"

_NORM_MODULE_CACHE: tuple[int, Any] | None = None


def set_global_seed(seed: int = SEED) -> None:
    """Lock Python, NumPy, and (if installed) PyTorch RNG seeds."""
    random.seed(seed)
    np.random.seed(seed)
    if importlib.util.find_spec("torch") is not None:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _load_normalization_module() -> Any:
    """Dynamically load src/02_normalization_pipeline.py via importlib."""
    global _NORM_MODULE_CACHE
    if not NORM_PIPELINE_PATH.exists():
        raise FileNotFoundError(f"Normalization pipeline not found: {NORM_PIPELINE_PATH}")
    mtime_ns = NORM_PIPELINE_PATH.stat().st_mtime_ns
    if _NORM_MODULE_CACHE is not None and _NORM_MODULE_CACHE[0] == mtime_ns:
        return _NORM_MODULE_CACHE[1]
    spec = importlib.util.spec_from_file_location("normalization_pipeline_02", NORM_PIPELINE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec from {NORM_PIPELINE_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _NORM_MODULE_CACHE = (mtime_ns, mod)
    return mod


def get_normalizers() -> tuple[Callable[[str], str], Callable[..., Any]]:
    """Return (normalize_raw_minimal, normalize_4layer) loaded via importlib."""
    mod = _load_normalization_module()
    return mod.normalize_raw_minimal, mod.normalize_4layer


def get_text_preprocessor(model_name: str, variant: str) -> tuple[Callable[[str], str], str]:
    """Return (normalizer_callable, description) matching the model family and variant."""
    normalize_raw_minimal, normalize_4layer = get_normalizers()
    if variant == "raw":
        return (lambda text: str(normalize_raw_minimal(text))), "normalize_raw_minimal"
    profile = "lexical" if model_name in {"tfidf_svm", "tfidf_mlp"} else "neural"
    return (
        lambda text: str(normalize_4layer(text, profile=profile, return_meta=False))
    ), f"normalize_4layer(profile={profile})"


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy/Path/NaN values into strict JSON-serializable values."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(v) for v in obj.tolist()]
    return obj


def write_json_atomic(path: Path | str, payload: Any) -> Path:
    """Atomically write strict JSON with UTF-8 encoding and fsync."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(target.name + ".tmp")
    clean_payload = _to_json_safe(payload)
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(clean_payload, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, target)
    return target


def _dir_or_files_size_mb(paths: list[Path]) -> float:
    """Compute total disk size in MiB across existing files or directories."""
    total_bytes = 0
    seen: set[Path] = set()
    for path in paths:
        if not path.exists():
            continue
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            total_bytes += resolved.stat().st_size
        elif resolved.is_dir():
            for child in resolved.rglob("*"):
                if child.is_file():
                    total_bytes += child.stat().st_size
    return round(total_bytes / (1024 * 1024), 6)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _load_optional_sibling_module(filename: str) -> Any | None:
    path = PROJECT_ROOT / "src" / filename
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location(f"sibling_{path.stem}", path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _predict_with_sklearn_obj(estimator: Any, X: Any) -> np.ndarray:
    """Return positive-class probability scores from an sklearn Pipeline or classifier."""
    if hasattr(estimator, "predict_proba"):
        probs = np.asarray(estimator.predict_proba(X), dtype=float)
        if probs.ndim == 2 and probs.shape[1] >= 2:
            return probs[:, 1]
        return probs.ravel()
    if hasattr(estimator, "decision_function"):
        scores = np.asarray(estimator.decision_function(X), dtype=float).ravel()
        return _sigmoid(scores)
    return np.asarray(estimator.predict(X), dtype=float).ravel()


def _build_torch_mlp_from_state_dict(torch_mod: Any, state_dict: dict[str, Any], cfg: dict[str, Any]) -> Any:
    """Reconstruct a PyTorch 2-hidden-layer TF-IDF MLP matching saved state_dict keys."""
    nn = torch_mod.nn

    # Support either Sequential ('net.0.weight', ...) or named layers ('fc1.weight', ...)
    weight_keys = [k for k in state_dict.keys() if k.endswith(".weight") and state_dict[k].ndim == 2]
    if not weight_keys:
        raise ValueError(f"Could not infer MLP architecture from state_dict keys: {list(state_dict.keys())}")

    dims = [(int(state_dict[k].shape[1]), int(state_dict[k].shape[0])) for k in weight_keys]
    dropout_p = float(cfg.get("dropout", 0.3))

    if all(k.startswith("net.") for k in weight_keys):
        layers: list[Any] = []
        for idx, (in_d, out_d) in enumerate(dims):
            layers.append(nn.Linear(in_d, out_d))
            if idx < len(dims) - 1:
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout_p))

        class _SeqMLP(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.net = nn.Sequential(*layers)

            def forward(self, x: Any) -> Any:
                return self.net(x)

        model = _SeqMLP()
    else:
        layers = []
        for idx, (in_d, out_d) in enumerate(dims):
            layers.append(nn.Linear(in_d, out_d))
            if idx < len(dims) - 1:
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout_p))
        seq = nn.Sequential(*layers)

        # Map original layer keys cleanly if named sequentially
        remap: dict[str, Any] = {}
        seq_linear_indices = [i for i, m in enumerate(seq) if isinstance(m, nn.Linear)]
        for seq_idx, orig_wk in enumerate(weight_keys):
            prefix = orig_wk[: -len(".weight")]
            remap[f"{seq_linear_indices[seq_idx]}.weight"] = state_dict[orig_wk]
            bias_k = f"{prefix}.bias"
            if bias_k in state_dict:
                remap[f"{seq_linear_indices[seq_idx]}.bias"] = state_dict[bias_k]
        seq.load_state_dict(remap)
        return seq

    model.load_state_dict(state_dict)
    return model


def _build_torch_bilstm_from_checkpoint(torch_mod: Any, ckpt: dict[str, Any]) -> tuple[Any, dict[str, int], int]:
    """Reconstruct BiLSTMClassifier from checkpoint dict without requiring training code."""
    nn = torch_mod.nn
    state_dict = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
    cfg = ckpt.get("config") or ckpt.get("hyperparams") or {}
    vocab = ckpt.get("vocab") or ckpt.get("word2idx") or {}
    max_len = int(cfg.get("max_len", ckpt.get("max_len", 96)))

    emb_w = state_dict["embedding.weight"]
    vocab_size, embed_dim = int(emb_w.shape[0]), int(emb_w.shape[1])

    lstm_ih = state_dict["lstm.weight_ih_l0"]
    hidden_size = int(lstm_ih.shape[0] // 4)
    num_layers = sum(1 for k in state_dict if k.startswith("lstm.weight_ih_l") and "_reverse" not in k)
    num_layers = max(1, num_layers)
    dropout_p = float(cfg.get("dropout", 0.3))

    # Infer classifier head dimensions
    fc_keys = [k for k in state_dict if (k.startswith("fc") or k.startswith("classifier")) and k.endswith(".weight")]
    fc_hidden = int(state_dict[fc_keys[0]].shape[0]) if len(fc_keys) >= 2 else hidden_size

    class _FallbackBiLSTM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.spatial_dropout = nn.Dropout2d(dropout_p)
            self.lstm = nn.LSTM(
                embed_dim,
                hidden_size,
                num_layers=num_layers,
                bidirectional=True,
                batch_first=True,
                dropout=dropout_p if num_layers > 1 else 0.0,
            )
            in_head = hidden_size * 4
            if len(fc_keys) >= 2:
                self.classifier = nn.Sequential(
                    nn.Linear(in_head, fc_hidden),
                    nn.ReLU(),
                    nn.Dropout(dropout_p),
                    nn.Linear(fc_hidden, 1),
                )
            else:
                self.classifier = nn.Linear(in_head, 1)

        def forward(self, input_ids: Any) -> Any:
            mask = (input_ids != 0).unsqueeze(-1)
            emb = self.embedding(input_ids)
            out, _ = self.lstm(emb)
            mask_f = mask.float()
            lengths = mask_f.sum(dim=1).clamp(min=1.0)
            avg_pool = (out * mask_f).sum(dim=1) / lengths
            out_masked = out.masked_fill(~mask, -1e9)
            max_pool = out_masked.max(dim=1).values
            feat = torch_mod.cat([max_pool, avg_pool], dim=1)
            return self.classifier(feat).squeeze(-1)

    model = _FallbackBiLSTM()
    # Map common sibling key names (`fc1/fc2` or `head.*` -> `classifier.*`)
    remapped = dict(state_dict)
    if "classifier.0.weight" not in remapped and len(fc_keys) >= 2:
        k0 = fc_keys[0][: -len(".weight")]
        k1 = fc_keys[1][: -len(".weight")]
        for suffix in (".weight", ".bias"):
            if f"{k0}{suffix}" in remapped:
                remapped[f"classifier.0{suffix}"] = remapped.pop(f"{k0}{suffix}")
            if f"{k1}{suffix}" in remapped:
                remapped[f"classifier.3{suffix}"] = remapped.pop(f"{k1}{suffix}")
    model.load_state_dict(remapped, strict=False)
    return model, vocab, max_len


class LoadedModelHandle:
    """Uniform prediction wrapper for benchmarked and evaluated models."""

    def __init__(
        self,
        model_name: str,
        variant: str,
        predict_fn: Callable[[list[str]], np.ndarray],
        artifact_paths: list[Path],
        uses_torch: bool = False,
        cuda_active: bool = False,
        torch_mod: Any = None,
        threshold: float = 0.5,
        backend_info: str = "",
    ) -> None:
        self.model_name = model_name
        self.variant = variant
        self.predict_fn = predict_fn
        self.artifact_paths = artifact_paths
        self.uses_torch = uses_torch
        self.cuda_active = cuda_active
        self.torch_mod = torch_mod
        self.threshold = float(threshold)
        self.backend_info = backend_info

    @property
    def disk_size_mb(self) -> float:
        return _dir_or_files_size_mb(self.artifact_paths)

    def sync_device(self) -> None:
        if self.cuda_active and self.torch_mod is not None:
            self.torch_mod.cuda.synchronize()

    def predict_probs(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.array([], dtype=float)
        if self.uses_torch and self.torch_mod is not None:
            with self.torch_mod.inference_mode():
                return np.asarray(self.predict_fn(texts), dtype=float).ravel()
        return np.asarray(self.predict_fn(texts), dtype=float).ravel()


def load_saved_model(
    model_name: str,
    variant: str,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
) -> LoadedModelHandle:
    """Load a saved model artifact for inference without retraining."""
    if model_name not in MODELS:
        raise ValueError(f"Unsupported model {model_name!r}. Expected one of {MODELS}.")
    if variant not in VARIANTS:
        raise ValueError(f"Unsupported variant {variant!r}. Expected one of {VARIANTS}.")

    m_dir = Path(models_dir)

    if model_name == "tfidf_svm":
        art_path = m_dir / f"tfidf_svm_{variant}.joblib"
        if not art_path.exists():
            raise FileNotFoundError(f"Model artifact not found: {art_path}")
        bundle = joblib.load(art_path)
        threshold = 0.5
        if isinstance(bundle, dict):
            threshold = float(bundle.get("threshold", 0.5))
            if "pipeline" in bundle:
                pipe = bundle["pipeline"]
                predict_fn = lambda texts: _predict_with_sklearn_obj(pipe, texts)
            else:
                vec = bundle["vectorizer"]
                clf = bundle.get("classifier") or bundle.get("model")
                predict_fn = lambda texts: _predict_with_sklearn_obj(clf, vec.transform(texts))
        else:
            predict_fn = lambda texts: _predict_with_sklearn_obj(bundle, texts)

        return LoadedModelHandle(
            model_name=model_name,
            variant=variant,
            predict_fn=predict_fn,
            artifact_paths=[art_path],
            uses_torch=False,
            cuda_active=False,
            threshold=threshold,
            backend_info="sklearn_joblib",
        )

    if model_name == "tfidf_mlp":
        pt_path = m_dir / f"tfidf_mlp_{variant}.pt"
        joblib_path = m_dir / f"tfidf_mlp_{variant}.joblib"
        vec_path = m_dir / f"tfidf_mlp_{variant}_vectorizer.joblib"

        if joblib_path.exists() and not pt_path.exists():
            bundle = joblib.load(joblib_path)
            threshold = 0.5
            if isinstance(bundle, dict):
                threshold = float(bundle.get("threshold", 0.5))
                if "pipeline" in bundle:
                    pipe = bundle["pipeline"]
                    predict_fn = lambda texts: _predict_with_sklearn_obj(pipe, texts)
                else:
                    vec = bundle["vectorizer"]
                    clf = bundle.get("classifier") or bundle.get("model")
                    predict_fn = lambda texts: _predict_with_sklearn_obj(clf, vec.transform(texts))
            else:
                predict_fn = lambda texts: _predict_with_sklearn_obj(bundle, texts)
            return LoadedModelHandle(
                model_name=model_name,
                variant=variant,
                predict_fn=predict_fn,
                artifact_paths=[joblib_path],
                uses_torch=False,
                cuda_active=False,
                threshold=threshold,
                backend_info="sklearn_mlp_joblib",
            )

        if not pt_path.exists():
            raise FileNotFoundError(f"Model artifact not found: {pt_path} or {joblib_path}")

        try:
            import torch
        except ImportError as exc:
            raise ImportError("torch is required to load PyTorch tfidf_mlp checkpoint.") from exc

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(pt_path, map_location=device, weights_only=False)
        threshold = float(ckpt.get("threshold", 0.5)) if isinstance(ckpt, dict) else 0.5

        vectorizer = None
        if isinstance(ckpt, dict) and ckpt.get("vectorizer") is not None:
            vectorizer = ckpt["vectorizer"]
        elif vec_path.exists():
            vectorizer = joblib.load(vec_path)
        elif joblib_path.exists():
            jb = joblib.load(joblib_path)
            vectorizer = jb["vectorizer"] if isinstance(jb, dict) else jb

        if vectorizer is None:
            raise FileNotFoundError(
                f"Vectorizer not found inside {pt_path} or alongside at {vec_path}."
            )

        # Prefer sibling loader if available, else reconstruct from state_dict
        sibling_05 = _load_optional_sibling_module("05_train_tfidf_models.py")
        if sibling_05 is not None and hasattr(sibling_05, "load_tfidf_model") and hasattr(sibling_05, "predict_tfidf_model"):
            bundle_05 = sibling_05.load_tfidf_model(pt_path)
            device = bundle_05["device"]
            artifacts = [p for p in (pt_path, Path(bundle_05["vectorizer_path"]), joblib_path) if p.exists()]
            return LoadedModelHandle(
                model_name=model_name,
                variant=variant,
                predict_fn=lambda texts: sibling_05.predict_tfidf_model(bundle_05, texts)[0],
                artifact_paths=artifacts,
                uses_torch=True,
                cuda_active=(device.type == "cuda"),
                torch_mod=torch,
                threshold=threshold,
                backend_info=f"pytorch_mlp_{device.type}",
            )

        model_obj = None
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model_obj = _build_torch_mlp_from_state_dict(
                torch, ckpt["model_state_dict"], ckpt.get("config") or ckpt
            )
        elif isinstance(ckpt, dict) and "state_dict" in ckpt:
            model_obj = _build_torch_mlp_from_state_dict(
                torch, ckpt["state_dict"], ckpt.get("config") or ckpt
            )
        else:
            model_obj = ckpt

        model_obj.to(device)
        model_obj.eval()

        def _predict_pt_mlp(texts: list[str]) -> np.ndarray:
            X = vectorizer.transform(texts)
            X_arr = X.toarray().astype(np.float32)
            tensor_x = torch.from_numpy(X_arr).to(device)
            logits = model_obj(tensor_x).squeeze(-1)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            return np.atleast_1d(probs)

        artifacts = [p for p in (pt_path, vec_path, joblib_path) if p.exists()]
        return LoadedModelHandle(
            model_name=model_name,
            variant=variant,
            predict_fn=_predict_pt_mlp,
            artifact_paths=artifacts,
            uses_torch=True,
            cuda_active=(device.type == "cuda"),
            torch_mod=torch,
            threshold=threshold,
            backend_info=f"pytorch_mlp_{device.type}",
        )

    if model_name == "fasttext_bilstm":
        pt_path = m_dir / f"fasttext_bilstm_{variant}.pt"
        vocab_path = m_dir / f"fasttext_bilstm_{variant}_vocab.json"
        ft_path = m_dir / f"fasttext_{variant}.model"
        if not pt_path.exists():
            raise FileNotFoundError(f"Model artifact not found: {pt_path}")

        try:
            import torch
        except ImportError as exc:
            raise ImportError("torch is required to load fasttext_bilstm checkpoint.") from exc

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(pt_path, map_location=device, weights_only=False)
        threshold = float(ckpt.get("threshold", 0.5)) if isinstance(ckpt, dict) else 0.5

        sibling_06 = _load_optional_sibling_module("06_train_fasttext_bilstm.py")
        if sibling_06 is not None and hasattr(sibling_06, "load_bilstm_checkpoint"):
            model_obj, vocab, loaded_ckpt = sibling_06.load_bilstm_checkpoint(
                pt_path,
                vocab_path if vocab_path.exists() else None,
                device=str(device),
            )
            cfg_06 = loaded_ckpt.get("model_config") or loaded_ckpt.get("config") or {}
            max_len = int(cfg_06.get("max_len", loaded_ckpt.get("max_len", 96)))
            threshold = float(loaded_ckpt.get("threshold", threshold))
        else:
            if vocab_path.exists() and isinstance(ckpt, dict) and "vocab" not in ckpt and "word2idx" not in ckpt:
                raw_vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
                ckpt["vocab"] = raw_vocab["token_to_idx"] if "token_to_idx" in raw_vocab else raw_vocab
            model_obj, vocab, max_len = _build_torch_bilstm_from_checkpoint(torch, ckpt)

        model_obj.to(device)
        model_obj.eval()
        unk_idx = int(vocab.get("<unk>", vocab.get("<UNK>", 1)))

        def _predict_bilstm(texts: list[str]) -> np.ndarray:
            batch_ids = np.zeros((len(texts), max_len), dtype=np.int64)
            for row_i, txt in enumerate(texts):
                toks = str(txt).split()[:max_len]
                for col_j, tok in enumerate(toks):
                    batch_ids[row_i, col_j] = int(vocab.get(tok, unk_idx))
            tensor_ids = torch.from_numpy(batch_ids).to(device)
            logits = model_obj(tensor_ids).squeeze(-1)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            return np.atleast_1d(probs)

        artifacts = [p for p in (pt_path, vocab_path, ft_path) if p.exists()]
        return LoadedModelHandle(
            model_name=model_name,
            variant=variant,
            predict_fn=_predict_bilstm,
            artifact_paths=artifacts,
            uses_torch=True,
            cuda_active=(device.type == "cuda"),
            torch_mod=torch,
            threshold=threshold,
            backend_info=f"pytorch_bilstm_{device.type}",
        )

    # model_name == "indobert"
    model_dir = m_dir / f"indobert_{variant}"
    if not model_dir.exists():
        raise FileNotFoundError(f"IndoBERT model directory not found: {model_dir}")

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise ImportError("torch and transformers are required to load indobert model.") from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    hf_model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    hf_model.to(device)
    hf_model.eval()
    max_length = 128
    meta_path = model_dir / "indobert_meta.json"
    if meta_path.exists():
        meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
        max_length = int(meta_data.get("max_length", 128))

    def _predict_indobert(texts: list[str]) -> np.ndarray:
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        outputs = hf_model(**enc)
        logits = outputs.logits
        if logits.ndim == 2 and logits.shape[1] >= 2:
            probs = torch.softmax(logits.float(), dim=-1)[:, 1]
        else:
            probs = torch.sigmoid(logits.float().squeeze(-1))
        return np.atleast_1d(probs.detach().cpu().numpy())

    return LoadedModelHandle(
        model_name=model_name,
        variant=variant,
        predict_fn=_predict_indobert,
        artifact_paths=[model_dir],
        uses_torch=True,
        cuda_active=(device.type == "cuda"),
        torch_mod=torch,
        threshold=0.5,
        backend_info=f"transformers_{device.type}",
    )


def collect_machine_specs() -> dict[str, Any]:
    """Collect hardware and runtime environment specifications."""
    specs: dict[str, Any] = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "torch_installed": importlib.util.find_spec("torch") is not None,
        "psutil_installed": importlib.util.find_spec("psutil") is not None,
        "cuda_available": False,
        "gpu_name": None,
        "gpu_total_vram_mb": 0.0,
        "system_ram_total_mb": None,
    }
    if specs["psutil_installed"]:
        import psutil  # type: ignore[import-not-found]

        specs["system_ram_total_mb"] = round(psutil.virtual_memory().total / (1024 * 1024), 2)
    if specs["torch_installed"]:
        import torch

        specs["torch_version"] = torch.__version__
        specs["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            specs["gpu_name"] = props.name
            specs["gpu_total_vram_mb"] = round(props.total_memory / (1024 * 1024), 2)
    return specs


def _summarize_latencies_ms(latencies_ms: list[float]) -> dict[str, Any]:
    arr = np.asarray(latencies_ms, dtype=float)
    return {
        "n_samples": int(len(arr)),
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "std_ms": round(float(np.std(arr)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }


def _load_benchmark_texts(gold_csv: Path | str, n_samples: int, seed: int = SEED) -> list[str]:
    path = Path(gold_csv)
    if not path.exists():
        raise FileNotFoundError(f"Benchmark input CSV not found: {path}")
    df = pd.read_csv(path, encoding="utf-8-sig")
    text_col = "raw_text" if "raw_text" in df.columns else ("text" if "text" in df.columns else None)
    if text_col is None:
        raise ValueError(f"Input CSV {path} must contain 'raw_text' or 'text' column.")
    texts = [str(t) for t in df[text_col].fillna("").astype(str).tolist() if str(t).strip()]
    if not texts:
        raise ValueError(f"No non-empty texts found in {path}.")

    rng = np.random.default_rng(seed)
    if len(texts) >= n_samples:
        idx = rng.choice(len(texts), size=n_samples, replace=False)
    else:
        idx = rng.choice(len(texts), size=n_samples, replace=True)
    return [texts[int(i)] for i in idx]


def _load_or_init_json_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return {}
    loaded = json.loads(raw)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(loaded).__name__}")
    return loaded


def benchmark_model(
    model_name: str,
    variant: str = "normalized",
    n_samples: int = 200,
    warmup: int = 20,
    batch_size: int = 32,
    output_json: Path | str = DEFAULT_OUTPUT_DIR / "metrics" / "deployment_benchmark.json",
    models_dir: Path | str = DEFAULT_MODELS_DIR,
    gold_csv: Path | str = DEFAULT_GOLD_CSV,
    seed: int = SEED,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Profile a single saved model cleanly in isolation and update deployment_benchmark.json."""
    set_global_seed(seed)

    effective_n = min(int(n_samples), 32) if smoke_test else int(n_samples)
    effective_warmup = min(int(warmup), 5) if smoke_test else int(warmup)

    raw_texts = _load_benchmark_texts(gold_csv, n_samples=effective_n, seed=seed)
    norm_fn, norm_desc = get_text_preprocessor(model_name, variant)
    _, normalize_4layer = get_normalizers()
    profile_4layer = "lexical" if model_name in {"tfidf_svm", "tfidf_mlp"} else "neural"

    psutil_available = importlib.util.find_spec("psutil") is not None
    stop_event = threading.Event()
    sampler_thread: threading.Thread | None = None
    ram_samples_mb: list[float] = []
    started_tracemalloc = False
    baseline_rss_mb: float | None = None

    if psutil_available:
        import psutil  # type: ignore[import-not-found]

        proc = psutil.Process()
        baseline_rss_mb = proc.memory_info().rss / (1024 * 1024)

        def _sample_rss() -> None:
            while not stop_event.is_set():
                ram_samples_mb.append(proc.memory_info().rss / (1024 * 1024))
                stop_event.wait(0.005)

        sampler_thread = threading.Thread(target=_sample_rss, daemon=True)
        sampler_thread.start()
        cpu_times_start = proc.cpu_times()
    else:
        if not tracemalloc.is_tracing():
            tracemalloc.start()
            started_tracemalloc = True
        else:
            tracemalloc.reset_peak()
        cpu_times_start = None

    handle = load_saved_model(model_name=model_name, variant=variant, models_dir=models_dir)

    if handle.cuda_active and handle.torch_mod is not None:
        handle.torch_mod.cuda.reset_peak_memory_stats()
        handle.sync_device()

    # Pre-normalize for model-only measurements
    norm_texts = [norm_fn(t) for t in raw_texts]

    # Warmup passes (both normalization + model single + batch)
    warmup_texts_raw = raw_texts[: max(1, min(effective_warmup, len(raw_texts)))]
    for i in range(effective_warmup):
        sample_raw = warmup_texts_raw[i % len(warmup_texts_raw)]
        sample_norm = norm_fn(sample_raw)
        _ = handle.predict_probs([sample_norm])
    if norm_texts:
        _ = handle.predict_probs(norm_texts[: min(batch_size, len(norm_texts))])
    handle.sync_device()

    # Reset CUDA peak memory after warmup so measurement reflects steady-state inference peak
    if handle.cuda_active and handle.torch_mod is not None:
        handle.torch_mod.cuda.reset_peak_memory_stats()
        handle.sync_device()

    wall_start = time.perf_counter()
    pt_start = time.process_time()

    # 1a. Batch size = 1 (model_only)
    b1_model_ms: list[float] = []
    for ntxt in norm_texts:
        handle.sync_device()
        t0 = time.perf_counter()
        _ = handle.predict_probs([ntxt])
        handle.sync_device()
        t1 = time.perf_counter()
        b1_model_ms.append((t1 - t0) * 1000.0)

    # 1b. Batch size = 1 (end_to_end: preprocessing + model)
    b1_e2e_ms: list[float] = []
    for rtxt in raw_texts:
        handle.sync_device()
        t0 = time.perf_counter()
        ntxt = norm_fn(rtxt)
        _ = handle.predict_probs([ntxt])
        handle.sync_device()
        t1 = time.perf_counter()
        b1_e2e_ms.append((t1 - t0) * 1000.0)

    # Measure normalize_4layer explicitly so even raw benchmarks document 4-layer normalization cost
    t4_0 = time.perf_counter()
    _ = [normalize_4layer(rtxt, profile=profile_4layer, return_meta=False) for rtxt in raw_texts]
    t4_1 = time.perf_counter()
    norm_4layer_mean_ms = ((t4_1 - t4_0) * 1000.0) / max(len(raw_texts), 1)

    # 2a. Batch size = 32 (model_only throughput)
    handle.sync_device()
    b32_m_t0 = time.perf_counter()
    for start in range(0, len(norm_texts), batch_size):
        _ = handle.predict_probs(norm_texts[start : start + batch_size])
    handle.sync_device()
    b32_m_elapsed = max(time.perf_counter() - b32_m_t0, 1e-9)

    # 2b. Batch size = 32 (end_to_end throughput)
    handle.sync_device()
    b32_e_t0 = time.perf_counter()
    for start in range(0, len(raw_texts), batch_size):
        batch_norm = [norm_fn(t) for t in raw_texts[start : start + batch_size]]
        _ = handle.predict_probs(batch_norm)
    handle.sync_device()
    b32_e_elapsed = max(time.perf_counter() - b32_e_t0, 1e-9)

    pt_end = time.process_time()
    wall_end = time.perf_counter()
    wall_elapsed = max(wall_end - wall_start, 1e-9)

    # Finalize CPU, RAM, and GPU metrics
    cpu_count = os.cpu_count() or 1
    if psutil_available and sampler_thread is not None and cpu_times_start is not None:
        import psutil

        stop_event.set()
        sampler_thread.join(timeout=1.0)
        cpu_times_end = psutil.Process().cpu_times()
        cpu_delta = (cpu_times_end.user - cpu_times_start.user) + (
            cpu_times_end.system - cpu_times_start.system
        )
        cpu_pct_single = (cpu_delta / wall_elapsed) * 100.0
        peak_rss_mb = max(ram_samples_mb) if ram_samples_mb else float(baseline_rss_mb or 0.0)
        ram_info: dict[str, Any] = {
            "method": "psutil_rss_sampler",
            "baseline_rss_mb": round(float(baseline_rss_mb or 0.0), 4),
            "peak_cpu_ram_mb": round(float(peak_rss_mb), 4),
            "delta_rss_mb": round(float(peak_rss_mb - (baseline_rss_mb or 0.0)), 4),
        }
        cpu_method = "psutil_cpu_times"
    else:
        cpu_delta = max(pt_end - pt_start, 0.0)
        cpu_pct_single = (cpu_delta / wall_elapsed) * 100.0
        tm_curr, tm_peak = tracemalloc.get_traced_memory()
        if started_tracemalloc:
            tracemalloc.stop()
        ram_info = {
            "method": "tracemalloc",
            "tracemalloc_current_mb": round(tm_curr / (1024 * 1024), 4),
            "peak_cpu_ram_mb": round(tm_peak / (1024 * 1024), 4),
        }
        cpu_method = "stdlib_process_time"

    peak_gpu_vram_mb = 0.0
    if handle.cuda_active and handle.torch_mod is not None:
        peak_gpu_vram_mb = round(
            float(handle.torch_mod.cuda.max_memory_allocated()) / (1024 * 1024), 4
        )

    key = f"{model_name}_{variant}"
    entry: dict[str, Any] = {
        "key": key,
        "model": model_name,
        "variant": variant,
        "backend": handle.backend_info,
        "preprocessing_fn": norm_desc,
        "seed": seed,
        "smoke_test": smoke_test,
        "n_samples": effective_n,
        "warmup": effective_warmup,
        "batch_size_throughput": batch_size,
        "batch_1": {
            "model_only": _summarize_latencies_ms(b1_model_ms),
            "end_to_end": _summarize_latencies_ms(b1_e2e_ms),
            "normalize_4layer_mean_ms": round(norm_4layer_mean_ms, 4),
        },
        "batch_32": {
            "batch_size": batch_size,
            "n_samples": len(norm_texts),
            "model_only_elapsed_s": round(b32_m_elapsed, 6),
            "model_only_throughput_cps": round(len(norm_texts) / b32_m_elapsed, 2),
            "end_to_end_elapsed_s": round(b32_e_elapsed, 6),
            "end_to_end_throughput_cps": round(len(raw_texts) / b32_e_elapsed, 2),
        },
        "resources": {
            "cpu_utilization_pct": round(cpu_pct_single, 2),
            "cpu_utilization_system_pct": round(cpu_pct_single / cpu_count, 2),
            "cpu_measurement_method": cpu_method,
            "peak_cpu_ram_mb": ram_info["peak_cpu_ram_mb"],
            "ram_measurement_method": ram_info["method"],
            "ram_details": ram_info,
            "peak_gpu_vram_mb": peak_gpu_vram_mb,
            "disk_artifact_size_mb": handle.disk_size_mb,
        },
        "artifact_paths": [str(p) for p in handle.artifact_paths],
        "machine_specs": collect_machine_specs(),
        "benchmarked_at": datetime.now(timezone.utc).isoformat(),
    }

    out_path = Path(output_json)
    existing = _load_or_init_json_dict(out_path)
    existing[key] = entry
    write_json_atomic(out_path, existing)
    return entry


def _compute_eval_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    unique_labels = set(np.unique(y_true).tolist())
    pr_auc: float | None = (
        round(float(average_precision_score(y_true, y_prob)), 6)
        if len(unique_labels) >= 2
        else None
    )
    roc_auc: float | None = (
        round(float(roc_auc_score(y_true, y_prob)), 6)
        if len(unique_labels) >= 2
        else None
    )
    return {
        "n_samples": int(len(y_true)),
        "positive_rate": round(float(np.mean(y_true)), 6) if len(y_true) else 0.0,
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 6),
        "f1_pos": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "precision_pos": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "recall_pos": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def _parse_binary_label(val: Any) -> int | None:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    s = str(val).strip()
    if s in {"0", "0.0"}:
        return 0
    if s in {"1", "1.0"}:
        return 1
    try:
        iv = int(float(s))
        return iv if iv in (0, 1) else None
    except ValueError:
        return None


def evaluate_external_test_set(
    external_csv: Path | str = DEFAULT_EXTERNAL_CSV,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
    output_json: Path | str = DEFAULT_OUTPUT_DIR / "metrics" / "external_test_results.json",
    seed: int = SEED,
) -> dict[str, Any]:
    """Evaluate all available saved models on an external cross-platform test CSV without retraining."""
    set_global_seed(seed)
    ext_path = Path(external_csv)
    out_path = Path(output_json)

    if not ext_path.exists():
        payload = {
            "status": "skipped_external_test_not_found",
            "external_csv": str(ext_path),
            "models_dir": str(models_dir),
            "n_samples": 0,
            "results": {},
            "skipped_models": {},
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
        write_json_atomic(out_path, payload)
        return payload

    df = pd.read_csv(ext_path, encoding="utf-8-sig")
    text_col = next(
        (c for c in ("raw_text", "text", "comment_text", "comment") if c in df.columns),
        None,
    )
    label_col = next(
        (c for c in ("gold_label", "label", "y_true") if c in df.columns),
        None,
    )
    if text_col is None or label_col is None:
        raise ValueError(
            f"External test CSV {ext_path} must contain text column "
            f"(raw_text/text) and label column (gold_label/label/y_true). Found: {df.columns.tolist()}"
        )

    platform_col = next((c for c in ("platform", "source_platform", "domain_category") if c in df.columns), None)

    work = df.copy()
    work["_text"] = work[text_col].fillna("").astype(str)
    work["_label"] = work[label_col].map(_parse_binary_label)
    valid = work[(work["_text"].str.strip() != "") & (work["_label"].notna())].reset_index(drop=True)

    raw_texts = valid["_text"].tolist()
    y_true = valid["_label"].astype(int).to_numpy()
    platforms = valid[platform_col].fillna("unknown").astype(str).tolist() if platform_col else None

    results: dict[str, Any] = {}
    skipped_models: dict[str, dict[str, str]] = {}

    for model_name in MODELS:
        for variant in VARIANTS:
            key = f"{model_name}_{variant}"
            try:
                handle = load_saved_model(model_name=model_name, variant=variant, models_dir=models_dir)
            except FileNotFoundError as exc:
                skipped_models[key] = {"status": "skipped_artifact_not_found", "reason": str(exc)}
                continue
            except ImportError as exc:
                skipped_models[key] = {"status": "skipped_missing_dependency", "reason": str(exc)}
                continue

            norm_fn, norm_desc = get_text_preprocessor(model_name, variant)
            norm_texts = [norm_fn(t) for t in raw_texts]

            probs_chunks: list[np.ndarray] = []
            for start in range(0, len(norm_texts), 64):
                probs_chunks.append(handle.predict_probs(norm_texts[start : start + 64]))
            y_prob = np.concatenate(probs_chunks) if probs_chunks else np.array([], dtype=float)

            overall_metrics = _compute_eval_metrics(y_true, y_prob, threshold=handle.threshold)
            per_platform: dict[str, Any] = {}
            if platforms is not None:
                plat_arr = np.asarray(platforms)
                for plat in sorted(set(platforms)):
                    mask = plat_arr == plat
                    per_platform[plat] = _compute_eval_metrics(
                        y_true[mask], y_prob[mask], threshold=handle.threshold
                    )

            results[key] = {
                "model": model_name,
                "variant": variant,
                "backend": handle.backend_info,
                "preprocessing_fn": norm_desc,
                "threshold": handle.threshold,
                "disk_artifact_size_mb": handle.disk_size_mb,
                "metrics": overall_metrics,
                "per_platform": per_platform,
            }

    payload = {
        "status": "completed",
        "seed": seed,
        "external_csv": str(ext_path),
        "models_dir": str(models_dir),
        "n_input_rows": int(len(df)),
        "n_evaluated_rows": int(len(valid)),
        "dropped_rows": int(len(df) - len(valid)),
        "label_distribution": {
            "0": int(np.sum(y_true == 0)),
            "1": int(np.sum(y_true == 1)),
        },
        "evaluated_models": sorted(results.keys()),
        "results": results,
        "skipped_models": skipped_models,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json_atomic(out_path, payload)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 7 Isolated Deployment Profiling & External Cross-Platform Test Evaluator."
    )
    parser.add_argument(
        "--mode",
        choices=("benchmark", "external", "both"),
        default="benchmark",
        help="Execution mode: isolated model benchmark, external test evaluation, or both.",
    )
    parser.add_argument(
        "--eval-external",
        action="store_true",
        help="Evaluate saved models against --external-csv (runs external only if --model omitted, else both).",
    )
    parser.add_argument(
        "--model",
        choices=MODELS,
        default=None,
        help="Model family to benchmark in an isolated process.",
    )
    parser.add_argument(
        "--variant",
        choices=VARIANTS,
        default="normalized",
        help="Preprocessing variant to benchmark (default: normalized).",
    )
    parser.add_argument("--n-samples", type=int, default=200, help="Number of benchmark texts (default: 200).")
    parser.add_argument("--warmup", type=int, default=20, help="Warmup iterations before timing (default: 20).")
    parser.add_argument("--batch-size", type=int, default=32, help="Throughput batch size (default: 32).")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Path to deployment_benchmark.json (default: outputs/metrics/deployment_benchmark.json).",
    )
    parser.add_argument(
        "--external-output-json",
        type=Path,
        default=None,
        help="Path to external_test_results.json (default: <output-dir>/metrics/external_test_results.json).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory holding saved models (default: outputs/models).",
    )
    parser.add_argument(
        "--gold-csv",
        type=Path,
        default=DEFAULT_GOLD_CSV,
        help="Path to gold_standard_labeled.csv for benchmark sample texts.",
    )
    parser.add_argument(
        "--external-csv",
        type=Path,
        default=DEFAULT_EXTERNAL_CSV,
        help="Path to external cross-platform test CSV (default: data/processed/external_test_set.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Root output directory (default: outputs/, or outputs/smoke_test_09 under --smoke-test).",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed (default: 42).")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run fast smoke benchmark/evaluation without touching production outputs/.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    mode = args.mode
    if args.eval_external:
        if mode == "benchmark":
            mode = "both" if args.model is not None else "external"

    if mode in ("benchmark", "both") and args.model is None:
        parser.error("--model is required when --mode is 'benchmark' or 'both'.")

    if args.output_dir is not None:
        out_root = Path(args.output_dir)
    elif args.smoke_test:
        out_root = DEFAULT_SMOKE_OUTPUT_DIR
    else:
        out_root = DEFAULT_OUTPUT_DIR

    benchmark_json = Path(args.output_json) if args.output_json is not None else (out_root / "metrics" / "deployment_benchmark.json")
    external_json = (
        Path(args.external_output_json)
        if args.external_output_json is not None
        else (out_root / "metrics" / "external_test_results.json")
    )

    if mode in ("benchmark", "both"):
        assert args.model is not None
        entry = benchmark_model(
            model_name=args.model,
            variant=args.variant,
            n_samples=args.n_samples,
            warmup=args.warmup,
            batch_size=args.batch_size,
            output_json=benchmark_json,
            models_dir=args.models_dir,
            gold_csv=args.gold_csv,
            seed=args.seed,
            smoke_test=args.smoke_test,
        )
        print(
            f"Benchmarked {entry['key']}: b1_e2e_p50={entry['batch_1']['end_to_end']['p50_ms']:.3f}ms, "
            f"b32_e2e={entry['batch_32']['end_to_end_throughput_cps']:.1f} c/s -> {benchmark_json}"
        )

    if mode in ("external", "both"):
        ext_res = evaluate_external_test_set(
            external_csv=args.external_csv,
            models_dir=args.models_dir,
            output_json=external_json,
            seed=args.seed,
        )
        print(
            f"External eval status={ext_res['status']} "
            f"(evaluated_models={ext_res.get('evaluated_models', [])}) -> {external_json}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
