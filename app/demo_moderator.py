"""Local moderation prototype & inference wrapper for 4-Layer Unicode-Morphology Judol Detection.

Heavy/optional dependencies (`streamlit`, `torch`, `transformers`, `gensim`, `pandas`) are imported
lazily inside functions so core discovery, step-by-step normalization explanation, and scikit-learn
inference run cleanly in lightweight CPU environments without Streamlit or PyTorch installed.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np


SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
NORM_PIPELINE_PATH = PROJECT_ROOT / "src" / "02_normalization_pipeline.py"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "outputs" / "models"

DECISION_JUDOL = "Terdeteksi Judol — Rekomendasi Moderasi"
DECISION_AMAN = "Komentar Aman"
DECISION_NO_MODEL = "Model Belum Tersedia — Jalankan Training Terlebih Dahulu"

MODEL_DISCOVERY_SPECS: tuple[tuple[str, str, str, str, tuple[str, ...]], ...] = (
    # (key, model_name, variant, profile, required_packages)
    ("indobert_normalized", "indobert", "normalized", "neural", ("torch", "transformers")),
    ("fasttext_bilstm_normalized", "fasttext_bilstm", "normalized", "neural", ("torch",)),
    ("tfidf_mlp_normalized", "tfidf_mlp", "normalized", "lexical", ()),
    ("tfidf_svm_normalized", "tfidf_svm", "normalized", "lexical", ()),
    ("indobert_raw", "indobert", "raw", "neural", ("torch", "transformers")),
    ("fasttext_bilstm_raw", "fasttext_bilstm", "raw", "neural", ("torch",)),
    ("tfidf_mlp_raw", "tfidf_mlp", "raw", "lexical", ()),
    ("tfidf_svm_raw", "tfidf_svm", "raw", "lexical", ()),
)

SAMPLE_DEMO_COMMENTS: tuple[tuple[str, str], ...] = (
    ("Obfuskasi Homoglyph + Space-Split (Judol)", "de po 50, jadi 5 juta di 𝘼𝐸ЯО88"),
    ("Obfuskasi Fullwidth + Leetspeak (Judol)", "05:35 ⚡️Ｐ ＵＬ 4 Ｕ Ｗ 1 Ｎ ⚡️ tempat ngadu nasib wkwkw"),
    ("Obfuskasi CamelCase + Prefix (Judol)", "Aku pertama nyoba langsung jp diPulau777😚"),
    ("Hard Negative Slang Olahraga + Whitelist", "Timnas Indonesia gacor banget menang 2-1 lawan rival di Sport77!"),
    ("Hard Negative Edukasi Anti-Judol", "STOP DEPOSIT JUDI ONLINE! Jangan mau jadi korban bot judol."),
)

_NORM_MODULE_CACHE: tuple[int, Any] | None = None
_BENCHMARK_MODULE_CACHE: tuple[int, Any] | None = None


def _is_package_installed(pkg_name: str) -> bool:
    return importlib.util.find_spec(pkg_name) is not None


def _load_normalization_module(norm_path: Path | str = NORM_PIPELINE_PATH) -> Any:
    """Dynamically load src/02_normalization_pipeline.py via importlib."""
    global _NORM_MODULE_CACHE
    path = Path(norm_path)
    if not path.exists():
        raise FileNotFoundError(f"Normalization pipeline not found: {path}")
    mtime_ns = path.stat().st_mtime_ns
    if _NORM_MODULE_CACHE is not None and _NORM_MODULE_CACHE[0] == mtime_ns:
        return _NORM_MODULE_CACHE[1]
    spec = importlib.util.spec_from_file_location("normalization_pipeline_02_demo", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _NORM_MODULE_CACHE = (mtime_ns, mod)
    return mod


def _load_benchmark_loader_module() -> Any | None:
    """Lazily load src/09_benchmark_and_external.py for uniform checkpoint loading."""
    global _BENCHMARK_MODULE_CACHE
    path = PROJECT_ROOT / "src" / "09_benchmark_and_external.py"
    if not path.exists():
        return None
    mtime_ns = path.stat().st_mtime_ns
    if _BENCHMARK_MODULE_CACHE is not None and _BENCHMARK_MODULE_CACHE[0] == mtime_ns:
        return _BENCHMARK_MODULE_CACHE[1]
    spec = importlib.util.spec_from_file_location("benchmark_09_demo", path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _BENCHMARK_MODULE_CACHE = (mtime_ns, mod)
    return mod


def get_normalizers() -> tuple[Callable[[str], str], Callable[..., Any]]:
    """Return (normalize_raw_minimal, normalize_4layer) loaded from src/02_normalization_pipeline.py."""
    mod = _load_normalization_module()
    return mod.normalize_raw_minimal, mod.normalize_4layer


def _clean_sentinels_for_display(text: str, profile: str) -> str:
    user_repl = "<user>" if profile == "neural" else ""
    cleaned = text.replace("\x01user\x01", user_repl).replace("\x01url\x01", "<url>")
    cleaned = re.sub(r"\x02\d+\x02", "<score>", cleaned)
    cleaned = cleaned.replace("\x03", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def explain_normalization_steps(text: str, profile: str = "neural") -> dict[str, Any]:
    """Execute 4-layer normalization step-by-step and return intermediate outputs + meta-features."""
    mod = _load_normalization_module()
    raw_str = mod._coerce_text(text)
    raw_minimal = mod.normalize_raw_minimal(raw_str)
    final_meta = mod.normalize_4layer(raw_str, profile=profile, return_meta=True)
    assert isinstance(final_meta, dict)

    if not raw_str.strip():
        return {
            "profile": profile,
            "raw_input": raw_str,
            "raw_minimal": raw_minimal,
            "layer1_unicode_marks": "",
            "layer2_homoglyphs": "",
            "layer3_morphology": "",
            "layer4_final": final_meta["normalized_text"],
            "obfuscation_meta": final_meta,
        }

    text_no_zw = mod.CTRL_CHARS_RE.sub(" ", mod.ZERO_WIDTH_RE.sub("", raw_str))
    layer1_text, _, _ = mod._layer1_unicode_and_marks(text_no_zw)
    layer2_text, _ = mod._layer2_homoglyphs(layer1_text)

    masked_text = mod._mask_urls_and_handles(layer2_text, profile=profile)
    sep_collapsed, _ = mod._collapse_separator_splits(masked_text)
    camel_split = mod.CAMELCASE_BOUNDARY_RE.sub(lambda _m: f" {mod._CAMEL_SEP_SENTINEL} ", sep_collapsed)
    punct_cleaned, protected_scores = mod._stash_scores_and_clean_punct(camel_split)
    punct_cleaned = mod.ELONGATION_RE.sub(r"\1", punct_cleaned)
    pre_leet, _ = mod._apply_context_leetspeak(punct_cleaned)
    space_merged, _ = mod._space_merge_tokens(pre_leet)
    leet_fixed, _ = mod._apply_context_leetspeak(space_merged)
    prefix_fixed, _ = mod._split_attached_prefixes(leet_fixed)

    # Restore scores in layer 3 display snapshot without mutating actual layer 4 output
    layer3_display = prefix_fixed
    for idx, score_val in enumerate(protected_scores):
        layer3_display = layer3_display.replace(f"\x02{idx}\x02", score_val)
    layer3_display = _clean_sentinels_for_display(layer3_display, profile=profile)

    return {
        "profile": profile,
        "raw_input": raw_str,
        "raw_minimal": raw_minimal,
        "layer1_unicode_marks": layer1_text.strip(),
        "layer2_homoglyphs": layer2_text.strip(),
        "layer3_morphology": layer3_display,
        "layer4_final": final_meta["normalized_text"],
        "obfuscation_meta": final_meta,
    }


def _compute_path_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    if path.is_file():
        return round(path.stat().st_size / (1024 * 1024), 4)
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 4)


def _is_valid_hf_model_dir(model_dir: Path) -> bool:
    if not model_dir.is_dir():
        return False
    has_config = (model_dir / "config.json").is_file()
    has_weights = any(
        (model_dir / fname).is_file()
        for fname in ("model.safetensors", "pytorch_model.bin", "tf_model.h5")
    )
    return has_config or has_weights


def discover_available_models(models_dir: Path | str = DEFAULT_MODELS_DIR) -> list[dict[str, Any]]:
    """Inspect outputs/models/ and return available trained artifacts sorted by priority."""
    m_dir = Path(models_dir)
    if not m_dir.exists():
        return []

    discovered: list[dict[str, Any]] = []
    for rank, (key, model_name, variant, profile, base_reqs) in enumerate(MODEL_DISCOVERY_SPECS, start=1):
        artifact_path: Path | None = None
        artifact_type = ""
        reqs = list(base_reqs)

        if model_name == "indobert":
            candidate = m_dir / f"indobert_{variant}"
            if _is_valid_hf_model_dir(candidate):
                artifact_path = candidate
                artifact_type = "huggingface_dir"
        elif model_name == "fasttext_bilstm":
            candidate = m_dir / f"fasttext_bilstm_{variant}.pt"
            if candidate.is_file():
                artifact_path = candidate
                artifact_type = "pytorch_bilstm"
        elif model_name == "tfidf_mlp":
            pt_cand = m_dir / f"tfidf_mlp_{variant}.pt"
            jb_cand = m_dir / f"tfidf_mlp_{variant}.joblib"
            if pt_cand.is_file():
                artifact_path = pt_cand
                artifact_type = "pytorch_mlp"
                reqs = ["torch"]
            elif jb_cand.is_file():
                artifact_path = jb_cand
                artifact_type = "sklearn_mlp_joblib"
        elif model_name == "tfidf_svm":
            jb_cand = m_dir / f"tfidf_svm_{variant}.joblib"
            if jb_cand.is_file():
                artifact_path = jb_cand
                artifact_type = "sklearn_svm_joblib"

        if artifact_path is None:
            continue

        missing_deps = [pkg for pkg in reqs if not _is_package_installed(pkg)]
        discovered.append(
            {
                "key": key,
                "model_name": model_name,
                "variant": variant,
                "profile": profile,
                "artifact_type": artifact_type,
                "path": str(artifact_path),
                "priority_rank": rank,
                "required_packages": reqs,
                "missing_dependencies": missing_deps,
                "loadable": len(missing_deps) == 0,
                "disk_size_mb": _compute_path_size_mb(artifact_path),
            }
        )

    return discovered


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _predict_sklearn_prob(estimator: Any, X: Any) -> float:
    if hasattr(estimator, "predict_proba"):
        probs = np.asarray(estimator.predict_proba(X), dtype=float)
        if probs.ndim == 2 and probs.shape[1] >= 2:
            return float(probs[0, 1])
        return float(probs.ravel()[0])
    if hasattr(estimator, "decision_function"):
        score = float(np.asarray(estimator.decision_function(X), dtype=float).ravel()[0])
        return float(_sigmoid(np.array([score]))[0])
    return float(np.asarray(estimator.predict(X), dtype=float).ravel()[0])


def _bundle_from_joblib_obj(
    obj: Any,
    model_used: str,
    model_name: str = "tfidf_svm",
    variant: str = "normalized",
    profile: str = "lexical",
) -> dict[str, Any]:
    threshold = 0.5
    resolved_used = model_used
    resolved_name = model_name
    resolved_variant = variant
    resolved_profile = profile
    resolved_backend = "sklearn_joblib"
    if isinstance(obj, dict):
        resolved_used = str(obj.get("model_used") or model_used)
        resolved_name = str(obj.get("model_name") or model_name)
        resolved_variant = str(obj.get("variant") or variant)
        resolved_profile = str(obj.get("profile") or profile)
        if "predict_fn" in obj and callable(obj["predict_fn"]):
            return {
                "model_used": resolved_used,
                "model_name": resolved_name,
                "variant": resolved_variant,
                "profile": resolved_profile,
                "threshold": float(obj.get("threshold", 0.5)),
                "backend": str(obj.get("backend") or "custom"),
                "predict_fn": obj["predict_fn"],
            }
        threshold = float(obj.get("threshold", 0.5))
        resolved_backend = str(obj.get("backend") or "sklearn_joblib")
        if "pipeline" in obj:
            pipe = obj["pipeline"]
            predict_fn = lambda text: _predict_sklearn_prob(pipe, [text])
        elif "vectorizer" in obj and ("classifier" in obj or "model" in obj):
            vec = obj["vectorizer"]
            clf = obj.get("classifier") or obj.get("model")
            predict_fn = lambda text: _predict_sklearn_prob(clf, vec.transform([text]))
        else:
            raise ValueError(f"Unsupported model bundle dict keys: {sorted(obj.keys())}")
    else:
        predict_fn = lambda text: _predict_sklearn_prob(obj, [text])

    return {
        "model_used": resolved_used,
        "model_name": resolved_name,
        "variant": resolved_variant,
        "profile": resolved_profile,
        "threshold": threshold,
        "backend": resolved_backend,
        "predict_fn": predict_fn,
    }


def load_best_available_model(
    models_dir: Path | str = DEFAULT_MODELS_DIR,
    preferred_key: str | None = None,
    require_loadable: bool = True,
) -> dict[str, Any]:
    """Load the highest-priority saved model from outputs/models/ without fabricating fallback scores."""
    m_dir = Path(models_dir)
    available = discover_available_models(m_dir)
    if not available:
        raise FileNotFoundError(
            f"No trained model weights found in '{m_dir}'. "
            "Run training scripts (e.g., scripts/run_all_on_gpu.ps1 or src/05..07) first."
        )

    if preferred_key is not None:
        matches = [entry for entry in available if entry["key"] == preferred_key]
        if not matches:
            avail_keys = [e["key"] for e in available]
            raise FileNotFoundError(
                f"Requested model '{preferred_key}' not found in '{m_dir}'. Available: {avail_keys}"
            )
        selected = matches[0]
        if not selected["loadable"]:
            raise ImportError(
                f"Model '{preferred_key}' requires missing packages: {selected['missing_dependencies']}"
            )
    else:
        loadable_entries = [entry for entry in available if entry["loadable"]]
        if require_loadable:
            if not loadable_entries:
                first = available[0]
                raise ImportError(
                    f"Trained model(s) found ({[e['key'] for e in available]}), but required runtime "
                    f"packages are missing: {first['missing_dependencies']}"
                )
            selected = loadable_entries[0]
        else:
            selected = available[0]

    model_name = selected["model_name"]
    variant = selected["variant"]
    profile = selected["profile"]
    key = selected["key"]

    bench_mod = _load_benchmark_loader_module()
    if bench_mod is not None and hasattr(bench_mod, "load_saved_model"):
        handle = bench_mod.load_saved_model(model_name=model_name, variant=variant, models_dir=m_dir)
        return {
            "model_used": key,
            "model_name": model_name,
            "variant": variant,
            "profile": profile,
            "threshold": float(handle.threshold),
            "backend": handle.backend_info,
            "artifact_path": selected["path"],
            "disk_size_mb": handle.disk_size_mb,
            "predict_fn": lambda text: float(handle.predict_probs([text])[0]),
        }

    # Pure-sklearn fallback if src/09 is absent
    if selected["artifact_type"] in {"sklearn_svm_joblib", "sklearn_mlp_joblib"}:
        loaded = joblib.load(selected["path"])
        bundle = _bundle_from_joblib_obj(
            loaded,
            model_used=key,
            model_name=model_name,
            variant=variant,
            profile=profile,
        )
        bundle["artifact_path"] = selected["path"]
        bundle["disk_size_mb"] = selected["disk_size_mb"]
        return bundle

    raise RuntimeError(f"Unable to load model '{key}' without src/09_benchmark_and_external.py.")


def _resolve_model_bundle(
    model_bundle: Any,
    models_dir: Path | str,
    preferred_key: str | None = None,
) -> dict[str, Any]:
    if model_bundle is None:
        return load_best_available_model(models_dir=models_dir, preferred_key=preferred_key)

    if isinstance(model_bundle, (str, Path)):
        path = Path(model_bundle)
        if not path.exists():
            raise FileNotFoundError(f"Model artifact not found: {path}")
        if path.suffix == ".joblib":
            obj = joblib.load(path)
            stem = path.stem
            variant = "raw" if stem.endswith("_raw") else "normalized"
            model_name = "tfidf_mlp" if "mlp" in stem else "tfidf_svm"
            return _bundle_from_joblib_obj(
                obj,
                model_used=stem,
                model_name=model_name,
                variant=variant,
                profile="lexical",
            )
        raise ValueError(f"Unsupported direct artifact path: {path}")

    if hasattr(model_bundle, "predict_probs") and hasattr(model_bundle, "model_name"):
        variant = getattr(model_bundle, "variant", "normalized")
        model_name = getattr(model_bundle, "model_name", "custom")
        profile = "lexical" if model_name in {"tfidf_svm", "tfidf_mlp"} else "neural"
        return {
            "model_used": f"{model_name}_{variant}",
            "model_name": model_name,
            "variant": variant,
            "profile": profile,
            "threshold": float(getattr(model_bundle, "threshold", 0.5)),
            "backend": getattr(model_bundle, "backend_info", "handle"),
            "predict_fn": lambda text: float(model_bundle.predict_probs([text])[0]),
        }

    if isinstance(model_bundle, dict) or hasattr(model_bundle, "predict"):
        return _bundle_from_joblib_obj(model_bundle, model_used="custom_bundle")

    raise TypeError(f"Unsupported model_bundle type: {type(model_bundle).__name__}")


def predict_comment(
    text: str,
    model_bundle: Any = None,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
    preferred_key: str | None = None,
    raise_on_missing: bool = False,
) -> dict[str, Any]:
    """Normalize input text step-by-step (Layers 1->4) and run Judol moderation inference.

    Never fabricates scores: if ``model_bundle`` is None and no trained weights exist on disk,
    either raises ``FileNotFoundError`` (when ``raise_on_missing=True``) or returns a structured
    response with ``status="no_trained_model"`` and ``probability=None``.
    """
    t0 = time.perf_counter()
    normalize_raw_minimal, normalize_4layer = get_normalizers()
    raw_text = "" if text is None or (isinstance(text, float) and math.isnan(text)) else str(text)

    resolved_bundle: dict[str, Any] | None = None
    missing_error: str | None = None

    try:
        resolved_bundle = _resolve_model_bundle(
            model_bundle=model_bundle,
            models_dir=models_dir,
            preferred_key=preferred_key,
        )
    except (FileNotFoundError, ImportError) as exc:
        if raise_on_missing:
            raise
        missing_error = str(exc)

    profile = resolved_bundle["profile"] if resolved_bundle is not None else "neural"
    steps = explain_normalization_steps(raw_text, profile=profile)
    norm_4layer_text = steps["layer4_final"]
    obfuscation_meta = steps["obfuscation_meta"]

    if resolved_bundle is None:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return {
            "status": "no_trained_model",
            "error": missing_error,
            "raw_text": raw_text,
            "normalized_text": norm_4layer_text,
            "model_input_text": norm_4layer_text,
            "normalization_steps": steps,
            "obfuscation_meta": obfuscation_meta,
            "model_used": None,
            "variant": None,
            "probability": None,
            "predicted_label": None,
            "decision": DECISION_NO_MODEL,
            "latency_ms": elapsed_ms,
        }

    variant = resolved_bundle.get("variant", "normalized")
    if variant == "raw":
        model_input_text = normalize_raw_minimal(raw_text)
    else:
        model_input_text = str(normalize_4layer(raw_text, profile=profile, return_meta=False))

    t_inf0 = time.perf_counter()
    prob = float(resolved_bundle["predict_fn"](model_input_text))
    prob = min(1.0, max(0.0, prob))
    t_inf1 = time.perf_counter()

    threshold = float(resolved_bundle.get("threshold", 0.5))
    pred_label = 1 if prob >= threshold else 0
    decision = DECISION_JUDOL if pred_label == 1 else DECISION_AMAN
    total_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    inf_ms = round((t_inf1 - t_inf0) * 1000.0, 4)

    return {
        "status": "ok",
        "error": None,
        "raw_text": raw_text,
        "normalized_text": norm_4layer_text,
        "model_input_text": model_input_text,
        "normalization_steps": steps,
        "obfuscation_meta": obfuscation_meta,
        "model_used": resolved_bundle["model_used"],
        "variant": variant,
        "probability": round(prob, 6),
        "predicted_label": pred_label,
        "decision": decision,
        "latency_ms": total_ms,
        "inference_latency_ms": inf_ms,
    }


def render_streamlit_app() -> None:
    """Launch interactive Streamlit local moderation prototype (lazy imports Streamlit)."""
    import pandas as pd  # noqa: PLC0415
    import streamlit as st  # noqa: PLC0415

    st.set_page_config(
        page_title="Moderator Komentar Judol — Normalisasi 4 Lapis",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("🛡️ Prototipe Moderasi Komentar Judi Daring (4-Layer Normalization)")
    st.caption(
        "Analisis Ketahanan Normalisasi Morfologi-Unicode terhadap Obfuskasi Teks Komentar Judi Daring "
        "— S1 Sains Data UNESA 2025B"
    )

    available = discover_available_models(DEFAULT_MODELS_DIR)
    loadable = [m for m in available if m["loadable"]]

    with st.sidebar:
        st.header("Konfigurasi Model")
        if loadable:
            options = [m["key"] for m in loadable]
            selected_key = st.selectbox("Pilih Artefak Model Tersedia", options=options, index=0)
            selected_meta = next(m for m in loadable if m["key"] == selected_key)
            st.info(
                f"**Model:** `{selected_meta['model_name']}`  \n"
                f"**Varian:** `{selected_meta['variant']}`  \n"
                f"**Profil Normalisasi:** `{selected_meta['profile']}`  \n"
                f"**Ukuran Disk:** `{selected_meta['disk_size_mb']} MB`"
            )
        else:
            selected_key = None
            if available:
                st.warning(
                    "Artefak model ditemukan, tetapi dependensi runtime belum terpasang: "
                    + json.dumps([{"key": m["key"], "missing": m["missing_dependencies"]} for m in available])
                )
            else:
                st.warning(
                    "Belum ada bobot model terlatih di `outputs/models/`. "
                    "Jalankan `scripts/run_all_on_gpu.ps1` atau `src/05..07` terlebih dahulu. "
                    "Normalisasi 4 Lapis tetap dapat diuji secara real-time."
                )

        st.markdown("---")
        st.subheader("Contoh Uji Verbatim")
        preset_labels = ["(Input Manual)"] + [lbl for lbl, _ in SAMPLE_DEMO_COMMENTS]
        chosen_preset = st.selectbox("Isi Cepat Komentar Uji", options=preset_labels)

    default_text = ""
    if chosen_preset != "(Input Manual)":
        default_text = dict(SAMPLE_DEMO_COMMENTS)[chosen_preset]

    user_text = st.text_area(
        "Masukkan Komentar YouTube / TikTok / X:",
        value=default_text,
        height=110,
        placeholder="Contoh: de po 50, jadi 5 juta di 𝘼𝐸ЯО88",
    )

    if st.button("Analisis & Prediksi Komentar", type="primary"):
        if not user_text.strip():
            st.warning("Silakan masukkan teks komentar terlebih dahulu.")
            return

        result = predict_comment(
            user_text,
            model_bundle=None,
            models_dir=DEFAULT_MODELS_DIR,
            preferred_key=selected_key,
            raise_on_missing=False,
        )

        col1, col2, col3 = st.columns(3)
        if result["status"] == "ok":
            if result["predicted_label"] == 1:
                st.error(f"### 🚨 {result['decision']}")
            else:
                st.success(f"### ✅ {result['decision']}")
            col1.metric("Probabilitas Judol", f"{result['probability']:.4f}")
            col2.metric("Model Aktif", str(result["model_used"]))
            col3.metric("Latensi Total (ms)", f"{result['latency_ms']:.2f} ms")
        else:
            st.warning(f"### ⚠️ {result['decision']}")
            st.caption(f"Detail: {result['error']}")
            col1.metric("Probabilitas Judol", "N/A (Belum Dilatih)")
            col2.metric("Model Aktif", "Tidak Tersedia")
            col3.metric("Latensi Normalisasi (ms)", f"{result['latency_ms']:.2f} ms")

        st.subheader("Transformasi Normalisasi Morfologi-Unicode 4 Lapis")
        steps = result["normalization_steps"]
        step_df = pd.DataFrame(
            [
                {"Tahap": "0. Raw Input", "Hasil Teks": steps["raw_input"]},
                {"Tahap": "0b. Raw Minimal (Baseline)", "Hasil Teks": steps["raw_minimal"]},
                {"Tahap": "Lapis 1 — ZWSP, Enclosed/Styled, NFKD & Mn", "Hasil Teks": steps["layer1_unicode_marks"]},
                {"Tahap": "Lapis 2 — Cross-Alphabet Homoglyph", "Hasil Teks": steps["layer2_homoglyphs"]},
                {"Tahap": "Lapis 3 — Separator, Space-Merge, CamelCase & Leet", "Hasil Teks": steps["layer3_morphology"]},
                {"Tahap": f"Lapis 4 — Final ({steps['profile']})", "Hasil Teks": steps["layer4_final"]},
            ]
        )
        st.table(step_df)

        meta = result["obfuscation_meta"]
        st.subheader("Deteksi Meta-Fitur Obfuskasi")
        meta_cols = st.columns(4)
        meta_cols[0].metric("Unicode Styling", meta.get("unicode_styled_count", 0))
        meta_cols[1].metric("Homoglyph", meta.get("homoglyph_count", 0))
        meta_cols[2].metric("Space / Separator Split", meta.get("space_split_count", 0) + meta.get("separator_split_count", 0))
        meta_cols[3].metric("CamelCase / Leetspeak", meta.get("camelcase_split_count", 0) + meta.get("leetspeak_count", 0))
        st.write(
            "**Jenis Obfuskasi Terdeteksi:** ",
            ", ".join(meta.get("obfuscation_types", [])) or "Tidak ada obfuskasi terdeteksi",
        )


if __name__ == "__main__":
    render_streamlit_app()
