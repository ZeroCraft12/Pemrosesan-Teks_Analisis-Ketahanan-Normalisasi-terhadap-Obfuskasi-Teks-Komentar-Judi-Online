import argparse
import csv
import importlib.util
import json
import math
import os
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.preprocessing import Normalizer


SEED = 42
MODELS = ("tfidf_svm", "tfidf_mlp", "fasttext_bilstm", "indobert")
VARIANTS = ("raw", "normalized")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NORM_PIPELINE_PATH = PROJECT_ROOT / "src" / "02_normalization_pipeline.py"
DEFAULT_GOLD_CSV = PROJECT_ROOT / "data" / "processed" / "gold_standard_labeled.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_SMOKE_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "smoke_test_08"

_NORM_MODULE_CACHE: tuple[int, Any] | None = None

# Heuristic keyword patterns for Error Taxonomy & LDA Bot Modus Interpretation
ANTI_JUDOL_NEGATION_RE = re.compile(
    r"(?i)\b(?:stop|berenti|berhenti|jangan|jgn|anti|blokir|basmi|hapus|laporkan|lapor|"
    r"kominfo|polisi|penipuan|nipu|haram|tobat|korban|hancur|miskin|bahaya|awas|"
    r"bukan|tidak|gak|ga|gk|bot\s+judol|spam\s+judol|judi\s+online|judol)\b"
)
JUDOL_TRIGGER_RE = re.compile(
    r"(?i)\b(?:judol|judi|slot|selot|togel|depo|deposit|wd|jp|maxwin|gacor|"
    r"jackpot|rtp|scatter|rungkad|zeus|pragmatic|situs|bo)\b"
)
ENTITY_WHITELIST_RE = re.compile(
    r"(?i)\b(?:sport77|sports77|liga\s?1|dewa\s+united|ps4|ps5|cr7|lm10|u17|u19|u20|u23|"
    r"mpl14|mpl15|rtx303|win10|win11|office365)\b"
)
SLANG_HIJACK_RE = re.compile(
    r"(?i)\b(?:gacor|menang|max|cuan|hoki|dewa|pulau|berkah|modal|pecah|jp|wd|gas|mantap)\b"
)
BOT_TEMPLATE_FP_RE = re.compile(
    r"(?i)(?:<url>|<user>|https?://|www\.|cek\s+bio|link\s+(?:di\s+)?bio|daftar\s+sekarang|"
    r"auto\s+(?:cair|kaya|win)|pasti\s+(?:cair|bayar)|rekomendasi\s+terbaik)"
)
EMOJI_BURST_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")


def set_global_seed(seed: int = SEED) -> None:
    """Lock Python and NumPy RNG seeds for deterministic execution."""
    random.seed(seed)
    np.random.seed(seed)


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


def get_normalizers() -> tuple[Any, Any]:
    """Return (normalize_raw_minimal, normalize_4layer) loaded via importlib."""
    mod = _load_normalization_module()
    return mod.normalize_raw_minimal, mod.normalize_4layer


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy/Path/NaN values into strict JSON-serializable types."""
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
    """Atomically write JSON with UTF-8 encoding and fsync."""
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


def write_csv_atomic(path: Path | str, df: pd.DataFrame) -> Path:
    """Atomically write DataFrame to UTF-8-SIG CSV."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(target.name + ".tmp")
    df.to_csv(tmp_path, index=False, encoding="utf-8-sig", lineterminator="\n")
    os.replace(tmp_path, target)
    return target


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


def load_positive_judol_subset(
    gold_csv: Path | str,
    profile: str = "lexical",
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Load gold-standard rows labeled 1 and normalize using normalize_4layer."""
    csv_path = Path(gold_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Gold standard CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8-sig", dtype={"comment_id": str})
    if "gold_label" not in df.columns or "raw_text" not in df.columns:
        raise ValueError(f"Gold CSV missing required columns raw_text/gold_label: {csv_path}")

    df = df.copy()
    df["_parsed_label"] = df["gold_label"].map(_parse_binary_label)
    pos_df = df[df["_parsed_label"] == 1].drop(columns=["_parsed_label"]).reset_index(drop=True)

    if max_rows is not None and max_rows > 0 and len(pos_df) > max_rows:
        pos_df = pos_df.iloc[:max_rows].reset_index(drop=True)

    _, normalize_4layer = get_normalizers()
    norm_texts: list[str] = []
    for raw in pos_df["raw_text"].fillna("").astype(str):
        norm_texts.append(str(normalize_4layer(raw, profile=profile, return_meta=False)))

    pos_df["normalized_text"] = norm_texts
    pos_df = pos_df[pos_df["normalized_text"].str.strip() != ""].reset_index(drop=True)
    return pos_df


def _interpret_topic_modus(top_words: list[str]) -> str:
    """Assign a concise Indonesian bot-modus description from top topic keywords."""
    joined = " ".join(w.lower() for w in top_words)
    if any(k in joined for k in ("wd", "depo", "deposit", "cair", "modal", "transfer", "saldo")):
        return "Testimoni Deposit/WD & Pancingan Saldo Cair"
    if any(k in joined for k in ("maxwin", "jp", "jackpot", "scatter", "zeus", "pragmatic", "gacor")):
        return "Hype Kemenangan Slot (Maxwin/JP/Gacor)"
    if any(k in joined for k in ("togel", "angka", "4d", "prediksi", "keluaran", "hk", "sgp")):
        return "Promosi Togel & Prediksi Angka"
    if any(k in joined for k in ("daftar", "link", "bio", "klik", "gabung", "resmi", "promo")):
        return "Ajakan Registrasi & CTA Link Situs"
    return "Spam Merek Situs & Komentar Palsu Umum"


def run_lda_topic_modeling(
    gold_csv: Path | str = DEFAULT_GOLD_CSV,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    k_min: int = 2,
    k_max: int = 8,
    seed: int = SEED,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Run gensim LdaMulticore K sweep (2..8) on positive Judol comments (profile='lexical')."""
    set_global_seed(seed)
    out_root = Path(output_dir)
    metrics_dir = out_root / "metrics"
    figures_dir = out_root / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Lazy imports so local .venv without gensim/pyLDAvis/matplotlib stays clean
    try:
        from gensim.corpora import Dictionary
        from gensim.models import CoherenceModel, LdaMulticore
    except ImportError as exc:
        raise ImportError(
            "gensim is required for Stage 1 (LDA). Run with `--stages clustering,error` locally "
            "or install gensim in Colab/GPU environment."
        ) from exc

    pos_df = load_positive_judol_subset(
        gold_csv,
        profile="lexical",
        max_rows=100 if smoke_test else None,
    )
    if pos_df.empty:
        raise ValueError("No non-empty positive Judol documents found for LDA.")

    tokenized_docs_all = [txt.split() for txt in pos_df["normalized_text"].tolist()]
    raw_texts_all = pos_df["raw_text"].fillna("").astype(str).tolist()
    comment_ids_all = (
        pos_df["comment_id"].astype(str).tolist()
        if "comment_id" in pos_df.columns
        else [f"doc_{i}" for i in range(len(pos_df))]
    )

    dictionary = Dictionary(tokenized_docs_all)
    if len(tokenized_docs_all) >= 20 and not smoke_test:
        dictionary.filter_extremes(no_below=2, no_above=0.85, keep_n=5000)
        if len(dictionary) == 0:
            dictionary = Dictionary(tokenized_docs_all)

    valid_indices = []
    corpus = []
    tokenized_docs = []
    for idx, doc in enumerate(tokenized_docs_all):
        bow = dictionary.doc2bow(doc)
        if bow:
            valid_indices.append(idx)
            corpus.append(bow)
            tokenized_docs.append(doc)

    if not corpus:
        raise ValueError("Empty BoW corpus after dictionary construction.")

    effective_k_min = max(2, int(k_min))
    effective_k_max = min(int(k_max), 3) if smoke_test else int(k_max)
    effective_k_max = max(effective_k_min, effective_k_max)

    workers = 1 if os.name == "nt" else max(1, min(4, (os.cpu_count() or 2) - 1))
    passes = 3 if smoke_test else 10

    sweep_scores: list[dict[str, Any]] = []
    best_model = None
    best_k = effective_k_min
    best_coherence = float("-inf")

    for k in range(effective_k_min, effective_k_max + 1):
        lda = LdaMulticore(
            corpus=corpus,
            id2word=dictionary,
            num_topics=k,
            random_state=seed,
            passes=passes,
            workers=workers,
            chunksize=200,
            per_word_topics=True,
        )
        coherence_model = CoherenceModel(
            model=lda,
            texts=tokenized_docs,
            dictionary=dictionary,
            coherence="c_v",
            processes=1,
        )
        cv = float(coherence_model.get_coherence())
        log_perp = float(lda.log_perplexity(corpus))
        sweep_scores.append(
            {
                "k": k,
                "coherence_cv": round(cv, 6),
                "log_perplexity": round(log_perp, 6),
            }
        )
        if cv > best_coherence:
            best_coherence = cv
            best_k = k
            best_model = lda

    assert best_model is not None

    # Assign dominant topic per document
    dom_topic_docs: dict[int, list[tuple[float, int]]] = {t: [] for t in range(best_k)}
    for local_i, bow in enumerate(corpus):
        doc_topics = best_model.get_document_topics(bow, minimum_probability=0.0)
        if doc_topics:
            top_t, top_p = max(doc_topics, key=lambda x: x[1])
            dom_topic_docs[int(top_t)].append((float(top_p), valid_indices[local_i]))

    total_docs = len(corpus)
    topics_summary: list[dict[str, Any]] = []
    keyword_rows: list[dict[str, Any]] = []

    for topic_id in range(best_k):
        word_probs = best_model.show_topic(topic_id, topn=10)
        top_words = [w for w, _ in word_probs]
        top_weights = [round(float(p), 6) for _, p in word_probs]
        assigned = sorted(dom_topic_docs.get(topic_id, []), key=lambda x: x[0], reverse=True)
        doc_count = len(assigned)
        doc_share = (doc_count / total_docs) if total_docs else 0.0
        sample_raw = raw_texts_all[assigned[0][1]] if assigned else ""
        sample_cid = comment_ids_all[assigned[0][1]] if assigned else ""
        modus = _interpret_topic_modus(top_words)

        topics_summary.append(
            {
                "topic_id": topic_id,
                "top_words": top_words,
                "top_weights": top_weights,
                "dominant_doc_count": doc_count,
                "dominant_doc_share": round(doc_share, 6),
                "modus_interpretation": modus,
                "representative_comment_id": sample_cid,
                "representative_raw_text": sample_raw,
            }
        )
        keyword_rows.append(
            {
                "topic_id": topic_id,
                "k_optimal": best_k,
                "coherence_cv": round(best_coherence, 6),
                "top_10_keywords": ", ".join(top_words),
                "top_10_weights": ", ".join(f"{w:.4f}" for w in top_weights),
                "dominant_doc_count": doc_count,
                "dominant_doc_share": round(doc_share, 6),
                "modus_interpretation": modus,
                "representative_comment_id": sample_cid,
                "representative_raw_text": sample_raw,
            }
        )

    coherence_png_path = figures_dir / "lda_coherence_curve.png"
    pyldavis_html_path = figures_dir / "lda_pyldavis.html"
    figures_status: dict[str, str] = {}

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ks = [item["k"] for item in sweep_scores]
        cvs = [item["coherence_cv"] for item in sweep_scores]
        fig, ax = plt.subplots(figsize=(8, 4.8), dpi=300)
        ax.plot(ks, cvs, marker="o", linewidth=2.2, color="#1f4e79", label="Coherence $C_v$")
        ax.axvline(best_k, color="#c0392b", linestyle="--", linewidth=1.5, label=f"Optimal K={best_k}")
        ax.scatter([best_k], [best_coherence], color="#c0392b", s=80, zorder=5)
        ax.set_title("LDA Topic Coherence ($C_v$) on Positive Judol Comments", fontsize=12, fontweight="bold")
        ax.set_xlabel("Number of Topics (K)")
        ax.set_ylabel("Coherence Score ($C_v$)")
        ax.set_xticks(ks)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(frameon=True)
        fig.tight_layout()
        fig.savefig(coherence_png_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        figures_status["lda_coherence_curve"] = str(coherence_png_path)
    except ImportError:
        figures_status["lda_coherence_curve"] = "skipped_matplotlib_not_installed"

    try:
        import pyLDAvis
        import pyLDAvis.gensim_models as gensimvis

        try:
            vis_data = gensimvis.prepare(best_model, corpus, dictionary, sort_topics=False)
        except Exception:
            vis_data = gensimvis.prepare(best_model, corpus, dictionary, mds="mmds", sort_topics=False)
            pyLDAvis.save_html(vis_data, str(pyldavis_html_path))
        figures_status["lda_pyldavis"] = str(pyldavis_html_path)
    except ImportError:
        figures_status["lda_pyldavis"] = "skipped_pyldavis_not_installed"

    summary_payload = {
        "stage": "lda",
        "seed": seed,
        "smoke_test": smoke_test,
        "gold_csv": str(gold_csv),
        "n_positive_docs": total_docs,
        "vocab_size": len(dictionary),
        "k_range": [effective_k_min, effective_k_max],
        "best_k": best_k,
        "best_coherence_cv": round(best_coherence, 6),
        "sweep_scores": sweep_scores,
        "topics": topics_summary,
        "figures": figures_status,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    summary_json_path = write_json_atomic(metrics_dir / "lda_coherence_summary.json", summary_payload)
    keywords_csv_path = write_csv_atomic(metrics_dir / "lda_top_keywords.csv", pd.DataFrame(keyword_rows))

    summary_payload["artifacts"] = {
        "lda_coherence_summary_json": str(summary_json_path),
        "lda_top_keywords_csv": str(keywords_csv_path),
    }
    return summary_payload


def safe_cluster_metrics(X: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Compute Silhouette and Davies-Bouldin safely across single-cluster/all-noise edge cases."""
    labels_arr = np.asarray(labels)
    non_noise_mask = labels_arr != -1
    n_total = int(len(labels_arr))
    n_noise = int(np.sum(~non_noise_mask))
    non_noise_labels = labels_arr[non_noise_mask]
    unique_clusters = sorted(int(c) for c in np.unique(non_noise_labels))
    n_clusters = len(unique_clusters)

    cluster_sizes = {
        str(int(c)): int(np.sum(labels_arr == c))
        for c in np.unique(labels_arr)
    }

    if n_total == 0 or n_noise == n_total:
        return {
            "n_clusters": 0,
            "n_noise": n_noise,
            "noise_ratio": round(n_noise / max(n_total, 1), 6),
            "silhouette_score": None,
            "davies_bouldin_score": None,
            "cluster_sizes": cluster_sizes,
            "metrics_status": "all_noise",
        }

    if n_clusters < 2:
        return {
            "n_clusters": n_clusters,
            "n_noise": n_noise,
            "noise_ratio": round(n_noise / max(n_total, 1), 6),
            "silhouette_score": None,
            "davies_bouldin_score": None,
            "cluster_sizes": cluster_sizes,
            "metrics_status": "single_cluster",
        }

    n_valid = int(np.sum(non_noise_mask))
    if n_clusters >= n_valid:
        return {
            "n_clusters": n_clusters,
            "n_noise": n_noise,
            "noise_ratio": round(n_noise / max(n_total, 1), 6),
            "silhouette_score": None,
            "davies_bouldin_score": None,
            "cluster_sizes": cluster_sizes,
            "metrics_status": "too_few_samples_for_clusters",
        }

    X_valid = X[non_noise_mask]
    try:
        sil = float(silhouette_score(X_valid, non_noise_labels))
    except Exception:
        sil = None
    try:
        dbi = float(davies_bouldin_score(X_valid, non_noise_labels))
    except Exception:
        dbi = None

    return {
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "noise_ratio": round(n_noise / max(n_total, 1), 6),
        "silhouette_score": round(sil, 6) if sil is not None else None,
        "davies_bouldin_score": round(dbi, 6) if dbi is not None else None,
        "cluster_sizes": cluster_sizes,
        "metrics_status": "ok",
    }


def _extract_top_terms_per_cluster(
    tfidf_matrix: Any,
    feature_names: np.ndarray,
    labels: np.ndarray,
    raw_texts: list[str],
    top_n: int = 8,
) -> list[dict[str, Any]]:
    """Summarize each non-noise cluster with top TF-IDF terms and an example comment."""
    summaries: list[dict[str, Any]] = []
    labels_arr = np.asarray(labels)
    for cid in sorted(int(c) for c in np.unique(labels_arr) if c != -1):
        mask = labels_arr == cid
        size = int(np.sum(mask))
        mean_vec = np.asarray(tfidf_matrix[mask].mean(axis=0)).ravel()
        top_idx = np.argsort(mean_vec)[::-1][:top_n]
        top_terms = [str(feature_names[i]) for i in top_idx if mean_vec[i] > 0]
        first_idx = int(np.flatnonzero(mask)[0])
        summaries.append(
            {
                "cluster_id": cid,
                "size": size,
                "top_terms": top_terms,
                "sample_raw_text": raw_texts[first_idx],
            }
        )
    return summaries


def _evaluate_clustering_space(
    X_dense: np.ndarray,
    tfidf_matrix: Any,
    feature_names: np.ndarray,
    raw_texts: list[str],
    seed: int = SEED,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Compare K-Means, Agglomerative (Ward), and DBSCAN on a vector representation."""
    n_samples = X_dense.shape[0]
    max_k = min(5 if smoke_test else 8, n_samples - 1)
    k_candidates = list(range(2, max(3, max_k + 1)))
    k_candidates = [k for k in k_candidates if 2 <= k < n_samples]
    if not k_candidates:
        raise ValueError(f"Need at least 3 samples for clustering evaluation, got {n_samples}.")

    # 1. K-Means sweep
    kmeans_trials: list[dict[str, Any]] = []
    best_km: dict[str, Any] | None = None
    best_km_labels: np.ndarray | None = None
    for k in k_candidates:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(X_dense)
        metrics = safe_cluster_metrics(X_dense, labels)
        trial = {"k": k, "inertia": round(float(km.inertia_), 6), **metrics}
        kmeans_trials.append(trial)
        sil = trial["silhouette_score"]
        if best_km is None or (
            sil is not None
            and (best_km["silhouette_score"] is None or sil > best_km["silhouette_score"])
        ):
            best_km = trial
            best_km_labels = labels

    assert best_km is not None and best_km_labels is not None

    # 2. Agglomerative Clustering (Ward) sweep + linkage matrix
    ward_trials: list[dict[str, Any]] = []
    best_ward: dict[str, Any] | None = None
    best_ward_labels: np.ndarray | None = None
    for k in k_candidates:
        ward = AgglomerativeClustering(n_clusters=k, linkage="ward")
        labels = ward.fit_predict(X_dense)
        metrics = safe_cluster_metrics(X_dense, labels)
        trial = {"k": k, **metrics}
        ward_trials.append(trial)
        sil = trial["silhouette_score"]
        if best_ward is None or (
            sil is not None
            and (best_ward["silhouette_score"] is None or sil > best_ward["silhouette_score"])
        ):
            best_ward = trial
            best_ward_labels = labels

    assert best_ward is not None and best_ward_labels is not None

    ward_linkage = linkage(X_dense, method="ward")
    try:
        coph_corr, _ = cophenet(ward_linkage, pdist(X_dense))
        coph_corr_val = round(float(coph_corr), 6)
    except Exception:
        coph_corr_val = None

    # 3. DBSCAN sweep (handles single-cluster / all-noise gracefully)
    eps_grid = (0.3, 0.45, 0.6, 0.75, 0.9, 1.1)
    min_samples_grid = [m for m in (2, 3, 5, 10) if m < n_samples] or [2]
    dbscan_trials: list[dict[str, Any]] = []
    best_db: dict[str, Any] | None = None
    best_db_labels: np.ndarray | None = None
    best_db_fallback: dict[str, Any] | None = None
    best_db_fallback_labels: np.ndarray | None = None

    for eps in eps_grid:
        for ms in min_samples_grid:
            db = DBSCAN(eps=eps, min_samples=ms, metric="euclidean")
            labels = db.fit_predict(X_dense)
            metrics = safe_cluster_metrics(X_dense, labels)
            trial = {"eps": eps, "min_samples": ms, **metrics}
            dbscan_trials.append(trial)
            sil = trial["silhouette_score"]
            if sil is not None:
                if best_db is None or sil > best_db["silhouette_score"]:
                    best_db = trial
                    best_db_labels = labels
            elif best_db_fallback is None:
                best_db_fallback = trial
                best_db_fallback_labels = labels

    if best_db is None:
        best_db = best_db_fallback
        best_db_labels = best_db_fallback_labels
    assert best_db is not None and best_db_labels is not None

    algo_scores = {
        "kmeans": best_km.get("silhouette_score"),
        "agglomerative_ward": best_ward.get("silhouette_score"),
        "dbscan": best_db.get("silhouette_score"),
    }
    scored_algos = {k: v for k, v in algo_scores.items() if v is not None}
    best_algo = max(scored_algos, key=lambda k: scored_algos[k]) if scored_algos else None

    return {
        "n_samples": int(n_samples),
        "n_dims": int(X_dense.shape[1]),
        "best_algorithm_by_silhouette": best_algo,
        "kmeans": {
            "best": best_km,
            "trials": kmeans_trials,
            "cluster_profiles": _extract_top_terms_per_cluster(
                tfidf_matrix, feature_names, best_km_labels, raw_texts
            ),
        },
        "agglomerative_ward": {
            "best": best_ward,
            "trials": ward_trials,
            "cophenetic_correlation": coph_corr_val,
            "cluster_profiles": _extract_top_terms_per_cluster(
                tfidf_matrix, feature_names, best_ward_labels, raw_texts
            ),
        },
        "dbscan": {
            "best": best_db,
            "n_valid_configs": sum(1 for t in dbscan_trials if t["silhouette_score"] is not None),
            "n_configs_tested": len(dbscan_trials),
            "cluster_profiles": _extract_top_terms_per_cluster(
                tfidf_matrix, feature_names, best_db_labels, raw_texts
            ),
        },
        "_labels_for_plot": {
            "kmeans": best_km_labels,
            "agglomerative_ward": best_ward_labels,
            "dbscan": best_db_labels,
            "ward_linkage": ward_linkage,
        },
    }


def _plot_clustering_figures(
    X_dense: np.ndarray,
    space_res: dict[str, Any],
    figures_dir: Path,
    seed: int = SEED,
) -> dict[str, str]:
    """Generate 300 DPI cluster projection and Ward dendrogram PNGs when matplotlib exists."""
    figures_status: dict[str, str] = {}
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scipy.cluster.hierarchy import dendrogram
    except ImportError:
        return {
            "clustering_projection": "skipped_matplotlib_not_installed",
            "clustering_ward_dendrogram": "skipped_matplotlib_not_installed",
        }

    plot_data = space_res["_labels_for_plot"]
    # 2D projection (prefer UMAP if installed, else PCA/SVD 2D)
    proj_method = "PCA-2D"
    if X_dense.shape[1] >= 2:
        try:
            import umap  # type: ignore[import-not-found]

            reducer = umap.UMAP(n_components=2, random_state=seed, n_neighbors=min(15, X_dense.shape[0] - 1))
            coords_2d = reducer.fit_transform(X_dense)
            proj_method = "UMAP-2D"
        except ImportError:
            svd2 = TruncatedSVD(n_components=2, random_state=seed)
            coords_2d = svd2.fit_transform(X_dense)
            proj_method = "SVD-2D"
    else:
        coords_2d = np.column_stack([X_dense[:, 0], np.zeros(X_dense.shape[0])])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=300)
    titles = [
        ("kmeans", f"K-Means (k={space_res['kmeans']['best']['k']})"),
        ("agglomerative_ward", f"Ward (k={space_res['agglomerative_ward']['best']['k']})"),
        ("dbscan", f"DBSCAN (clusters={space_res['dbscan']['best']['n_clusters']})"),
    ]
    for ax, (key, title) in zip(axes, titles):
        labels = np.asarray(plot_data[key])
        unique_lbls = sorted(int(c) for c in np.unique(labels))
        for cid in unique_lbls:
            mask = labels == cid
            lbl_name = "Noise (-1)" if cid == -1 else f"C{cid}"
            marker = "x" if cid == -1 else "o"
            alpha = 0.45 if cid == -1 else 0.78
            ax.scatter(
                coords_2d[mask, 0],
                coords_2d[mask, 1],
                label=lbl_name,
                s=18,
                marker=marker,
                alpha=alpha,
            )
        sil = space_res[key]["best"]["silhouette_score"]
        sil_str = f"{sil:.3f}" if sil is not None else "N/A"
        ax.set_title(f"{title}\nSil={sil_str}", fontsize=10, fontweight="bold")
        ax.set_xlabel(f"{proj_method} Dim 1", fontsize=8)
        ax.set_ylabel(f"{proj_method} Dim 2", fontsize=8)
        ax.legend(fontsize=7, loc="best", frameon=True)
        ax.grid(True, linestyle=":", alpha=0.4)

    fig.suptitle("Positive Judol Text Clustering Comparison (TF-IDF + SVD)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    proj_png = figures_dir / "clustering_projection.png"
    fig.savefig(proj_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    figures_status["clustering_projection"] = str(proj_png)

    fig2, ax2 = plt.subplots(figsize=(10, 4.8), dpi=300)
    dendrogram(
        plot_data["ward_linkage"],
        truncate_mode="lastp",
        p=30,
        leaf_rotation=45.0,
        leaf_font_size=8.0,
        show_contracted=True,
        ax=ax2,
    )
    ax2.set_title("Agglomerative Clustering (Ward) Truncated Dendrogram (Last 30 Merges)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Cluster / Sample Count")
    ax2.set_ylabel("Ward Distance")
    fig2.tight_layout()
    dendro_png = figures_dir / "clustering_ward_dendrogram.png"
    fig2.savefig(dendro_png, dpi=300, bbox_inches="tight")
    plt.close(fig2)
    figures_status["clustering_ward_dendrogram"] = str(dendro_png)
    return figures_status


def run_text_clustering(
    gold_csv: Path | str = DEFAULT_GOLD_CSV,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    models_dir: Path | str | None = None,
    seed: int = SEED,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Compare K-Means, Agglomerative(ward), and DBSCAN on positive Judol texts."""
    set_global_seed(seed)
    out_root = Path(output_dir)
    metrics_dir = out_root / "metrics"
    figures_dir = out_root / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    pos_df = load_positive_judol_subset(
        gold_csv,
        profile="lexical",
        max_rows=150 if smoke_test else None,
    )
    if len(pos_df) < 3:
        raise ValueError(f"Need at least 3 positive documents for clustering, got {len(pos_df)}.")

    texts = pos_df["normalized_text"].tolist()
    raw_texts = pos_df["raw_text"].fillna("").astype(str).tolist()

    # 1. TF-IDF + TruncatedSVD(n_components=min(50, n_features-1), random_state=42)
    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        smooth_idf=True,
        sublinear_tf=True,
        max_features=5000,
    )
    tfidf_mat = vectorizer.fit_transform(texts)
    n_samples, n_features = tfidf_mat.shape
    feature_names = vectorizer.get_feature_names_out()

    if n_features <= 1:
        X_tfidf_svd = tfidf_mat.toarray().astype(np.float64)
    else:
        n_comp = min(50, n_features - 1, max(1, n_samples - 1))
        svd = TruncatedSVD(n_components=n_comp, random_state=seed)
        X_reduced = svd.fit_transform(tfidf_mat)
        X_tfidf_svd = Normalizer(copy=False).fit_transform(X_reduced)

    tfidf_space = _evaluate_clustering_space(
        X_dense=X_tfidf_svd,
        tfidf_matrix=tfidf_mat,
        feature_names=feature_names,
        raw_texts=raw_texts,
        seed=seed,
        smoke_test=smoke_test,
    )
    figures_status = _plot_clustering_figures(X_tfidf_svd, tfidf_space, figures_dir, seed=seed)
    tfidf_space.pop("_labels_for_plot", None)

    representations: dict[str, Any] = {"tfidf_svd": tfidf_space}

    # 2. Optional FastText mean vectors when fasttext_normalized.model exists
    candidate_model_dirs = [
        Path(models_dir) if models_dir is not None else None,
        out_root / "models",
        PROJECT_ROOT / "outputs" / "models",
    ]
    ft_model_path = next(
        (d / "fasttext_normalized.model" for d in candidate_model_dirs if d is not None and (d / "fasttext_normalized.model").exists()),
        None,
    )
    if ft_model_path is None:
        representations["fasttext_mean"] = {
            "status": "skipped_model_not_found",
            "expected_filename": "fasttext_normalized.model",
        }
    else:
        try:
            from gensim.models import FastText

            ft_model = FastText.load(str(ft_model_path))
            _, normalize_4layer = get_normalizers()
            vecs: list[np.ndarray] = []
            dim = ft_model.wv.vector_size
            for raw in raw_texts:
                toks = str(normalize_4layer(raw, profile="neural", return_meta=False)).split()
                word_vecs = [ft_model.wv[t] for t in toks if t in ft_model.wv]
                if word_vecs:
                    vecs.append(np.mean(word_vecs, axis=0))
                else:
                    vecs.append(np.zeros(dim, dtype=np.float32))
            X_ft = Normalizer(copy=False).fit_transform(np.vstack(vecs))
            ft_space = _evaluate_clustering_space(
                X_dense=X_ft,
                tfidf_matrix=tfidf_mat,
                feature_names=feature_names,
                raw_texts=raw_texts,
                seed=seed,
                smoke_test=smoke_test,
            )
            ft_space.pop("_labels_for_plot", None)
            ft_space["status"] = "ok"
            ft_space["model_path"] = str(ft_model_path)
            representations["fasttext_mean"] = ft_space
        except ImportError:
            representations["fasttext_mean"] = {
                "status": "skipped_gensim_not_installed",
                "model_path": str(ft_model_path),
            }

    payload = {
        "stage": "clustering",
        "seed": seed,
        "smoke_test": smoke_test,
        "gold_csv": str(gold_csv),
        "n_positive_docs": int(n_samples),
        "tfidf_vocab_size": int(n_features),
        "representations": representations,
        "figures": figures_status,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    comp_path = write_json_atomic(metrics_dir / "clustering_comparison.json", payload)
    payload["artifact_path"] = str(comp_path)
    return payload


def _compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute full classification metric bundle safely on binary predictions."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = np.asarray(y_pred, dtype=int)

    mcc = float(matthews_corrcoef(y_true, y_pred))
    f1_pos = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))

    unique_labels = set(np.unique(y_true).tolist())
    if len(unique_labels) >= 2:
        pr_auc: float | None = float(average_precision_score(y_true, y_prob))
        roc_auc: float | None = float(roc_auc_score(y_true, y_prob))
    else:
        pr_auc = None
        roc_auc = None

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    return {
        "mcc": mcc,
        "f1_pos": f1_pos,
        "f1_macro": f1_macro,
        "precision_pos": prec,
        "recall_pos": rec,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
    }


def _extract_stat_from_summary(summary_dict: dict[str, Any], key_aliases: tuple[str, ...]) -> tuple[float | None, float | None]:
    """Read (mean, std) from either nested {'mcc': {'mean': ..., 'std': ...}} or flat {'mcc_mean': ...}."""
    for alias in key_aliases:
        val = summary_dict.get(alias)
        if isinstance(val, dict):
            m = val.get("mean")
            s = val.get("std")
            return (float(m) if m is not None else None, float(s) if s is not None else None)
        if f"{alias}_mean" in summary_dict:
            m = summary_dict.get(f"{alias}_mean")
            s = summary_dict.get(f"{alias}_std")
            return (float(m) if m is not None else None, float(s) if s is not None else None)
    return (None, None)


def _format_mean_sd(mean_val: float | None, std_val: float | None) -> str:
    if mean_val is None:
        return ""
    if std_val is None:
        return f"{mean_val:.4f}"
    return f"{mean_val:.4f} +/- {std_val:.4f}"


def assign_error_taxonomy(
    raw_text: str,
    normalized_text: str,
    y_true: int,
    y_pred: int,
    sampling_bucket: str,
    meta: dict[str, Any],
) -> tuple[str, list[str]]:
    """Assign primary + full taxonomy tags for an FP or FN misclassification row."""
    raw = raw_text or ""
    norm = normalized_text or ""
    combined = f"{raw} {norm}"
    tags: list[str] = []

    if y_true == 0 and y_pred == 1:
        # False Positive taxonomy
        if ANTI_JUDOL_NEGATION_RE.search(combined) and (
            JUDOL_TRIGGER_RE.search(combined) or "judol" in combined.lower() or "judi" in combined.lower()
        ):
            tags.append("anti_judol_negation")
        if ENTITY_WHITELIST_RE.search(combined):
            tags.append("entity_whitelist")
        emoji_count = len(EMOJI_BURST_RE.findall(raw))
        if BOT_TEMPLATE_FP_RE.search(combined) or emoji_count >= 3:
            tags.append("bot_template_fp")
        if sampling_bucket == "hard_negative" or SLANG_HIJACK_RE.search(combined):
            tags.append("slang_hard_negative")
        if meta.get("has_obfuscation"):
            tags.append("unicode_style_benign")
        if not tags:
            tags.append("other_fp")
        return tags[0], tags

    # False Negative taxonomy (y_true == 1 and y_pred == 0)
    word_count = len(norm.split()) if norm.strip() else len(raw.split())
    if meta.get("has_obfuscation") or meta.get("zero_width_count", 0) > 0:
        tags.append("obfuscated_fn")
    if word_count <= 4 or len(raw.strip()) <= 25:
        tags.append("short_text_fn")
    if not tags:
        tags.append("implicit_context_fn")
    return tags[0], tags


def _resolve_metrics_dir(metrics_dir: Path | str | None, out_root: Path) -> Path:
    if metrics_dir is not None:
        return Path(metrics_dir)
    out_metrics = out_root / "metrics"
    if out_metrics.exists() and (
        list(out_metrics.glob("oof_*.csv")) or list(out_metrics.glob("eval_*.json"))
    ):
        return out_metrics
    return PROJECT_ROOT / "outputs" / "metrics"


def run_error_and_ablation_analysis(
    gold_csv: Path | str = DEFAULT_GOLD_CSV,
    metrics_dir: Path | str | None = None,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    seed: int = SEED,
) -> dict[str, Any]:
    """Aggregate 2x3/2x4 ablation metrics and build FP/FN error taxonomy report."""
    set_global_seed(seed)
    out_root = Path(output_dir)
    src_metrics_dir = _resolve_metrics_dir(metrics_dir, out_root)
    out_metrics_dir = out_root / "metrics"
    out_figures_dir = out_root / "figures"
    out_metrics_dir.mkdir(parents=True, exist_ok=True)
    out_figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Collect all available (model, variant) eval JSONs and OOF CSVs
    ablation_rows: list[dict[str, Any]] = []
    oof_frames: list[tuple[str, str, pd.DataFrame]] = []

    for model_name in MODELS:
        for variant in VARIANTS:
            eval_path = src_metrics_dir / f"eval_{model_name}_{variant}.json"
            oof_path = src_metrics_dir / f"oof_{model_name}_{variant}.csv"
            if not eval_path.exists() and not oof_path.exists():
                continue

            eval_data: dict[str, Any] = {}
            if eval_path.exists():
                eval_data = json.loads(eval_path.read_text(encoding="utf-8"))

            oof_df: pd.DataFrame | None = None
            if oof_path.exists():
                oof_df = pd.read_csv(oof_path, encoding="utf-8-sig", dtype={"comment_id": str})
                oof_frames.append((model_name, variant, oof_df))

            # Derive fold metrics either from eval_json or directly from oof_df
            fold_metrics_list: list[dict[str, Any]] = list(eval_data.get("per_fold") or [])
            if not fold_metrics_list and oof_df is not None and not oof_df.empty:
                for fold_id, g in oof_df.groupby("fold"):
                    fm = _compute_binary_metrics(
                        g["y_true"].to_numpy(),
                        g["y_prob"].to_numpy(),
                        g["y_pred"].to_numpy(),
                    )
                    fm["fold"] = int(fold_id)
                    fold_metrics_list.append(fm)

            summary_ms = eval_data.get("summary_mean_std") or {}

            def _get_metric_mean_std(aliases: tuple[str, ...]) -> tuple[float | None, float | None]:
                m, s = _extract_stat_from_summary(summary_ms, aliases)
                if m is not None:
                    return m, s
                vals = []
                for fm in fold_metrics_list:
                    for alias in aliases:
                        if alias in fm and fm[alias] is not None:
                            vals.append(float(fm[alias]))
                            break
                if not vals:
                    return None, None
                arr = np.asarray(vals, dtype=float)
                return float(np.mean(arr)), float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0

            mcc_m, mcc_s = _get_metric_mean_std(("mcc",))
            f1_pos_m, f1_pos_s = _get_metric_mean_std(("f1_pos", "f1"))
            f1_mac_m, f1_mac_s = _get_metric_mean_std(("f1_macro",))
            prec_m, prec_s = _get_metric_mean_std(("precision_pos", "precision"))
            rec_m, rec_s = _get_metric_mean_std(("recall_pos", "recall"))
            pr_m, pr_s = _get_metric_mean_std(("pr_auc",))
            roc_m, roc_s = _get_metric_mean_std(("roc_auc",))

            oof_overall = eval_data.get("oof_overall") or {}
            if not oof_overall and oof_df is not None and not oof_df.empty:
                oof_overall = _compute_binary_metrics(
                    oof_df["y_true"].to_numpy(),
                    oof_df["y_prob"].to_numpy(),
                    oof_df["y_pred"].to_numpy(),
                )

            extra = eval_data.get("extra") or {}
            ablation_rows.append(
                {
                    "model": model_name,
                    "variant": variant,
                    "n_folds": len(fold_metrics_list),
                    "n_samples": int(len(oof_df)) if oof_df is not None else int(eval_data.get("n_samples", 0)),
                    "mcc_mean": round(mcc_m, 6) if mcc_m is not None else None,
                    "mcc_std": round(mcc_s, 6) if mcc_s is not None else None,
                    "mcc_mean_sd": _format_mean_sd(mcc_m, mcc_s),
                    "f1_pos_mean": round(f1_pos_m, 6) if f1_pos_m is not None else None,
                    "f1_pos_std": round(f1_pos_s, 6) if f1_pos_s is not None else None,
                    "f1_pos_mean_sd": _format_mean_sd(f1_pos_m, f1_pos_s),
                    "f1_macro_mean": round(f1_mac_m, 6) if f1_mac_m is not None else None,
                    "f1_macro_std": round(f1_mac_s, 6) if f1_mac_s is not None else None,
                    "precision_mean": round(prec_m, 6) if prec_m is not None else None,
                    "precision_std": round(prec_s, 6) if prec_s is not None else None,
                    "precision_mean_sd": _format_mean_sd(prec_m, prec_s),
                    "recall_mean": round(rec_m, 6) if rec_m is not None else None,
                    "recall_std": round(rec_s, 6) if rec_s is not None else None,
                    "recall_mean_sd": _format_mean_sd(rec_m, rec_s),
                    "pr_auc_mean": round(pr_m, 6) if pr_m is not None else None,
                    "pr_auc_std": round(pr_s, 6) if pr_s is not None else None,
                    "pr_auc_mean_sd": _format_mean_sd(pr_m, pr_s),
                    "roc_auc_mean": round(roc_m, 6) if roc_m is not None else None,
                    "roc_auc_std": round(roc_s, 6) if roc_s is not None else None,
                    "oof_mcc": round(float(oof_overall["mcc"]), 6) if oof_overall.get("mcc") is not None else None,
                    "oof_f1_pos": round(float(oof_overall.get("f1_pos", oof_overall.get("f1"))), 6)
                    if (oof_overall.get("f1_pos") is not None or oof_overall.get("f1") is not None)
                    else None,
                    "oof_precision": round(float(oof_overall.get("precision_pos", oof_overall.get("precision"))), 6)
                    if (oof_overall.get("precision_pos") is not None or oof_overall.get("precision") is not None)
                    else None,
                    "oof_recall": round(float(oof_overall.get("recall_pos", oof_overall.get("recall"))), 6)
                    if (oof_overall.get("recall_pos") is not None or oof_overall.get("recall") is not None)
                    else None,
                    "oof_pr_auc": round(float(oof_overall["pr_auc"]), 6) if oof_overall.get("pr_auc") is not None else None,
                    "delta_mcc": None,
                    "delta_f1": None,
                    "unk_token_rate": extra.get("unk_token_rate"),
                }
            )

    # Compute delta_mcc and delta_f1 (normalized - raw) per model
    by_model_variant = {(r["model"], r["variant"]): r for r in ablation_rows}
    for model_name in MODELS:
        raw_row = by_model_variant.get((model_name, "raw"))
        norm_row = by_model_variant.get((model_name, "normalized"))
        if raw_row and norm_row:
            if raw_row["mcc_mean"] is not None and norm_row["mcc_mean"] is not None:
                norm_row["delta_mcc"] = round(norm_row["mcc_mean"] - raw_row["mcc_mean"], 6)
            if raw_row["f1_pos_mean"] is not None and norm_row["f1_pos_mean"] is not None:
                norm_row["delta_f1"] = round(norm_row["f1_pos_mean"] - raw_row["f1_pos_mean"], 6)

    ablation_columns = [
        "model",
        "variant",
        "n_folds",
        "n_samples",
        "mcc_mean",
        "mcc_std",
        "mcc_mean_sd",
        "f1_pos_mean",
        "f1_pos_std",
        "f1_pos_mean_sd",
        "f1_macro_mean",
        "f1_macro_std",
        "precision_mean",
        "precision_std",
        "precision_mean_sd",
        "recall_mean",
        "recall_std",
        "recall_mean_sd",
        "pr_auc_mean",
        "pr_auc_std",
        "pr_auc_mean_sd",
        "roc_auc_mean",
        "roc_auc_std",
        "oof_mcc",
        "oof_f1_pos",
        "oof_precision",
        "oof_recall",
        "oof_pr_auc",
        "delta_mcc",
        "delta_f1",
        "unk_token_rate",
    ]
    ablation_df = pd.DataFrame(ablation_rows, columns=ablation_columns)
    ablation_csv_path = write_csv_atomic(out_metrics_dir / "ablation_summary_table.csv", ablation_df)

    # 2. Error Analysis (join OOF FP/FN rows with gold_standard_labeled.csv raw_text)
    gold_path = Path(gold_csv)
    gold_lookup: dict[str, dict[str, str]] = {}
    if gold_path.exists():
        gold_df = pd.read_csv(gold_path, encoding="utf-8-sig", dtype={"comment_id": str})
        for _, row in gold_df.iterrows():
            cid = str(row.get("comment_id", ""))
            if cid:
                gold_lookup[cid] = {
                    "raw_text": "" if pd.isna(row.get("raw_text")) else str(row.get("raw_text")),
                    "domain_category": "" if pd.isna(row.get("domain_category")) else str(row.get("domain_category")),
                    "sampling_bucket": "" if pd.isna(row.get("sampling_bucket")) else str(row.get("sampling_bucket")),
                }

    _, normalize_4layer = get_normalizers()
    meta_cache: dict[str, dict[str, Any]] = {}
    error_rows: list[dict[str, Any]] = []
    taxonomy_counts: Counter[tuple[str, str, str, str]] = Counter()

    for model_name, variant, oof_df in oof_frames:
        if oof_df.empty:
            continue
        err_df = oof_df[oof_df["y_true"].astype(int) != oof_df["y_pred"].astype(int)]
        for _, r in err_df.iterrows():
            cid = str(r.get("comment_id", ""))
            gold_info = gold_lookup.get(cid, {})
            raw_text = gold_info.get("raw_text", "")
            if not raw_text and "raw_text" in r and not pd.isna(r["raw_text"]):
                raw_text = str(r["raw_text"])

            domain_cat = (
                str(r["domain_category"])
                if "domain_category" in r and not pd.isna(r["domain_category"])
                else gold_info.get("domain_category", "")
            )
            bucket = (
                str(r["sampling_bucket"])
                if "sampling_bucket" in r and not pd.isna(r["sampling_bucket"])
                else gold_info.get("sampling_bucket", "")
            )

            if raw_text not in meta_cache:
                meta_res = normalize_4layer(raw_text, profile="neural", return_meta=True)
                assert isinstance(meta_res, dict)
                meta_cache[raw_text] = meta_res
            meta = meta_cache[raw_text]
            norm_text = str(meta.get("normalized_text", ""))

            y_true = int(r["y_true"])
            y_pred = int(r["y_pred"])
            error_type = "FP" if (y_true == 0 and y_pred == 1) else "FN"
            primary_tag, all_tags = assign_error_taxonomy(
                raw_text=raw_text,
                normalized_text=norm_text,
                y_true=y_true,
                y_pred=y_pred,
                sampling_bucket=bucket,
                meta=meta,
            )
            taxonomy_counts[(model_name, variant, error_type, primary_tag)] += 1

            obf_types = meta.get("obfuscation_types", [])
            error_rows.append(
                {
                    "model": model_name,
                    "variant": variant,
                    "comment_id": cid,
                    "fold": int(r["fold"]),
                    "y_true": y_true,
                    "y_prob": round(float(r["y_prob"]), 6),
                    "y_pred": y_pred,
                    "error_type": error_type,
                    "error_taxonomy": primary_tag,
                    "all_taxonomy_tags": "|".join(all_tags),
                    "domain_category": domain_cat,
                    "sampling_bucket": bucket,
                    "raw_text": raw_text,
                    "normalized_text": norm_text,
                    "has_obfuscation": bool(meta.get("has_obfuscation", False)),
                    "obfuscation_types": "|".join(obf_types),
                    "word_count": len(norm_text.split()) if norm_text.strip() else 0,
                    "char_count": len(raw_text),
                }
            )

    error_columns = [
        "model",
        "variant",
        "comment_id",
        "fold",
        "y_true",
        "y_prob",
        "y_pred",
        "error_type",
        "error_taxonomy",
        "all_taxonomy_tags",
        "domain_category",
        "sampling_bucket",
        "raw_text",
        "normalized_text",
        "has_obfuscation",
        "obfuscation_types",
        "word_count",
        "char_count",
    ]
    error_df = pd.DataFrame(error_rows, columns=error_columns)
    error_csv_path = write_csv_atomic(out_metrics_dir / "error_analysis_report.csv", error_df)

    # Optional 300 DPI ablation bar chart if matplotlib installed
    ablation_fig_status = "skipped_matplotlib_not_installed"
    if not ablation_df.empty:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            models_present = [m for m in MODELS if m in ablation_df["model"].values]
            x = np.arange(len(models_present))
            width = 0.35
            raw_mccs = [
                float(ablation_df[(ablation_df["model"] == m) & (ablation_df["variant"] == "raw")]["mcc_mean"].iloc[0])
                if not ablation_df[(ablation_df["model"] == m) & (ablation_df["variant"] == "raw")].empty
                else 0.0
                for m in models_present
            ]
            norm_mccs = [
                float(ablation_df[(ablation_df["model"] == m) & (ablation_df["variant"] == "normalized")]["mcc_mean"].iloc[0])
                if not ablation_df[(ablation_df["model"] == m) & (ablation_df["variant"] == "normalized")].empty
                else 0.0
                for m in models_present
            ]
            fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
            ax.bar(x - width / 2, raw_mccs, width, label="Raw (Minimal)", color="#95a5a6")
            ax.bar(x + width / 2, norm_mccs, width, label="4-Layer Normalized", color="#1f618d")
            ax.set_ylabel("Mean MCC (5-Fold CV)")
            ax.set_title("2x3 Ablation: Raw vs 4-Layer Normalized MCC", fontsize=12, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(models_present)
            ax.set_ylim(0.0, 1.05)
            ax.grid(axis="y", linestyle=":", alpha=0.5)
            ax.legend()
            fig.tight_layout()
            fig_path = out_figures_dir / "ablation_mcc_f1_comparison.png"
            fig.savefig(fig_path, dpi=300, bbox_inches="tight")
            plt.close(fig)
            ablation_fig_status = str(fig_path)
        except ImportError:
            ablation_fig_status = "skipped_matplotlib_not_installed"

    taxonomy_breakdown = [
        {
            "model": m,
            "variant": v,
            "error_type": et,
            "error_taxonomy": tag,
            "count": count,
        }
        for (m, v, et, tag), count in sorted(taxonomy_counts.items())
    ]

    summary_payload = {
        "stage": "error",
        "seed": seed,
        "source_metrics_dir": str(src_metrics_dir),
        "gold_csv": str(gold_csv),
        "n_ablation_entries": len(ablation_rows),
        "ablation_entries": ablation_rows,
        "total_error_rows": len(error_rows),
        "taxonomy_breakdown": taxonomy_breakdown,
        "ablation_figure": ablation_fig_status,
        "artifacts": {
            "ablation_summary_table_csv": str(ablation_csv_path),
            "error_analysis_report_csv": str(error_csv_path),
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json_atomic(out_metrics_dir / "error_analysis_summary.json", summary_payload)
    return summary_payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 6 Downstream Analysis: LDA Topic Modeling, Text Clustering, Ablation & Error Analysis."
    )
    parser.add_argument(
        "--stages",
        type=str,
        default="lda,clustering,error",
        help="Comma-separated stages to run from {lda, clustering, error} or 'all' (default: lda,clustering,error).",
    )
    parser.add_argument(
        "--gold-csv",
        type=Path,
        default=DEFAULT_GOLD_CSV,
        help="Path to gold_standard_labeled.csv",
    )
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=None,
        help="Directory containing oof_{model}_{variant}.csv and eval_{model}_{variant}.json (default: auto).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Optional directory containing fasttext_normalized.model",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Root output directory for metrics/ and figures/ (default: outputs/, or outputs/smoke_test_08 under --smoke-test).",
    )
    parser.add_argument("--k-min", type=int, default=2, help="Minimum LDA topic count K (default: 2)")
    parser.add_argument("--k-max", type=int, default=8, help="Maximum LDA topic count K (default: 8)")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed (default: 42)")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run lightweight smoke test without overwriting production outputs/.",
    )
    return parser


def parse_stages(stages_arg: str) -> list[str]:
    valid = ("lda", "clustering", "error")
    raw = [s.strip().lower() for s in stages_arg.split(",") if s.strip()]
    if not raw or raw == ["all"]:
        return list(valid)
    unknown = [s for s in raw if s not in valid]
    if unknown:
        raise ValueError(f"Unknown stage(s): {unknown}. Valid choices: {list(valid)}")
    # Preserve canonical order without duplicates
    return [s for s in valid if s in raw]


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    stages = parse_stages(args.stages)

    if args.output_dir is not None:
        output_dir = Path(args.output_dir)
    elif args.smoke_test:
        output_dir = DEFAULT_SMOKE_OUTPUT_DIR
    else:
        output_dir = DEFAULT_OUTPUT_DIR

    results: dict[str, Any] = {}
    if "lda" in stages:
        results["lda"] = run_lda_topic_modeling(
            gold_csv=args.gold_csv,
            output_dir=output_dir,
            k_min=args.k_min,
            k_max=args.k_max,
            seed=args.seed,
            smoke_test=args.smoke_test,
        )
    if "clustering" in stages:
        results["clustering"] = run_text_clustering(
            gold_csv=args.gold_csv,
            output_dir=output_dir,
            models_dir=args.models_dir,
            seed=args.seed,
            smoke_test=args.smoke_test,
        )
    if "error" in stages:
        results["error"] = run_error_and_ablation_analysis(
            gold_csv=args.gold_csv,
            metrics_dir=args.metrics_dir,
            output_dir=output_dir,
            seed=args.seed,
        )

    print(
        f"Completed stages={stages} -> output_dir={output_dir} "
        f"(ablation_entries={results.get('error', {}).get('n_ablation_entries', 'N/A')}, "
        f"errors={results.get('error', {}).get('total_error_rows', 'N/A')})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
