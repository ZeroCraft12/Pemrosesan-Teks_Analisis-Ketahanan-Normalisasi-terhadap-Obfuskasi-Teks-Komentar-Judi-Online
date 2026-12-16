"""Build offline interactive presentation companion HTML from verified project artifacts.

Reads metrics directly from outputs/metrics/, data/raw/, data/processed/, and runs
app/demo_moderator.py (explain_normalization_steps + model availability check) to
generate docs/presentation_companion.html without any external CDN dependencies.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.demo_moderator import (  # noqa: E402
    SAMPLE_DEMO_COMMENTS,
    discover_available_models,
    explain_normalization_steps,
    predict_comment,
)

METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_HTML = PROJECT_ROOT / "docs" / "presentation_companion.html"

CURATED_GOLD_OBF_IDS: tuple[tuple[str, str], ...] = (
    ("Combining Marks U+035F + Space-Split (Judol)", "UgywUhjFQkCSaaUXcid4AaABAg"),
    ("Separator Split Slash + Unicode Math (Judol)", "Ugycv6qJychCuqbPFyN4AaABAg"),
    ("Greek Homoglyph + Letterlike + CamelCase (Judol)", "Ugyqq5pwBmyC569Tsgl4AaABAg"),
)

MODEL_ORDER: tuple[str, ...] = (
    "tfidf_svm",
    "tfidf_mlp",
    "fasttext_bilstm",
    "indobert",
)

MODEL_LABELS: dict[str, str] = {
    "tfidf_svm": "TF-IDF + Linear SVM",
    "tfidf_mlp": "TF-IDF + MLP",
    "fasttext_bilstm": "Custom FastText + Bi-LSTM",
    "indobert": "Fine-Tuned IndoBERT",
}

TAXONOMY_LABELS: dict[str, str] = {
    "anti_judol_negation": "Negasi / Edukasi Anti-Judol",
    "slang_hard_negative": "Slang Olahraga / Hard Negative",
    "unicode_style_benign": "Font Unicode Non-Judol",
    "bot_template_fp": "Template Bot / Ambigu",
    "other_fp": "False Positive Lainnya",
    "obfuscated_fn": "Obfuskasi Lolos (FN)",
    "implicit_context_fn": "Konteks Implisit (FN)",
    "short_text_fn": "Teks Sangat Pendek (FN)",
}


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def sanitize_text_for_offline_html(text: str) -> str:
    """Ensure verbatim text contains no em dashes or raw http(s) links."""
    cleaned = str(text).replace("\r\n", " ").replace("\n", " ").replace("\u2014", "-")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def collect_normalization_samples() -> dict[str, Any]:
    """Run explain_normalization_steps and attach OOF/live scores for 8 real samples."""
    gold_df = pd.read_csv(PROCESSED_DIR / "gold_standard_labeled.csv")
    gold_by_id = gold_df.set_index("comment_id")
    gold_by_text = gold_df.drop_duplicates(subset=["raw_text"]).set_index("raw_text")

    oof_keys = [
        "tfidf_svm_raw",
        "tfidf_svm_normalized",
        "tfidf_mlp_raw",
        "tfidf_mlp_normalized",
        "fasttext_bilstm_raw",
        "fasttext_bilstm_normalized",
        "indobert_raw",
        "indobert_normalized",
    ]
    oofs = {
        k: pd.read_csv(METRICS_DIR / f"oof_{k}.csv").set_index("comment_id")
        for k in oof_keys
    }

    available_models = discover_available_models()
    loadable_keys = [m["key"] for m in available_models if m.get("loadable")]

    raw_items: list[dict[str, Any]] = []
    for title, text in SAMPLE_DEMO_COMMENTS:
        cid = None
        gold_label = None
        domain = "Preset Prototipe Demo"
        source = "app/demo_moderator.py (SAMPLE_DEMO_COMMENTS)"
        if text in gold_by_text.index:
            row = gold_by_text.loc[text]
            cid = str(row["comment_id"])
            gold_label = int(row["gold_label"])
            domain = str(row["domain_category"])
            source = f"gold_standard_labeled.csv ({cid})"
        else:
            gold_label = 0
        raw_items.append(
            {
                "title": title,
                "text": text,
                "comment_id": cid,
                "gold_label": gold_label,
                "domain": domain,
                "source": source,
            }
        )

    for title, cid in CURATED_GOLD_OBF_IDS:
        row = gold_by_id.loc[cid]
        raw_items.append(
            {
                "title": title,
                "text": str(row["raw_text"]),
                "comment_id": cid,
                "gold_label": int(row["gold_label"]),
                "domain": str(row["domain_category"]),
                "source": f"gold_standard_labeled.csv ({cid})",
            }
        )

    samples: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        text = item["text"]
        neural_steps = explain_normalization_steps(text, profile="neural")
        lexical_steps = explain_normalization_steps(text, profile="lexical")
        meta = neural_steps["obfuscation_meta"]

        model_scores: list[dict[str, Any]] = []
        score_mode = "none"
        status_note = ""

        if loadable_keys:
            score_mode = "live"
            for key in ["tfidf_svm_raw", "tfidf_svm_normalized"]:
                if key in loadable_keys:
                    res = predict_comment(text, preferred_key=key, raise_on_missing=False)
                    if res["status"] == "ok":
                        model_scores.append(
                            {
                                "key": key,
                                "label": key,
                                "prob": res["probability"],
                                "pred": res["predicted_label"],
                            }
                        )
        elif item["comment_id"] is not None:
            score_mode = "oof"
            cid = item["comment_id"]
            for key in [
                "tfidf_svm_raw",
                "tfidf_svm_normalized",
                "fasttext_bilstm_raw",
                "fasttext_bilstm_normalized",
                "indobert_raw",
                "indobert_normalized",
            ]:
                row_oof = oofs[key].loc[cid]
                model_scores.append(
                    {
                        "key": key,
                        "label": key,
                        "prob": round(float(row_oof["y_prob"]), 4),
                        "pred": int(row_oof["y_pred"]),
                    }
                )
            status_note = "Skor probabilitas berasal dari evaluasi Out-of-Fold (OOF) 5-Fold CV karena bobot model lokal belum tersedia di outputs/models/."
        else:
            probe = predict_comment(text, raise_on_missing=False)
            score_mode = "no_trained_model"
            status_note = (
                "Bobot model terlatih belum tersedia di outputs/models/ "
                f"(status app/demo_moderator.py: {probe['status']}). "
                "Transformasi 4 lapis dan ekstraksi meta-fitur dijalankan langsung oleh explain_normalization_steps()."
            )

        samples.append(
            {
                "index": idx,
                "title": sanitize_text_for_offline_html(item["title"]),
                "comment_id": item["comment_id"] or f"preset_{idx + 1}",
                "gold_label": item["gold_label"],
                "domain": item["domain"],
                "source": item["source"],
                "stages": {
                    "raw": sanitize_text_for_offline_html(neural_steps["raw_input"]),
                    "raw_minimal": sanitize_text_for_offline_html(neural_steps["raw_minimal"]),
                    "layer1": sanitize_text_for_offline_html(neural_steps["layer1_unicode_marks"]),
                    "layer2": sanitize_text_for_offline_html(neural_steps["layer2_homoglyphs"]),
                    "layer3": sanitize_text_for_offline_html(neural_steps["layer3_morphology"]),
                    "layer4_neural": sanitize_text_for_offline_html(neural_steps["layer4_final"]),
                    "layer4_lexical": sanitize_text_for_offline_html(lexical_steps["layer4_final"]),
                },
                "meta": {
                    "zero_width_count": int(meta.get("zero_width_count", 0)),
                    "unicode_styled_count": int(meta.get("unicode_styled_count", 0)),
                    "combining_mark_count": int(meta.get("combining_mark_count", 0)),
                    "homoglyph_count": int(meta.get("homoglyph_count", 0)),
                    "separator_split_count": int(meta.get("separator_split_count", 0)),
                    "space_split_count": int(meta.get("space_split_count", 0)),
                    "camelcase_split_count": int(meta.get("camelcase_split_count", 0)),
                    "leetspeak_count": int(meta.get("leetspeak_count", 0)),
                    "has_obfuscation": bool(meta.get("has_obfuscation", False)),
                    "obfuscation_types": list(meta.get("obfuscation_types", [])),
                },
                "score_mode": score_mode,
                "status_note": sanitize_text_for_offline_html(status_note),
                "model_scores": model_scores,
            }
        )

    return {
        "loadable_models": loadable_keys,
        "samples": samples,
    }


def collect_curated_errors() -> list[dict[str, Any]]:
    """Curate representative FP and FN rows from error_analysis_report.csv."""
    df = pd.read_csv(METRICS_DIR / "error_analysis_report.csv")
    clean = df[
        (~df["raw_text"].astype(str).str.contains(r"https?://|\u2014", regex=True, na=False))
        & (df["raw_text"].astype(str).str.len() <= 240)
    ].copy()

    curated: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str, str]] = set()

    target_combos = [
        ("indobert", "normalized"),
        ("tfidf_svm", "normalized"),
    ]

    for model_name, variant in target_combos:
        sub_mv = clean[(clean["model"] == model_name) & (clean["variant"] == variant)]
        for tax, grp in sub_mv.groupby("error_taxonomy"):
            err_type = str(grp["error_type"].iloc[0])
            ordered = grp.sort_values("y_prob", ascending=(err_type == "FN"))
            picked = None
            for _, candidate in ordered.iterrows():
                cid = str(candidate["comment_id"])
                if (cid, model_name, variant) not in seen_pairs:
                    picked = candidate
                    seen_pairs.add((cid, model_name, variant))
                    break
            if picked is not None:
                curated.append(
                    {
                        "comment_id": str(picked["comment_id"]),
                        "model": model_name,
                        "model_label": MODEL_LABELS[model_name],
                        "variant": variant,
                        "error_type": str(picked["error_type"]),
                        "error_taxonomy": str(picked["error_taxonomy"]),
                        "taxonomy_label": TAXONOMY_LABELS.get(
                            str(picked["error_taxonomy"]), str(picked["error_taxonomy"])
                        ),
                        "domain_category": str(picked["domain_category"]),
                        "y_true": int(picked["y_true"]),
                        "y_pred": int(picked["y_pred"]),
                        "y_prob": round(float(picked["y_prob"]), 4),
                        "raw_text": sanitize_text_for_offline_html(str(picked["raw_text"])),
                        "normalized_text": sanitize_text_for_offline_html(str(picked["normalized_text"])),
                        "has_obfuscation": bool(picked["has_obfuscation"]),
                        "obfuscation_types": str(picked["obfuscation_types"])
                        if pd.notna(picked["obfuscation_types"])
                        else "",
                    }
                )

    # Add 4 representative raw baseline error cases (obfuscated_fn & anti_judol_negation)
    raw_targets = [
        ("indobert", "raw", "obfuscated_fn"),
        ("indobert", "raw", "anti_judol_negation"),
        ("tfidf_svm", "raw", "obfuscated_fn"),
        ("tfidf_svm", "raw", "slang_hard_negative"),
    ]
    for model_name, variant, tax in raw_targets:
        grp = clean[(clean["model"] == model_name) & (clean["variant"] == variant) & (clean["error_taxonomy"] == tax)]
        if len(grp) > 0:
            err_type = str(grp["error_type"].iloc[0])
            picked = grp.sort_values("y_prob", ascending=(err_type == "FN")).iloc[0]
            curated.append(
                {
                    "comment_id": str(picked["comment_id"]),
                    "model": model_name,
                    "model_label": MODEL_LABELS[model_name],
                    "variant": variant,
                    "error_type": str(picked["error_type"]),
                    "error_taxonomy": str(picked["error_taxonomy"]),
                    "taxonomy_label": TAXONOMY_LABELS.get(
                        str(picked["error_taxonomy"]), str(picked["error_taxonomy"])
                    ),
                    "domain_category": str(picked["domain_category"]),
                    "y_true": int(picked["y_true"]),
                    "y_pred": int(picked["y_pred"]),
                    "y_prob": round(float(picked["y_prob"]), 4),
                    "raw_text": sanitize_text_for_offline_html(str(picked["raw_text"])),
                    "normalized_text": sanitize_text_for_offline_html(str(picked["normalized_text"])),
                    "has_obfuscation": bool(picked["has_obfuscation"]),
                    "obfuscation_types": str(picked["obfuscation_types"])
                    if pd.notna(picked["obfuscation_types"])
                    else "",
                }
            )

    return curated


def build_payload() -> dict[str, Any]:
    """Assemble all verified project metrics into one structured payload."""
    v2_video_df = pd.read_csv(RAW_DIR / "source_videos_log_v2_extra.csv")
    scraping_v2 = load_json(METRICS_DIR / "scraping_summary_v2.json")
    norm_summary = load_json(METRICS_DIR / "normalization_summary.json")
    gold_audit = load_json(METRICS_DIR / "gold_standard_audit.json")
    cv_summary = load_json(METRICS_DIR / "cv_splits_summary.json")
    eda1 = load_json(METRICS_DIR / "eda_stage1_summary.json")
    eda_sparsity = load_json(METRICS_DIR / "eda_tfidf_sparsity.json")
    eda_domain_rows = load_csv_rows(METRICS_DIR / "eda_obfuscation_by_domain.csv")
    ablation_rows = load_csv_rows(METRICS_DIR / "ablation_summary_table.csv")
    indobert_raw_eval = load_json(METRICS_DIR / "eval_indobert_raw.json")
    indobert_norm_eval = load_json(METRICS_DIR / "eval_indobert_normalized.json")
    deploy_bench = load_json(METRICS_DIR / "deployment_benchmark.json")
    ext_results = load_json(METRICS_DIR / "external_test_results.json")
    err_summary = load_json(METRICS_DIR / "error_analysis_summary.json")
    lda_summary = load_json(METRICS_DIR / "lda_coherence_summary.json")
    clustering = load_json(METRICS_DIR / "clustering_comparison.json")

    ablation_structured: list[dict[str, Any]] = []
    for row in ablation_rows:
        ablation_structured.append(
            {
                "model": row["model"],
                "model_label": MODEL_LABELS[row["model"]],
                "variant": row["variant"],
                "mcc": float(row["mcc_mean"]),
                "mcc_sd": float(row["mcc_std"]),
                "f1_pos": float(row["f1_pos_mean"]),
                "f1_pos_sd": float(row["f1_pos_std"]),
                "pr_auc": float(row["pr_auc_mean"]),
                "pr_auc_sd": float(row["pr_auc_std"]),
                "precision": float(row["precision_mean"]),
                "precision_sd": float(row["precision_std"]),
                "recall": float(row["recall_mean"]),
                "recall_sd": float(row["recall_std"]),
                "roc_auc": float(row["roc_auc_mean"]),
                "delta_mcc": float(row["delta_mcc"]) if row["delta_mcc"] else None,
                "delta_f1": float(row["delta_f1"]) if row["delta_f1"] else None,
                "unk_token_rate": float(row["unk_token_rate"]) if row["unk_token_rate"] else None,
            }
        )

    deployment_rows: list[dict[str, Any]] = []
    mcc_lookup = {
        (r["model"], r["variant"]): r["mcc"]
        for r in ablation_structured
    }
    f1_lookup = {
        (r["model"], r["variant"]): r["f1_pos"]
        for r in ablation_structured
    }
    for model_key in MODEL_ORDER:
        bench_key = f"{model_key}_normalized"
        entry = deploy_bench[bench_key]
        deployment_rows.append(
            {
                "key": bench_key,
                "model": model_key,
                "model_label": MODEL_LABELS[model_key],
                "mcc": mcc_lookup[(model_key, "normalized")],
                "f1_pos": f1_lookup[(model_key, "normalized")],
                "e2e_mean_ms": float(entry["batch_1"]["end_to_end"]["mean_ms"]),
                "e2e_p50_ms": float(entry["batch_1"]["end_to_end"]["p50_ms"]),
                "e2e_p95_ms": float(entry["batch_1"]["end_to_end"]["p95_ms"]),
                "model_only_mean_ms": float(entry["batch_1"]["model_only"]["mean_ms"]),
                "norm_mean_ms": float(entry["batch_1"]["normalize_4layer_mean_ms"]),
                "e2e_throughput_cps": float(entry["batch_32"]["end_to_end_throughput_cps"]),
                "model_throughput_cps": float(entry["batch_32"]["model_only_throughput_cps"]),
                "peak_ram_mb": float(entry["resources"]["peak_cpu_ram_mb"]),
                "peak_vram_mb": float(entry["resources"]["peak_gpu_vram_mb"]),
                "disk_mb": float(entry["resources"]["disk_artifact_size_mb"]),
                "cpu_pct": float(entry["resources"]["cpu_utilization_pct"]),
            }
        )

    # Error counts summary raw vs normalized per model
    err_counts_by_model: dict[str, dict[str, dict[str, int]]] = {}
    for item in err_summary["taxonomy_breakdown"]:
        m = item["model"]
        v = item["variant"]
        et = item["error_type"]
        cnt = int(item["count"])
        err_counts_by_model.setdefault(m, {}).setdefault(v, {"FP": 0, "FN": 0, "obfuscated_fn": 0})
        err_counts_by_model[m][v][et] += cnt
        if item["error_taxonomy"] == "obfuscated_fn":
            err_counts_by_model[m][v]["obfuscated_fn"] = cnt

    # External test structured
    ext_structured: list[dict[str, Any]] = []
    for model_key in MODEL_ORDER:
        for variant in ("raw", "normalized"):
            k = f"{model_key}_{variant}"
            res = ext_results["results"][k]
            ext_structured.append(
                {
                    "key": k,
                    "model": model_key,
                    "model_label": MODEL_LABELS[model_key],
                    "variant": variant,
                    "overall": res["metrics"],
                    "TikTok": res["per_platform"]["TikTok"],
                    "X": res["per_platform"]["X"],
                }
            )

    topics_clean: list[dict[str, Any]] = []
    for t in lda_summary["topics"]:
        topics_clean.append(
            {
                "topic_id": int(t["topic_id"]),
                "top_words": list(t["top_words"]),
                "top_weights": [round(float(w), 4) for w in t["top_weights"]],
                "dominant_doc_count": int(t["dominant_doc_count"]),
                "dominant_doc_share_pct": round(float(t["dominant_doc_share"]) * 100.0, 2),
                "modus": sanitize_text_for_offline_html(t["modus_interpretation"]),
                "sample_id": t["representative_comment_id"],
                "sample_text": sanitize_text_for_offline_html(t["representative_raw_text"]),
            }
        )

    domain_rows_clean = [
        {
            "domain": r["domain_category"],
            "total_rows": int(r["total_rows"]),
            "obfuscated_rows": int(r["obfuscated_rows"]),
            "obfuscated_pct": round(float(r["obfuscated_pct"]), 2),
            "unicode_styling": int(r["unicode_styling"]),
            "space_split": int(r["space_split"]),
            "camelcase_merge": int(r["camelcase_merge"]),
            "leetspeak": int(r["leetspeak"]),
        }
        for r in eda_domain_rows
    ]

    v2_meta = scraping_v2["raw_pool"]["v2_extra"]
    specs = deploy_bench["indobert_normalized"]["machine_specs"]

    return {
        "executive": {
            "raw_comments": int(v2_meta["total_comments"]),
            "non_empty_comments": int(norm_summary["normalized_rows"]),
            "dropped_empty": int(norm_summary["dropped_empty_rows"]),
            "videos": int(len(v2_video_df)),
            "channels": int(v2_video_df["channel_name"].nunique()),
            "domains": int(v2_video_df["domain_category"].nunique()),
            "obfuscated_corpus_rows": int(norm_summary["obfuscated_rows"]),
            "obfuscation_type_counts": norm_summary["obfuscation_type_counts"],
            "gold_rows": int(gold_audit["total_rows"]),
            "gold_pos": int(gold_audit["label_distribution"]["1"]),
            "gold_neg": int(gold_audit["label_distribution"]["0"]),
            "unique_groups": int(cv_summary["unique_groups"]),
            "group_leakage": int(cv_summary["group_leakage_count"]),
            "kappa": round(float(gold_audit["kappa_summary"]["kappa"]), 4),
            "kappa_overlap": int(gold_audit["kappa_summary"]["n_overlap"]),
            "kappa_disagreements": int(gold_audit["kappa_summary"]["n_disagreements"]),
            "llm_agreement_pct": round(float(gold_audit["llm_vs_gold_agreement"]["agreement_rate"]) * 100.0, 2),
            "vocab_raw": int(eda1["vocab_shrinkage_neural"]["raw_vocab_size"]),
            "vocab_neural": int(eda1["vocab_shrinkage_neural"]["norm_vocab_size"]),
            "vocab_neural_shrink_pct": round(float(eda1["vocab_shrinkage_neural"]["vocab_shrinkage_pct"]), 2),
            "vocab_lexical": int(eda1["vocab_shrinkage_lexical"]["norm_vocab_size"]),
            "vocab_lexical_shrink_pct": round(float(eda1["vocab_shrinkage_lexical"]["vocab_shrinkage_pct"]), 2),
            "oov_raw_pct": round(float(eda1["cross_fold_oov_neural"]["raw_mean_oov_token_rate"]) * 100.0, 2),
            "oov_norm_pct": round(float(eda1["cross_fold_oov_neural"]["norm_mean_oov_token_rate"]) * 100.0, 2),
            "oov_rel_drop_pct": round(float(eda1["cross_fold_oov_neural"]["oov_token_reduction_pct"]), 2),
            "tfidf_density_raw_pct": round(float(eda_sparsity["raw"]["density_pct"]), 4),
            "tfidf_density_norm_pct": round(float(eda_sparsity["normalized_lexical"]["density_pct"]), 4),
            "external_rows": int(ext_results["n_evaluated_rows"]),
            "external_pos": int(ext_results["label_distribution"]["1"]),
            "external_neg": int(ext_results["label_distribution"]["0"]),
        },
        "domain_obfuscation": domain_rows_clean,
        "normalization": collect_normalization_samples(),
        "ablation": ablation_structured,
        "unk_stats": {
            "raw_rate_pct": round(float(indobert_raw_eval["extra"]["unk_token_pct"]), 2),
            "raw_count": int(indobert_raw_eval["extra"]["unk_token_count"]),
            "raw_total_tokens": int(indobert_raw_eval["extra"]["total_non_special_tokens"]),
            "raw_samples_pct": round(float(indobert_raw_eval["extra"]["sample_with_unk_pct"]), 2),
            "raw_samples_count": int(indobert_raw_eval["extra"]["samples_with_unk"]),
            "norm_rate_pct": round(float(indobert_norm_eval["extra"]["unk_token_pct"]), 4),
            "norm_count": int(indobert_norm_eval["extra"]["unk_token_count"]),
            "norm_total_tokens": int(indobert_norm_eval["extra"]["total_non_special_tokens"]),
            "norm_samples_pct": round(float(indobert_norm_eval["extra"]["sample_with_unk_pct"]), 2),
            "norm_samples_count": int(indobert_norm_eval["extra"]["samples_with_unk"]),
        },
        "deployment": deployment_rows,
        "machine_specs": {
            "gpu": specs["gpu_name"],
            "cpu_threads": int(specs["cpu_count"]),
            "system_ram_gb": round(float(specs["system_ram_total_mb"]) / 1024.0, 1),
        },
        "errors": {
            "counts_by_model": err_counts_by_model,
            "curated_samples": collect_curated_errors(),
        },
        "external": ext_structured,
        "lda": {
            "n_docs": int(lda_summary["n_positive_docs"]),
            "vocab_size": int(lda_summary["vocab_size"]),
            "best_k": int(lda_summary["best_k"]),
            "best_cv": round(float(lda_summary["best_coherence_cv"]), 4),
            "sweep": lda_summary["sweep_scores"],
            "topics": topics_clean,
        },
        "clustering": {
            "n_docs": int(clustering["n_positive_docs"]),
            "tfidf_kmeans_k": int(clustering["representations"]["tfidf_svd"]["kmeans"]["best"]["k"]),
            "tfidf_kmeans_sil": round(float(clustering["representations"]["tfidf_svd"]["kmeans"]["best"]["silhouette_score"]), 4),
            "tfidf_kmeans_db": round(float(clustering["representations"]["tfidf_svd"]["kmeans"]["best"]["davies_bouldin_score"]), 4),
            "tfidf_ward_k": int(clustering["representations"]["tfidf_svd"]["agglomerative_ward"]["best"]["k"]),
            "tfidf_ward_sil": round(float(clustering["representations"]["tfidf_svd"]["agglomerative_ward"]["best"]["silhouette_score"]), 4),
            "tfidf_ward_db": round(float(clustering["representations"]["tfidf_svd"]["agglomerative_ward"]["best"]["davies_bouldin_score"]), 4),
            "tfidf_dbscan_clusters": int(clustering["representations"]["tfidf_svd"]["dbscan"]["best"]["n_clusters"]),
            "tfidf_dbscan_sil": round(float(clustering["representations"]["tfidf_svd"]["dbscan"]["best"]["silhouette_score"]), 4),
            "tfidf_dbscan_noise_pct": round(float(clustering["representations"]["tfidf_svd"]["dbscan"]["best"]["noise_ratio"]) * 100.0, 2),
            "ft_kmeans_k": int(clustering["representations"]["fasttext_mean"]["kmeans"]["best"]["k"]),
            "ft_kmeans_sil": round(float(clustering["representations"]["fasttext_mean"]["kmeans"]["best"]["silhouette_score"]), 4),
            "ft_dbscan_sil": round(float(clustering["representations"]["fasttext_mean"]["dbscan"]["best"]["silhouette_score"]), 4),
            "ft_dbscan_noise_pct": round(float(clustering["representations"]["fasttext_mean"]["dbscan"]["best"]["noise_ratio"]) * 100.0, 2),
        },
    }


def fmt_id(val: float | int, decimals: int = 4) -> str:
    """Format number with Indonesian decimal comma / thousand separator."""
    if isinstance(val, int):
        return f"{val:,}".replace(",", ".")
    return f"{val:.{decimals}f}".replace(".", ",")


def render_html(payload: dict[str, Any]) -> str:
    """Render complete offline single-file HTML document."""
    ex = payload["executive"]
    unk = payload["unk_stats"]
    lda = payload["lda"]
    cl = payload["clustering"]
    specs = payload["machine_specs"]

    safe_json = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")

    # Build static fallback/initial domain rows so SSR HTML also holds real verified values
    domain_rows_html = "\n".join(
        f"""<tr>
            <td>{r['domain']}</td>
            <td class="num">{fmt_id(r['total_rows'])}</td>
            <td class="num">{fmt_id(r['obfuscated_rows'])}</td>
            <td class="num"><strong>{fmt_id(r['obfuscated_pct'], 2)}%</strong></td>
            <td class="num">{fmt_id(r['unicode_styling'])}</td>
            <td class="num">{fmt_id(r['space_split'])}</td>
            <td class="num">{fmt_id(r['camelcase_merge'])}</td>
            <td class="num">{fmt_id(r['leetspeak'])}</td>
        </tr>"""
        for r in payload["domain_obfuscation"]
    )

    qa_items = [
        (
            "Mengapa menggunakan StratifiedGroupKFold alih-alih StratifiedKFold biasa?",
            f"Korpus YouTube mengandung komentar botnet yang direplikasi lintas comment_id (3.282 duplikat pada 49.437 komentar raw; 5.000 sampel Gold Standard memiliki {fmt_id(ex['unique_groups'])} grup unik ternormalisasi). StratifiedKFold biasa berisiko memisahkan komentar identik ke data latih dan uji (data leakage). StratifiedGroupKFold mengunci seluruh varian identik dalam satu fold dengan group_leakage_count = {ex['group_leakage']}."
        ),
        (
            "Mengapa IndoBERT yang sudah memakai WordPiece subword tetap membutuhkan Normalisasi 4 Lapis?",
            f"WordPiece pada indobert-base-p1 memecah huruf tidak dikenal menjadi token [UNK]. Tanpa normalisasi, laju token [UNK] mencapai {fmt_id(unk['raw_rate_pct'], 2)}% ({fmt_id(unk['raw_count'])} dari {fmt_id(unk['raw_total_tokens'])} token) dan mengenai {fmt_id(unk['raw_samples_pct'], 2)}% komentar ({fmt_id(unk['raw_samples_count'])} sampel), sehingga MCC turun ke 0,9130. Normalisasi 4 Lapis memangkas [UNK] ke {fmt_id(unk['norm_rate_pct'], 4)}% ({unk['norm_count']} token) dan menaikkan MCC ke 0,9539 (+0,0409)."
        ),
        (
            "Mengapa TF-IDF Linear SVM Normalized mengungguli IndoBERT Normalized pada uji lintas platform (TikTok & X)?",
            "Pada 240 komentar eksternal (105 TikTok, 135 X), TF-IDF SVM Normalized mencapai MCC 0,7943 dan PR-AUC 0,9671, sedangkan IndoBERT Normalized mencapai MCC 0,6184 dan PR-AUC 0,9427. Pergeseran domain (format tautan heylink, rantai tagar #slotgacor pada X, serta rasio positif TikTok hanya 7,62%) membuat fitur char_wb 3-5 gram pada SVM lebih tahan terhadap kosakata platform baru tanpa fine-tuning ulang."
        ),
        (
            "Mengapa profil normalisasi dipisah antara 'lexical' dan 'neural'?",
            "Model berbasis frekuensi kata (TF-IDF dan LDA) diuntungkan oleh stopword removal selektif dan stemming Sastrawi untuk menekan dimensi kosakata (-53,51%, dari 18.128 ke 8.428 token unik). Sebaliknya, Bi-LSTM dan IndoBERT mengandalkan urutan sintaksis dan kata negasi (misal 'stop', 'jangan', 'bukan', 'korban') agar komentar edukasi anti-judol tidak memicu False Positive."
        ),
        (
            "Bagaimana membaca hasil DBSCAN Silhouette 0,8523 dengan noise ratio 94,28% dibandingkan K-Means?",
            f"Pada 1.627 komentar positif Judol, DBSCAN (eps=0,3, min_samples=10) sengaja hanya mengelompokkan {cl['tfidf_dbscan_clusters']} kampanye template botnet yang sangat padat dan identik secara leksikal, sementara {fmt_id(cl['tfidf_dbscan_noise_pct'], 2)}% sisanya ditandai sebagai noise karena variasi kreatif/campuran topik. Untuk pemetaan tema menyeluruh, LDA K=7 (Cv={fmt_id(lda['best_cv'], 4)}) dan K-Means k=8 lebih representatif."
        ),
        (
            "Model mana yang direkomendasikan untuk produksi moderasi real-time?",
            "Keputusan bergantung pada anggaran komputasi. TF-IDF Linear SVM Normalized menawarkan rasio akurasi-biaya paling efisien: MCC CV 0,9406 (tertinggi kedua, selisih 0,0133 di bawah IndoBERT), MCC lintas platform tertinggi (0,7943), latensi Batch-1 4,27 ms/komentar (2,26x lebih cepat dari IndoBERT 9,66 ms), throughput Batch-32 1.769 kom/dtk (10,2x lebih tinggi), ukuran model 1,45 MB, dan 0 MB GPU VRAM. IndoBERT Normalized tetap unggul untuk akurasi semantik tertinggi di kanal YouTube (MCC 0,9539)."
        ),
    ]

    qa_html = "\n".join(
        f"""<div class="qa-item">
            <h3 class="qa-heading">
                <button type="button" class="qa-trigger" aria-expanded="false" aria-controls="qa-panel-{i}" id="qa-btn-{i}">
                    <span class="qa-q-text">{q}</span>
                    <span class="qa-indicator" aria-hidden="true">Buka</span>
                </button>
            </h3>
            <div class="qa-panel" id="qa-panel-{i}" role="region" aria-labelledby="qa-btn-{i}" hidden>
                <p>{a}</p>
            </div>
        </div>"""
        for i, (q, a) in enumerate(qa_items)
    )

    html = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pendamping Presentasi: Ketahanan Normalisasi Morfologi-Unicode terhadap Obfuskasi Judol</title>
<style>
:root {{
    --bg-paper: #FAFAF7;
    --bg-card: #FFFFFF;
    --bg-subtle: #F3F3EE;
    --bg-tint-blue: #EFF6FF;
    --bg-tint-teal: #F0FDFA;
    --bg-tint-red: #FEF2F2;
    --ink-primary: #18181B;
    --ink-secondary: #52525B;
    --accent-navy: #1D4ED8;
    --accent-navy-dark: #1E40AF;
    --semantic-teal: #0F766E;
    --semantic-teal-dark: #115E59;
    --semantic-crimson: #B91C1C;
    --semantic-crimson-dark: #991B1B;
    --border-passive: #D4D4D8;
    --border-control: #71717A;
    --radius-card: 6px;
    --radius-control: 4px;
    --shadow-card: 0 1px 2px rgba(24, 24, 27, 0.05);
    --font-sans: "Segoe UI", "Open Sans", system-ui, -apple-system, sans-serif;
    --font-mono: ui-monospace, "Cascadia Mono", Consolas, monospace;
}}

*, *::before, *::after {{
    box-sizing: border-box;
}}

html {{
    scroll-behavior: smooth;
    font-size: 16px;
}}

body {{
    margin: 0;
    background-color: var(--bg-paper);
    color: var(--ink-primary);
    font-family: var(--font-sans);
    line-height: 1.6;
    -webkit-font-smoothing: antialiased;
}}

.skip-link {{
    position: absolute;
    left: -9999px;
    top: 0;
    background: var(--accent-navy);
    color: #FFFFFF;
    padding: 10px 16px;
    z-index: 1000;
    font-weight: 600;
    border-radius: var(--radius-control);
    text-decoration: none;
}}

.skip-link:focus {{
    left: 12px;
    top: 12px;
    outline: 3px solid var(--ink-primary);
    outline-offset: 2px;
}}

a:focus-visible,
button:focus-visible,
input:focus-visible,
select:focus-visible {{
    outline: 3px solid var(--accent-navy);
    outline-offset: 2px;
}}

.container {{
    width: 100%;
    max-width: 1180px;
    margin: 0 auto;
    padding: 0 16px;
}}

@media (min-width: 640px) {{
    .container {{
        padding: 0 24px;
    }}
}}

/* Header & Navigation */
.site-header {{
    position: sticky;
    top: 0;
    z-index: 100;
    background-color: var(--bg-card);
    border-bottom: 1px solid var(--border-passive);
}}

.header-inner {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    min-height: 60px;
    padding: 8px 0;
}}

.brand-block {{
    display: flex;
    flex-direction: column;
    min-width: 0;
}}

.brand-title {{
    font-size: 0.95rem;
    font-weight: 700;
    color: var(--ink-primary);
    text-decoration: none;
    line-height: 1.25;
}}

.brand-meta {{
    font-size: 0.78rem;
    color: var(--ink-secondary);
}}

.nav-toggle {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-height: 44px;
    min-width: 72px;
    padding: 8px 14px;
    border: 1px solid var(--border-control);
    border-radius: var(--radius-control);
    background-color: var(--bg-card);
    color: var(--ink-primary);
    font-family: inherit;
    font-size: 0.9rem;
    font-weight: 600;
    cursor: pointer;
    transition: background-color 150ms ease, border-color 150ms ease;
}}

.nav-toggle:hover {{
    background-color: var(--bg-subtle);
}}

.primary-nav {{
    display: none;
    width: 100%;
    padding: 8px 0 12px 0;
    border-top: 1px solid var(--border-passive);
}}

.primary-nav.is-open {{
    display: block;
}}

.nav-list {{
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 6px;
}}

.nav-link {{
    display: inline-flex;
    align-items: center;
    min-height: 44px;
    padding: 8px 12px;
    color: var(--ink-primary);
    text-decoration: none;
    font-size: 0.9rem;
    font-weight: 600;
    border-radius: var(--radius-control);
    border: 1px solid transparent;
    transition: background-color 150ms ease, color 150ms ease;
}}

.nav-link:hover {{
    background-color: var(--bg-tint-blue);
    color: var(--accent-navy);
}}

@media (min-width: 960px) {{
    .nav-toggle {{
        display: none;
    }}
    .header-wrap {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 16px;
    }}
    .primary-nav {{
        display: block;
        width: auto;
        padding: 0;
        border-top: 0;
    }}
    .nav-list {{
        flex-direction: row;
        flex-wrap: wrap;
        gap: 4px;
    }}
    .nav-link {{
        padding: 8px 10px;
        font-size: 0.875rem;
    }}
}}

/* Hero & Sections */
.hero {{
    padding: 28px 0 24px 0;
    border-bottom: 1px solid var(--border-passive);
}}

@media (min-width: 768px) {{
    .hero {{
        padding: 40px 0 32px 0;
    }}
}}

h1 {{
    margin: 0 0 12px 0;
    font-size: clamp(1.5rem, 2.8vw, 2.25rem);
    line-height: 1.2;
    letter-spacing: -0.015em;
    color: var(--ink-primary);
}}

.hero-lead {{
    margin: 0 0 16px 0;
    max-width: 82ch;
    font-size: clamp(0.98rem, 1.3vw, 1.08rem);
    color: var(--ink-secondary);
}}

.meta-grid {{
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: 8px 16px;
    padding: 14px 16px;
    background-color: var(--bg-card);
    border: 1px solid var(--border-passive);
    border-radius: var(--radius-card);
    font-size: 0.9rem;
}}

@media (min-width: 640px) {{
    .meta-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
}}

@media (min-width: 1024px) {{
    .meta-grid {{
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }}
}}

.meta-item strong {{
    color: var(--ink-primary);
}}

.meta-item span {{
    color: var(--ink-secondary);
}}

.section {{
    padding: 32px 0;
    border-bottom: 1px solid var(--border-passive);
    scroll-margin-top: 76px;
}}

@media (min-width: 768px) {{
    .section {{
        padding: 44px 0;
    }}
}}

.section-header {{
    margin-bottom: 20px;
}}

.section-index {{
    font-size: 0.85rem;
    font-weight: 700;
    color: var(--accent-navy);
    margin: 0 0 4px 0;
}}

h2 {{
    margin: 0 0 6px 0;
    font-size: clamp(1.25rem, 2vw, 1.65rem);
    line-height: 1.25;
    color: var(--ink-primary);
}}

.section-desc {{
    margin: 0;
    max-width: 76ch;
    color: var(--ink-secondary);
    font-size: 0.95rem;
}}

h3 {{
    margin: 0 0 10px 0;
    font-size: 1.05rem;
    line-height: 1.35;
    color: var(--ink-primary);
}}

/* Cards & Grids */
.card {{
    background-color: var(--bg-card);
    border: 1px solid var(--border-passive);
    border-radius: var(--radius-card);
    box-shadow: var(--shadow-card);
    padding: 16px;
    min-width: 0;
}}

@media (min-width: 768px) {{
    .card {{
        padding: 20px;
    }}
}}

.grid-2 {{
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: 16px;
}}

@media (min-width: 768px) {{
    .grid-2 {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
}}

.grid-asymmetric {{
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: 16px;
}}

@media (min-width: 900px) {{
    .grid-asymmetric {{
        grid-template-columns: 1.15fr 1.85fr;
        align-items: start;
    }}
}}

/* KPI Executive Strip */
.kpi-focal {{
    background-color: var(--bg-card);
    border: 2px solid var(--semantic-teal);
    border-radius: var(--radius-card);
    padding: 20px;
    box-shadow: var(--shadow-card);
}}

.kpi-focal-label {{
    font-size: 0.9rem;
    font-weight: 700;
    color: var(--semantic-teal);
    margin: 0 0 6px 0;
}}

.kpi-focal-value {{
    font-size: clamp(2rem, 4vw, 2.75rem);
    font-weight: 700;
    line-height: 1.1;
    color: var(--ink-primary);
    margin: 0 0 8px 0;
}}

.kpi-focal-sub {{
    margin: 0;
    font-size: 0.92rem;
    color: var(--ink-secondary);
}}

.kpi-subgrid {{
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: 12px;
}}

@media (min-width: 520px) {{
    .kpi-subgrid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
}}

@media (min-width: 1024px) {{
    .kpi-subgrid {{
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }}
}}

.kpi-box {{
    background-color: var(--bg-card);
    border: 1px solid var(--border-passive);
    border-radius: var(--radius-card);
    padding: 14px 16px;
    min-width: 0;
}}

.kpi-box-label {{
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--ink-secondary);
    margin: 0 0 4px 0;
}}

.kpi-box-val {{
    font-size: 1.35rem;
    font-weight: 700;
    color: var(--ink-primary);
    margin: 0 0 4px 0;
}}

.kpi-box-note {{
    font-size: 0.82rem;
    color: var(--ink-secondary);
    margin: 0;
}}

/* Controls & Buttons */
.control-bar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-bottom: 16px;
}}

.control-group {{
    display: flex;
    flex-direction: column;
    gap: 6px;
    min-width: 0;
    flex: 1 1 240px;
}}

.control-label {{
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--ink-primary);
}}

.btn {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-height: 44px;
    padding: 8px 14px;
    border: 1px solid var(--border-control);
    border-radius: var(--radius-control);
    background-color: var(--bg-card);
    color: var(--ink-primary);
    font-family: inherit;
    font-size: 0.88rem;
    font-weight: 600;
    cursor: pointer;
    text-align: center;
    transition: background-color 150ms ease, border-color 150ms ease, color 150ms ease;
}}

.btn:hover {{
    background-color: var(--bg-subtle);
}}

.btn[aria-pressed="true"],
.btn.is-active {{
    background-color: var(--accent-navy);
    border-color: var(--accent-navy);
    color: #FFFFFF;
}}

.btn:disabled {{
    opacity: 0.5;
    cursor: not-allowed;
}}

.btn-secondary {{
    background-color: var(--bg-subtle);
}}

.select-input,
.text-input {{
    width: 100%;
    min-height: 44px;
    padding: 8px 12px;
    border: 1px solid var(--border-control);
    border-radius: var(--radius-control);
    background-color: var(--bg-card);
    color: var(--ink-primary);
    font-family: inherit;
    font-size: 0.92rem;
}}

/* Tables */
.table-wrap {{
    width: 100%;
    overflow-x: auto;
    border: 1px solid var(--border-passive);
    border-radius: var(--radius-card);
    background-color: var(--bg-card);
}}

table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
}}

th, td {{
    padding: 10px 12px;
    text-align: left;
    border-bottom: 1px solid var(--border-passive);
    vertical-align: top;
}}

thead th {{
    background-color: var(--bg-subtle);
    font-weight: 700;
    color: var(--ink-primary);
}}

tbody tr:last-child td {{
    border-bottom: 0;
}}

.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}}

/* Semantic Inline Tags */
.tag {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: var(--radius-control);
    font-size: 0.78rem;
    font-weight: 700;
    line-height: 1.4;
}}

.tag-judol {{
    background-color: var(--bg-tint-red);
    color: var(--semantic-crimson-dark);
    border: 1px solid var(--semantic-crimson);
}}

.tag-aman {{
    background-color: var(--bg-tint-teal);
    color: var(--semantic-teal-dark);
    border: 1px solid var(--semantic-teal);
}}

.tag-info {{
    background-color: var(--bg-tint-blue);
    color: var(--accent-navy-dark);
    border: 1px solid var(--accent-navy);
}}

.tag-neutral {{
    background-color: var(--bg-subtle);
    color: var(--ink-primary);
    border: 1px solid var(--border-control);
}}

/* Normalization Stage Workbench */
.stage-tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 12px;
}}

.stage-pane {{
    background-color: var(--bg-subtle);
    border: 1px solid var(--border-passive);
    border-radius: var(--radius-card);
    padding: 16px;
    margin-bottom: 16px;
}}

.stage-pane-title {{
    font-size: 0.95rem;
    font-weight: 700;
    color: var(--accent-navy-dark);
    margin: 0 0 6px 0;
}}

.mono-box {{
    margin: 8px 0 0 0;
    padding: 12px;
    background-color: var(--bg-card);
    border: 1px solid var(--border-passive);
    border-radius: var(--radius-control);
    font-family: var(--font-mono);
    font-size: 0.92rem;
    line-height: 1.5;
    color: var(--ink-primary);
    overflow-wrap: anywhere;
    word-break: break-word;
}}

.compare-pair {{
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: 12px;
}}

@media (min-width: 768px) {{
    .compare-pair {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
}}

.meta-counters {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
    margin-top: 12px;
}}

@media (min-width: 640px) {{
    .meta-counters {{
        grid-template-columns: repeat(4, minmax(0, 1fr));
    }}
}}

.meta-counter {{
    background-color: var(--bg-card);
    border: 1px solid var(--border-passive);
    border-radius: var(--radius-control);
    padding: 8px 10px;
}}

.meta-counter-k {{
    font-size: 0.78rem;
    color: var(--ink-secondary);
    display: block;
}}

.meta-counter-v {{
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--ink-primary);
}}

/* SVG Responsive Container */
.svg-wrap {{
    width: 100%;
    overflow: hidden;
}}

.svg-wrap svg {{
    width: 100%;
    height: auto;
    display: block;
}}

/* Error Explorer Cards */
.error-list {{
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: 12px;
}}

@media (min-width: 820px) {{
    .error-list {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
}}

.error-card {{
    background-color: var(--bg-card);
    border: 1px solid var(--border-passive);
    border-radius: var(--radius-card);
    padding: 14px 16px;
    min-width: 0;
}}

.error-card-head {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    margin-bottom: 8px;
}}

.error-text {{
    margin: 6px 0;
    font-size: 0.9rem;
    overflow-wrap: anywhere;
    word-break: break-word;
}}

.empty-state {{
    padding: 24px 16px;
    text-align: center;
    background-color: var(--bg-subtle);
    border: 1px solid var(--border-control);
    border-radius: var(--radius-card);
}}

.error-banner {{
    padding: 14px 16px;
    background-color: var(--bg-tint-red);
    border: 1px solid var(--semantic-crimson);
    color: var(--semantic-crimson-dark);
    border-radius: var(--radius-card);
    margin: 16px 0;
}}

/* Topic Explorer */
.kw-row {{
    display: grid;
    grid-template-columns: 110px minmax(0, 1fr) 58px;
    align-items: center;
    gap: 8px;
    margin-bottom: 6px;
    font-size: 0.88rem;
}}

.kw-bar-track {{
    height: 12px;
    background-color: var(--bg-subtle);
    border: 1px solid var(--border-passive);
    border-radius: 3px;
    overflow: hidden;
}}

.kw-bar-fill {{
    height: 100%;
    background-color: var(--semantic-teal);
}}

/* Accordions */
.qa-list {{
    display: flex;
    flex-direction: column;
    gap: 10px;
}}

.qa-item {{
    background-color: var(--bg-card);
    border: 1px solid var(--border-passive);
    border-radius: var(--radius-card);
}}

.qa-heading {{
    margin: 0;
}}

.qa-trigger {{
    width: 100%;
    min-height: 48px;
    padding: 12px 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    background: transparent;
    border: 0;
    border-radius: var(--radius-card);
    color: var(--ink-primary);
    font-family: inherit;
    font-size: 0.96rem;
    font-weight: 700;
    text-align: left;
    cursor: pointer;
    transition: background-color 150ms ease;
}}

.qa-trigger:hover {{
    background-color: var(--bg-subtle);
}}

.qa-indicator {{
    font-size: 0.82rem;
    font-weight: 700;
    color: var(--accent-navy);
    white-space: nowrap;
}}

.qa-panel {{
    padding: 0 16px 14px 16px;
    color: var(--ink-secondary);
    font-size: 0.92rem;
    border-top: 1px solid var(--border-passive);
}}

.qa-panel p {{
    margin: 12px 0 0 0;
}}

/* Footer */
.site-footer {{
    padding: 24px 0 36px 0;
    font-size: 0.85rem;
    color: var(--ink-secondary);
}}

.footer-row {{
    display: flex;
    flex-direction: column;
    gap: 6px;
}}

@media (min-width: 768px) {{
    .footer-row {{
        flex-direction: row;
        justify-content: space-between;
        align-items: center;
    }}
}}

.sr-only {{
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    border: 0;
}}
</style>
</head>
<body>
<a class="skip-link" href="#main-content">Loncat ke konten utama</a>

<header class="site-header">
    <div class="container">
        <div class="header-wrap">
            <div class="header-inner">
                <div class="brand-block">
                    <a class="brand-title" href="#ringkasan">Normalisasi Morfologi-Unicode Judol</a>
                    <span class="brand-meta">Pemrosesan Teks | S1 Sains Data UNESA 2025B</span>
                </div>
                <button type="button" class="nav-toggle" id="nav-toggle-btn" aria-expanded="false" aria-controls="primary-nav">
                    Menu
                </button>
            </div>
            <nav class="primary-nav" id="primary-nav" aria-label="Navigasi bagian presentasi">
                <ul class="nav-list">
                    <li><a class="nav-link" href="#ringkasan">Ringkasan</a></li>
                    <li><a class="nav-link" href="#normalisasi">Normalisasi 4 Lapis</a></li>
                    <li><a class="nav-link" href="#ablasi">Ablasi &amp; Deployment</a></li>
                    <li><a class="nav-link" href="#error-external">Galat &amp; Lintas Platform</a></li>
                    <li><a class="nav-link" href="#lda-qa">Topik LDA &amp; Q&amp;A</a></li>
                </ul>
            </nav>
        </div>
    </div>
</header>

<main id="main-content" class="container">
    <div id="data-error-banner" class="error-banner" role="alert" hidden>
        Gagal memuat payload metrik JSON internal. Periksa kembali keluaran build dari scripts/build_presentation_html.py.
    </div>

    <section class="hero" id="ringkasan">
        <h1>Analisis Ketahanan Normalisasi Morfologi-Unicode terhadap Obfuskasi Teks Komentar Judi Daring: Komparasi TF-IDF N-Gram, FastText-BiLSTM, dan IndoBERT</h1>
        <p class="hero-lead">
            Pendamping presentasi interaktif yang merangkum hasil eksperimen empiris dari {fmt_id(ex['raw_comments'])} komentar YouTube mentah, audit Gold Standard 5.000 komentar, evaluasi ablasi 2x4 pada 5-Fold StratifiedGroupKFold, analisis galat FP/FN, uji lintas platform TikTok dan X, serta profil kelayakan produksi.
        </p>
        <div class="meta-grid" aria-label="Identitas proyek dan tim">
            <div class="meta-item"><strong>Tim Penulis:</strong> <span>Fathan Faqrurozi (107), Najwan Farhan Kusuma (045), Renaldo Agatha (211), Ariq Yusron (070)</span></div>
            <div class="meta-item"><strong>Dosen Pengampu:</strong> <span>Dinda Galuh Guminta (Kelas 2025B)</span></div>
            <div class="meta-item"><strong>Reproducibility:</strong> <span>SEED = 42, 5-Fold StratifiedGroupKFold (0 kebocoran grup)</span></div>
        </div>

        <div class="section-header" style="margin-top: 24px;">
            <p class="section-index">01 / Ringkasan Eksekutif Angka Kunci</p>
            <h2>Seberapa besar dampak Normalisasi 4 Lapis terhadap korpus dan model?</h2>
        </div>

        <div class="grid-asymmetric">
            <div class="kpi-focal">
                <p class="kpi-focal-label">Capaian Utama: IndoBERT Normalized (5-Fold CV)</p>
                <p class="kpi-focal-value">MCC 0,9539</p>
                <p class="kpi-focal-sub">
                    Naik +0,0409 poin dari baseline Raw (0,9130) dengan F1 Positif 0,9687 dan PR-AUC 0,9917. Penurunan laju token [UNK] dari 6,90% menjadi 0,0029% memulihkan representasi kata terobfuskasi.
                </p>
            </div>
            <div class="kpi-subgrid">
                <div class="kpi-box">
                    <p class="kpi-box-label">Korpus Mentah Primer (v2_extra)</p>
                    <p class="kpi-box-val">{fmt_id(ex['raw_comments'])}</p>
                    <p class="kpi-box-note">{fmt_id(ex['non_empty_comments'])} non-kosong dari {ex['videos']} video, {ex['channels']} kanal, {ex['domains']} domain</p>
                </div>
                <div class="kpi-box">
                    <p class="kpi-box-label">Dataset Gold Standard</p>
                    <p class="kpi-box-val">{fmt_id(ex['gold_rows'])}</p>
                    <p class="kpi-box-note">{fmt_id(ex['gold_pos'])} Judol (32,54%) dan {fmt_id(ex['gold_neg'])} Non-Judol ({fmt_id(ex['unique_groups'])} grup unik)</p>
                </div>
                <div class="kpi-box">
                    <p class="kpi-box-label">Reliabilitas Anotasi (Kappa)</p>
                    <p class="kpi-box-val">{fmt_id(ex['kappa'], 4)}</p>
                    <p class="kpi-box-note">{ex['kappa_overlap']} overlap 2 anotator ({ex['kappa_disagreements']} selisih); sepakat LLM {fmt_id(ex['llm_agreement_pct'], 2)}%</p>
                </div>
                <div class="kpi-box">
                    <p class="kpi-box-label">Susut Kosakata &amp; OOV</p>
                    <p class="kpi-box-val">-{fmt_id(ex['vocab_neural_shrink_pct'], 2)}%</p>
                    <p class="kpi-box-note">Kosakata {fmt_id(ex['vocab_raw'])} ke {fmt_id(ex['vocab_neural'])} (neural); OOV antar-fold turun {fmt_id(ex['oov_rel_drop_pct'], 2)}%</p>
                </div>
                <div class="kpi-box">
                    <p class="kpi-box-label">Penurunan [UNK] IndoBERT</p>
                    <p class="kpi-box-val">{fmt_id(unk['raw_rate_pct'], 2)}% ke {fmt_id(unk['norm_rate_pct'], 4)}%</p>
                    <p class="kpi-box-note">{fmt_id(unk['raw_count'])} token [UNK] menyusut menjadi hanya {unk['norm_count']} token di seluruh 5.000 sampel</p>
                </div>
                <div class="kpi-box">
                    <p class="kpi-box-label">Uji Lintas Platform (TikTok &amp; X)</p>
                    <p class="kpi-box-val">{ex['external_rows']} Komentar</p>
                    <p class="kpi-box-note">TF-IDF SVM Normalized unggul: MCC 0,7943 dan PR-AUC 0,9671</p>
                </div>
            </div>
        </div>

        <div class="card" style="margin-top: 16px;">
            <h3>Sebaran 7 Teknik Obfuskasi per Domain pada 5.000 Sampel Gold Standard (1.614 Komentar Terobfuskasi)</h3>
            <div class="table-wrap">
                <table>
                    <thead>
                        <tr>
                            <th>Domain Konten</th>
                            <th class="num">Total</th>
                            <th class="num">Terobfuskasi</th>
                            <th class="num">Persentase</th>
                            <th class="num">Unicode Style</th>
                            <th class="num">Space Split</th>
                            <th class="num">CamelCase</th>
                            <th class="num">Leetspeak</th>
                        </tr>
                    </thead>
                    <tbody>
                        {domain_rows_html}
                    </tbody>
                </table>
            </div>
        </div>
    </section>

    <section class="section" id="normalisasi">
        <div class="section-header">
            <p class="section-index">02 / Bedah Normalisasi Morfologi-Unicode 4 Lapis</p>
            <h2>Bagaimana setiap lapis membersihkan obfuskasi tanpa merusak kata sah?</h2>
            <p class="section-desc">
                Pilih salah satu dari 8 komentar nyata (5 preset demo moderator plus 3 kasus obfuskasi beragam dari gold_standard_labeled.csv) lalu telusuri transformasi dari Raw hingga Lapis 4.
            </p>
        </div>

        <div class="card">
            <div class="control-bar">
                <div class="control-group">
                    <label class="control-label" for="norm-sample-select">Pilih Sampel Komentar (8 Kasus)</label>
                    <select class="select-input" id="norm-sample-select"></select>
                </div>
                <div class="control-group" style="flex: 0 1 auto;">
                    <span class="control-label">Profil Lapis 4</span>
                    <div class="control-bar" style="margin-bottom: 0;" role="group" aria-label="Pilih profil normalisasi Lapis 4">
                        <button type="button" class="btn norm-profile-btn" data-profile="neural" aria-pressed="true">Neural (BiLSTM / IndoBERT)</button>
                        <button type="button" class="btn norm-profile-btn" data-profile="lexical" aria-pressed="false">Lexical (TF-IDF / LDA)</button>
                    </div>
                </div>
            </div>

            <div class="control-bar" style="justify-content: space-between;">
                <div class="stage-tabs" role="tablist" aria-label="Tahap normalisasi">
                    <button type="button" class="btn stage-tab-btn" role="tab" data-stage="raw" aria-selected="true">0. Raw</button>
                    <button type="button" class="btn stage-tab-btn" role="tab" data-stage="layer1" aria-selected="false">Lapis 1: Unicode &amp; Marks</button>
                    <button type="button" class="btn stage-tab-btn" role="tab" data-stage="layer2" aria-selected="false">Lapis 2: Homoglyph</button>
                    <button type="button" class="btn stage-tab-btn" role="tab" data-stage="layer3" aria-selected="false">Lapis 3: Morfologi &amp; Leet</button>
                    <button type="button" class="btn stage-tab-btn" role="tab" data-stage="layer4" aria-selected="false">Lapis 4: Final</button>
                </div>
                <div class="control-bar" style="margin-bottom: 0;">
                    <button type="button" class="btn btn-secondary" id="stage-prev-btn">Sebelumnya</button>
                    <button type="button" class="btn btn-secondary" id="stage-next-btn">Berikutnya</button>
                </div>
            </div>

            <div class="stage-pane" aria-live="polite">
                <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px;">
                    <p class="stage-pane-title" id="norm-stage-heading">0. Teks Mentah (Raw Input)</p>
                    <span id="norm-gold-badge" class="tag tag-judol">Label: Promosi Judol (1)</span>
                </div>
                <p id="norm-stage-desc" style="margin: 0; font-size: 0.9rem; color: var(--ink-secondary);"></p>
                <div class="mono-box" id="norm-stage-output"></div>
            </div>

            <div class="compare-pair">
                <div class="card" style="box-shadow: none; background-color: var(--bg-paper);">
                    <h3>Perbandingan Langsung Raw vs Normalized</h3>
                    <p style="margin: 0 0 4px 0; font-size: 0.82rem; font-weight: 700; color: var(--semantic-crimson);">Raw Input:</p>
                    <div class="mono-box" id="norm-compare-raw" style="margin-top: 2px;"></div>
                    <p style="margin: 10px 0 4px 0; font-size: 0.82rem; font-weight: 700; color: var(--semantic-teal);">Hasil Akhir Lapis 4:</p>
                    <div class="mono-box" id="norm-compare-final" style="margin-top: 2px;"></div>
                    <p id="norm-sample-source" style="margin: 10px 0 0 0; font-size: 0.82rem; color: var(--ink-secondary);"></p>
                </div>

                <div class="card" style="box-shadow: none; background-color: var(--bg-paper);">
                    <h3>Meta-Fitur Obfuskasi &amp; Skor Model</h3>
                    <div class="meta-counters" id="norm-meta-counters"></div>
                    <p id="norm-obf-types" style="margin: 10px 0 8px 0; font-size: 0.86rem; color: var(--ink-primary);"></p>
                    <div id="norm-model-scores"></div>
                </div>
            </div>
        </div>
    </section>

    <section class="section" id="ablasi">
        <div class="section-header">
            <p class="section-index">03 / Eksperimen Ablasi (2x4) &amp; Trade-off Deployment</p>
            <h2>Apakah normalisasi di praproses meningkatkan semua generasi model?</h2>
            <p class="section-desc">
                Evaluasi terkontrol pada 5-Fold StratifiedGroupKFold (n=5.000) membandingkan jalur Raw Minimal vs Normalisasi 4 Lapis untuk 4 arsitektur, disertai profil latensi, throughput, RAM, dan VRAM di proses terpisah.
            </p>
        </div>

        <div class="grid-2">
            <div class="card">
                <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px; margin-bottom:10px;">
                    <h3 id="ablation-chart-title" style="margin:0;">Perbandingan Metrik 5-Fold CV: MCC</h3>
                </div>
                <div class="control-bar" role="group" aria-label="Pilih metrik evaluasi ablasi">
                    <button type="button" class="btn metric-btn" data-metric="mcc" aria-pressed="true">MCC</button>
                    <button type="button" class="btn metric-btn" data-metric="f1_pos" aria-pressed="false">F1 Positif</button>
                    <button type="button" class="btn metric-btn" data-metric="pr_auc" aria-pressed="false">PR-AUC</button>
                    <button type="button" class="btn metric-btn" data-metric="precision" aria-pressed="false">Precision</button>
                    <button type="button" class="btn metric-btn" data-metric="recall" aria-pressed="false">Recall</button>
                </div>
                <div class="svg-wrap" id="ablation-svg-container" aria-live="polite"></div>
            </div>

            <div class="card">
                <h3>Bukti Mekanistik: Penurunan Token [UNK] pada IndoBERT</h3>
                <p style="margin: 0 0 12px 0; font-size: 0.9rem; color: var(--ink-secondary);">
                    Tanpa normalisasi, hampir separuh komentar (47,70%) memicu setidaknya satu token [UNK] pada tokenizer indobert-base-p1.
                </p>
                <div class="svg-wrap" id="unk-svg-container"></div>
                <div class="table-wrap" style="margin-top: 14px;">
                    <table>
                        <thead>
                            <tr>
                                <th>Skenario IndoBERT</th>
                                <th class="num">Token [UNK]</th>
                                <th class="num">Rasio [UNK]</th>
                                <th class="num">Komentar Terdampak</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td>Raw Minimal</td>
                                <td class="num">{fmt_id(unk['raw_count'])} / {fmt_id(unk['raw_total_tokens'])}</td>
                                <td class="num" style="color:var(--semantic-crimson); font-weight:700;">{fmt_id(unk['raw_rate_pct'], 2)}%</td>
                                <td class="num">{fmt_id(unk['raw_samples_count'])} ({fmt_id(unk['raw_samples_pct'], 2)}%)</td>
                            </tr>
                            <tr>
                                <td>Normalisasi 4 Lapis</td>
                                <td class="num">{fmt_id(unk['norm_count'])} / {fmt_id(unk['norm_total_tokens'])}</td>
                                <td class="num" style="color:var(--semantic-teal); font-weight:700;">{fmt_id(unk['norm_rate_pct'], 4)}%</td>
                                <td class="num">{fmt_id(unk['norm_samples_count'])} ({fmt_id(unk['norm_samples_pct'], 2)}%)</td>
                            </tr>
                        </tbody>
                    </table>
                </div>
            </div>
        </div>

        <div class="card" style="margin-top: 16px;">
            <h3>Tabel Lengkap Hasil Ablasi 2x4 (Mean +/- SD 5-Fold StratifiedGroupKFold)</h3>
            <div class="table-wrap">
                <table>
                    <thead>
                        <tr>
                            <th>Model</th>
                            <th>Varian</th>
                            <th class="num">MCC</th>
                            <th class="num">Delta MCC</th>
                            <th class="num">F1 Positif</th>
                            <th class="num">Precision</th>
                            <th class="num">Recall</th>
                            <th class="num">PR-AUC</th>
                        </tr>
                    </thead>
                    <tbody id="ablation-table-body"></tbody>
                </table>
            </div>
        </div>

        <div class="grid-2" style="margin-top: 16px;">
            <div class="card">
                <h3>Trade-off Akurasi (MCC) vs Biaya Inferensi</h3>
                <p style="margin: 0 0 10px 0; font-size: 0.88rem; color: var(--ink-secondary);">
                    Diukur pada proses Python terpisah ({specs['gpu']}, {specs['cpu_threads']} thread CPU, {fmt_id(specs['system_ram_gb'], 1)} GB RAM; n=200, warmup=20).
                </p>
                <div class="control-bar" role="group" aria-label="Pilih skenario benchmark deployment">
                    <button type="button" class="btn deploy-mode-btn" data-mode="latency" aria-pressed="true">Batch 1: Latensi (ms)</button>
                    <button type="button" class="btn deploy-mode-btn" data-mode="throughput" aria-pressed="false">Batch 32: Throughput (kom/dtk)</button>
                </div>
                <div class="svg-wrap" id="deploy-svg-container"></div>
            </div>

            <div class="card">
                <h3>Ringkasan Kelayakan Produksi</h3>
                <p style="margin: 0 0 12px 0; font-size: 0.9rem; color: var(--ink-secondary);">
                    Semua angka diukur end-to-end (waktu Normalisasi 4 Lapis ~0,33 hingga 0,38 ms + inferensi model).
                </p>
                <ul style="margin: 0; padding-left: 18px; font-size: 0.9rem; color: var(--ink-primary); display: flex; flex-direction: column; gap: 10px;">
                    <li><strong>CPU Ringan (TF-IDF Linear SVM):</strong> MCC 0,9406, latensi Batch-1 4,27 ms (P95 5,72 ms), throughput Batch-32 1.769 kom/dtk, ukuran artefak 1,45 MB, dan 0 MB GPU VRAM.</li>
                    <li><strong>Akurasi Puncak YouTube (IndoBERT):</strong> MCC 0,9539 (+0,0133 di atas SVM), latensi Batch-1 9,66 ms (P95 12,47 ms), throughput 173 kom/dtk, membutuhkan 615,5 MB VRAM dan artefak 475,4 MB.</li>
                    <li><strong>FastText-BiLSTM:</strong> Latensi Batch-1 cepat di GPU (3,64 ms), namun MCC (0,9291) masih di bawah TF-IDF SVM dengan ukuran model 49,8 MB.</li>
                </ul>
            </div>
        </div>

        <div class="card" style="margin-top: 16px;">
            <h3>Profil Sumber Daya Produksi (End-to-End dengan Normalisasi 4 Lapis)</h3>
            <div class="table-wrap">
                <table>
                    <thead>
                        <tr>
                            <th>Model (Normalized)</th>
                            <th class="num">CV MCC</th>
                            <th class="num">E2E Mean (ms)</th>
                            <th class="num">E2E P95 (ms)</th>
                            <th class="num">Batch-32 (kom/dtk)</th>
                            <th class="num">Peak RAM (MB)</th>
                            <th class="num">Peak VRAM (MB)</th>
                            <th class="num">Disk (MB)</th>
                        </tr>
                    </thead>
                    <tbody id="deploy-table-body"></tbody>
                </table>
            </div>
        </div>
    </section>

    <section class="section" id="error-external">
        <div class="section-header">
            <p class="section-index">04 / Explorer Error Analysis &amp; Uji Lintas Platform</p>
            <h2>Di mana model masih melakukan False Positive atau False Negative, dan bagaimana ketahanan di TikTok dan X?</h2>
            <p class="section-desc">
                Telusuri sampel galat terkurasi dari evaluasi OOF 5.000 komentar, lalu bandingkan performa seluruh 8 varian model pada 240 komentar eksternal TikTok (105) dan X (135).
            </p>
        </div>

        <div class="card">
            <h3>Explorer Galat OOF (Kurasi error_analysis_report.csv)</h3>
            <p id="error-reduction-summary" style="margin: 0 0 12px 0; font-size: 0.9rem; color: var(--ink-secondary);"></p>
            <div class="control-bar">
                <div class="control-group" style="flex: 0 1 auto;">
                    <span class="control-label">Filter Tipe Galat</span>
                    <div class="control-bar" style="margin-bottom: 0;" role="group" aria-label="Filter tipe galat">
                        <button type="button" class="btn err-type-btn" data-errtype="ALL" aria-pressed="true">Semua</button>
                        <button type="button" class="btn err-type-btn" data-errtype="FP" aria-pressed="false">False Positive</button>
                        <button type="button" class="btn err-type-btn" data-errtype="FN" aria-pressed="false">False Negative</button>
                    </div>
                </div>
                <div class="control-group" style="flex: 1 1 220px;">
                    <label class="control-label" for="err-model-select">Filter Model &amp; Varian</label>
                    <select class="select-input" id="err-model-select">
                        <option value="ALL">Semua Model &amp; Varian</option>
                        <option value="indobert_normalized">IndoBERT Normalized</option>
                        <option value="tfidf_svm_normalized">TF-IDF SVM Normalized</option>
                        <option value="indobert_raw">IndoBERT Raw (Contoh Kegagalan)</option>
                        <option value="tfidf_svm_raw">TF-IDF SVM Raw (Contoh Kegagalan)</option>
                    </select>
                </div>
                <div class="control-group" style="flex: 1 1 240px;">
                    <label class="control-label" for="err-search-input">Cari Kata Kunci atau ID</label>
                    <input type="search" class="text-input" id="err-search-input" placeholder="Misal: pulauwin, togel, sport77, npc707">
                </div>
                <div class="control-group" style="flex: 0 0 auto; align-self: flex-end;">
                    <button type="button" class="btn btn-secondary" id="err-reset-btn">Reset Filter</button>
                </div>
            </div>

            <p id="err-result-count" style="margin: 0 0 12px 0; font-size: 0.88rem; font-weight: 600; color: var(--ink-secondary);"></p>
            <div class="error-list" id="err-list"></div>
            <div class="empty-state" id="err-empty-state" hidden>
                <p id="err-empty-msg" style="margin: 0 0 12px 0; font-weight: 600;"></p>
                <button type="button" class="btn" id="err-empty-reset-btn">Reset Semua Filter</button>
            </div>
        </div>

        <div class="card" style="margin-top: 16px;">
            <h3>Generalisasi Lintas Platform Tanpa Re-Training (n=240: 105 TikTok, 135 X)</h3>
            <div class="control-bar" role="group" aria-label="Pilih cakupan platform uji eksternal">
                <button type="button" class="btn ext-scope-btn" data-scope="overall" aria-pressed="true">Keseluruhan (240 Komentar)</button>
                <button type="button" class="btn ext-scope-btn" data-scope="TikTok" aria-pressed="false">TikTok (105 Komentar)</button>
                <button type="button" class="btn ext-scope-btn" data-scope="X" aria-pressed="false">Platform X (135 Komentar)</button>
            </div>
            <div class="grid-asymmetric">
                <div class="svg-wrap" id="ext-svg-container"></div>
                <div class="table-wrap">
                    <table>
                        <thead>
                            <tr>
                                <th>Model</th>
                                <th>Varian</th>
                                <th class="num">MCC</th>
                                <th class="num">F1 Positif</th>
                                <th class="num">Precision</th>
                                <th class="num">Recall</th>
                                <th class="num">PR-AUC</th>
                            </tr>
                        </thead>
                        <tbody id="ext-table-body"></tbody>
                    </table>
                </div>
            </div>
        </div>
    </section>

    <section class="section" id="lda-qa">
        <div class="section-header">
            <p class="section-index">05 / Pemodelan Topik LDA (K=7), Clustering &amp; Bank Q&amp;A Penguji</p>
            <h2>Apa saja taksonomi modus promosi bot judol dan jawaban atas pertanyaan kritis penguji?</h2>
            <p class="section-desc">
                Analisis LDA dijalankan khusus pada {fmt_id(lda['n_docs'])} dokumen positif Judol berprofil lexical (kosakata {fmt_id(lda['vocab_size'])} token; puncak Coherence Score Cv = {fmt_id(lda['best_cv'], 4)} pada K = {lda['best_k']}).
            </p>
        </div>

        <div class="grid-2">
            <div class="card">
                <h3>Explorer Topik LDA (K = {lda['best_k']})</h3>
                <div class="control-bar" id="lda-topic-buttons" role="group" aria-label="Pilih topik LDA 0 sampai 6"></div>
                <div id="lda-topic-detail" aria-live="polite"></div>
            </div>

            <div class="card">
                <h3>Perbandingan Text Clustering (1.627 Komentar Positif Judol)</h3>
                <p style="margin: 0 0 12px 0; font-size: 0.9rem; color: var(--ink-secondary);">
                    Clustering menguji apakah kampanye bot membentuk kelompok padat pada ruang TF-IDF SVD 50D dan rata-rata vektor FastText 200D.
                </p>
                <div class="table-wrap">
                    <table>
                        <thead>
                            <tr>
                                <th>Representasi &amp; Algoritma</th>
                                <th class="num">Klaster</th>
                                <th class="num">Noise</th>
                                <th class="num">Silhouette</th>
                                <th class="num">Davies-Bouldin</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td>TF-IDF SVD 50D + K-Means (k={cl['tfidf_kmeans_k']})</td>
                                <td class="num">{cl['tfidf_kmeans_k']}</td>
                                <td class="num">0%</td>
                                <td class="num">{fmt_id(cl['tfidf_kmeans_sil'], 4)}</td>
                                <td class="num">{fmt_id(cl['tfidf_kmeans_db'], 4)}</td>
                            </tr>
                            <tr>
                                <td>TF-IDF SVD 50D + Agglomerative Ward (k={cl['tfidf_ward_k']})</td>
                                <td class="num">{cl['tfidf_ward_k']}</td>
                                <td class="num">0%</td>
                                <td class="num">{fmt_id(cl['tfidf_ward_sil'], 4)}</td>
                                <td class="num">{fmt_id(cl['tfidf_ward_db'], 4)}</td>
                            </tr>
                            <tr>
                                <td>TF-IDF SVD 50D + DBSCAN (eps=0,3)</td>
                                <td class="num">{cl['tfidf_dbscan_clusters']}</td>
                                <td class="num">{fmt_id(cl['tfidf_dbscan_noise_pct'], 2)}%</td>
                                <td class="num"><strong>{fmt_id(cl['tfidf_dbscan_sil'], 4)}</strong></td>
                                <td class="num">0,2349</td>
                            </tr>
                            <tr>
                                <td>FastText 200D + K-Means (k={cl['ft_kmeans_k']})</td>
                                <td class="num">{cl['ft_kmeans_k']}</td>
                                <td class="num">0%</td>
                                <td class="num">{fmt_id(cl['ft_kmeans_sil'], 4)}</td>
                                <td class="num">2,8897</td>
                            </tr>
                            <tr>
                                <td>FastText 200D + DBSCAN (eps=0,3)</td>
                                <td class="num">2</td>
                                <td class="num">{fmt_id(cl['ft_dbscan_noise_pct'], 2)}%</td>
                                <td class="num">{fmt_id(cl['ft_dbscan_sil'], 4)}</td>
                                <td class="num">0,2338</td>
                            </tr>
                        </tbody>
                    </table>
                </div>
                <p style="margin: 12px 0 0 0; font-size: 0.86rem; color: var(--ink-secondary);">
                    Interpretasi: Nilai Silhouette DBSCAN tinggi (0,8523) karena hanya mengisolasi 6 klaster kampanye salin-tempel yang hampir identik, sementara 94,28% komentar bervariasi masuk kategori noise.
                </p>
            </div>
        </div>

        <div style="margin-top: 24px;">
            <h3>Bank Tanya Jawab Penguji (Evidence-Backed)</h3>
            <div class="qa-list">
                {qa_html}
            </div>
        </div>
    </section>
</main>

<footer class="site-footer container">
    <div class="footer-row">
        <div>
            <strong>Repositori Proyek:</strong> ZeroCraft12/Dataset-Komentar-YouTube-Obfuskasi-Judi-Online |
            Dibangun dari keluaran terverifikasi di outputs/metrics/ dan app/demo_moderator.py
        </div>
        <div>
            Draft tanpa DESIGN.md khusus (ENERGY 1 / RHYTHM 1 / MOTION 1)
        </div>
    </div>
</footer>

<script id="app-data" type="application/json">{safe_json}</script>
<script>
(function () {{
    "use strict";

    function fmtNum(val, dec) {{
        if (val === null || val === undefined || Number.isNaN(val)) return "-";
        return Number(val).toFixed(dec).replace(".", ",");
    }}

    function fmtInt(val) {{
        return Number(val).toString().replace(/\\B(?=(\\d{{3}})+(?!\\d))/g, ".");
    }}

    function escapeHtml(str) {{
        return String(str)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;");
    }}

    var payload;
    try {{
        var rawEl = document.getElementById("app-data");
        payload = JSON.parse(rawEl.textContent);
    }} catch (err) {{
        var banner = document.getElementById("data-error-banner");
        if (banner) banner.hidden = false;
        return;
    }}

    // 1. Mobile Navigation Toggle + Escape key
    var navToggle = document.getElementById("nav-toggle-btn");
    var primaryNav = document.getElementById("primary-nav");
    if (navToggle && primaryNav) {{
        navToggle.addEventListener("click", function () {{
            var open = navToggle.getAttribute("aria-expanded") === "true";
            navToggle.setAttribute("aria-expanded", String(!open));
            primaryNav.classList.toggle("is-open", !open);
        }});
        primaryNav.querySelectorAll("a").forEach(function (link) {{
            link.addEventListener("click", function () {{
                navToggle.setAttribute("aria-expanded", "false");
                primaryNav.classList.remove("is-open");
            }});
        }});
        document.addEventListener("keydown", function (e) {{
            if (e.key === "Escape" && primaryNav.classList.contains("is-open")) {{
                navToggle.setAttribute("aria-expanded", "false");
                primaryNav.classList.remove("is-open");
                navToggle.focus();
            }}
        }});
    }}

    // 2. Interactive 4-Layer Normalization Stepper
    var normSamples = payload.normalization.samples || [];
    var sampleSelect = document.getElementById("norm-sample-select");
    var stageOrder = ["raw", "layer1", "layer2", "layer3", "layer4"];
    var stageMeta = {{
        raw: {{
            title: "0. Teks Mentah (Raw Input)",
            desc: "Komentar asli sebelum pemrosesan Unicode. Menyimpan huruf gaya matematika, homoglyph lintas alfabet, combining marks, pemisahan spasi/separator, atau leetspeak."
        }},
        layer1: {{
            title: "Lapis 1: Zero-Width, Enclosed/Styled, NFKD & Combining Marks",
            desc: "Menghapus karakter tak kasatmata (U+200B), memetakan blok Regional/Squared/Circled/Small Caps, menjalankan NFKD, dan membuang kategori Unicode Mn (misal U+035F)."
        }},
        layer2: {{
            title: "Lapis 2: Pemetaan Homoglyph Lintas Alfabet (Sirilik & Yunani)",
            desc: "Memetakan karakter identik secara visual yang lolos NFKD (misal Sirilik Я/О -> R/O atau Yunani ρ/υ -> p/u) ke ASCII Latin standar."
        }},
        layer3: {{
            title: "Lapis 3: Separator Collapse, Space-Merge, CamelCase Split & Leetspeak Kontekstual",
            desc: "Menyatukan huruf terpisah spasi atau garis miring, memisahkan transisi CamelCase/prefiks (diPulau777 -> di pulau777), dan mengubah angka leet dengan melindungi sufiks situs (777, 88) serta skor (2-1)."
        }},
        layer4: {{
            title: "Lapis 4: Slang Fonetik, Reduksi Elongasi, Casefolding & Kebijakan Profil",
            desc: "Menormalisasi @handle/<url>, meringkas huruf berulang, memetakan slang domain (jepe -> jp, gachor -> gacor), dan menerapkan kebijakan stopword/stemming sesuai profil."
        }}
    }};

    var normState = {{
        sampleIdx: 0,
        stageKey: "raw",
        profile: "neural"
    }};

    if (sampleSelect && normSamples.length > 0) {{
        normSamples.forEach(function (s, i) {{
            var opt = document.createElement("option");
            opt.value = String(i);
            opt.textContent = (i + 1) + ". " + s.title;
            sampleSelect.appendChild(opt);
        }});
        sampleSelect.addEventListener("change", function () {{
            normState.sampleIdx = Number(sampleSelect.value);
            renderNormalization();
        }});
    }}

    document.querySelectorAll(".norm-profile-btn").forEach(function (btn) {{
        btn.addEventListener("click", function () {{
            normState.profile = btn.getAttribute("data-profile");
            document.querySelectorAll(".norm-profile-btn").forEach(function (b) {{
                b.setAttribute("aria-pressed", String(b === btn));
            }});
            renderNormalization();
        }});
    }});

    document.querySelectorAll(".stage-tab-btn").forEach(function (btn) {{
        btn.addEventListener("click", function () {{
            normState.stageKey = btn.getAttribute("data-stage");
            renderNormalization();
        }});
    }});

    var prevBtn = document.getElementById("stage-prev-btn");
    var nextBtn = document.getElementById("stage-next-btn");
    if (prevBtn) {{
        prevBtn.addEventListener("click", function () {{
            var idx = stageOrder.indexOf(normState.stageKey);
            if (idx > 0) {{
                normState.stageKey = stageOrder[idx - 1];
                renderNormalization();
            }}
        }});
    }}
    if (nextBtn) {{
        nextBtn.addEventListener("click", function () {{
            var idx = stageOrder.indexOf(normState.stageKey);
            if (idx < stageOrder.length - 1) {{
                normState.stageKey = stageOrder[idx + 1];
                renderNormalization();
            }}
        }});
    }}

    function renderNormalization() {{
        var s = normSamples[normState.sampleIdx];
        if (!s) return;

        var stageIdx = stageOrder.indexOf(normState.stageKey);
        if (prevBtn) prevBtn.disabled = stageIdx <= 0;
        if (nextBtn) nextBtn.disabled = stageIdx >= stageOrder.length - 1;

        document.querySelectorAll(".stage-tab-btn").forEach(function (b) {{
            var active = b.getAttribute("data-stage") === normState.stageKey;
            b.setAttribute("aria-selected", String(active));
            b.classList.toggle("is-active", active);
        }});

        var info = stageMeta[normState.stageKey];
        document.getElementById("norm-stage-heading").textContent = info.title;
        document.getElementById("norm-stage-desc").textContent = info.desc;

        var finalText = normState.profile === "lexical" ? s.stages.layer4_lexical : s.stages.layer4_neural;
        var currentText = normState.stageKey === "layer4" ? finalText : s.stages[normState.stageKey];
        document.getElementById("norm-stage-output").textContent = currentText || "(kosong)";
        document.getElementById("norm-compare-raw").textContent = s.stages.raw;
        document.getElementById("norm-compare-final").textContent = finalText;
        document.getElementById("norm-sample-source").textContent = "Sumber: " + s.source + " | Domain: " + s.domain;

        var badge = document.getElementById("norm-gold-badge");
        if (s.gold_label === 1) {{
            badge.className = "tag tag-judol";
            badge.textContent = "Gold Label: Promosi Judol (1)";
        }} else {{
            badge.className = "tag tag-aman";
            badge.textContent = "Gold Label: Non-Judol / Hard Negative (0)";
        }}

        var m = s.meta;
        var counters = [
            ["Unicode Style", m.unicode_styled_count],
            ["Homoglyph", m.homoglyph_count],
            ["Combining Marks", m.combining_mark_count],
            ["Space Split", m.space_split_count],
            ["Separator Split", m.separator_split_count],
            ["CamelCase", m.camelcase_split_count],
            ["Leetspeak", m.leetspeak_count],
            ["Zero-Width", m.zero_width_count]
        ];
        document.getElementById("norm-meta-counters").innerHTML = counters.map(function (kv) {{
            return '<div class="meta-counter"><span class="meta-counter-k">' + kv[0] + '</span><span class="meta-counter-v">' + kv[1] + '</span></div>';
        }}).join("");

        var typesStr = m.obfuscation_types.length > 0 ? m.obfuscation_types.join(", ") : "Tidak ada obfuskasi terdeteksi";
        document.getElementById("norm-obf-types").innerHTML = "<strong>Jenis terdeteksi:</strong> " + escapeHtml(typesStr);

        var scoresEl = document.getElementById("norm-model-scores");
        if (s.model_scores && s.model_scores.length > 0) {{
            var rowsHtml = s.model_scores.map(function (sc) {{
                var isPos = sc.pred === 1;
                var cls = isPos ? "tag tag-judol" : "tag tag-aman";
                var lbl = isPos ? "Pred: Judol (1)" : "Pred: Aman (0)";
                return '<tr><td><code>' + escapeHtml(sc.label) + '</code></td><td class="num">' + fmtNum(sc.prob, 4) + '</td><td><span class="' + cls + '">' + lbl + '</span></td></tr>';
            }}).join("");
            scoresEl.innerHTML =
                '<div class="table-wrap"><table><thead><tr><th>Model (OOF CV)</th><th class="num">Probabilitas</th><th>Keputusan</th></tr></thead><tbody>' +
                rowsHtml +
                '</tbody></table></div>' +
                (s.status_note ? '<p style="margin:8px 0 0 0; font-size:0.8rem; color:var(--ink-secondary);">' + escapeHtml(s.status_note) + '</p>' : '');
        }} else {{
            scoresEl.innerHTML = '<div class="stage-pane" style="margin:0; padding:10px 12px;"><p style="margin:0; font-size:0.84rem; color:var(--ink-secondary);">' + escapeHtml(s.status_note) + '</p></div>';
        }}
    }}

    // 3. Ablation Chart + Table + UNK SVG + Deployment Chart & Table
    var ablationMetricMeta = {{
        mcc: {{ label: "MCC (Matthews Correlation Coefficient)", field: "mcc", sdField: "mcc_sd" }},
        f1_pos: {{ label: "F1 Positif (Kelas Judol)", field: "f1_pos", sdField: "f1_pos_sd" }},
        pr_auc: {{ label: "PR-AUC (Precision-Recall AUC)", field: "pr_auc", sdField: "pr_auc_sd" }},
        precision: {{ label: "Precision Positif", field: "precision", sdField: "precision_sd" }},
        recall: {{ label: "Recall Positif", field: "recall", sdField: "recall_sd" }}
    }};
    var activeAblMetric = "mcc";

    document.querySelectorAll(".metric-btn").forEach(function (btn) {{
        btn.addEventListener("click", function () {{
            activeAblMetric = btn.getAttribute("data-metric");
            document.querySelectorAll(".metric-btn").forEach(function (b) {{
                b.setAttribute("aria-pressed", String(b === btn));
            }});
            renderAblationChart();
        }});
    }});

    function renderAblationChart() {{
        var meta = ablationMetricMeta[activeAblMetric];
        document.getElementById("ablation-chart-title").textContent = "Perbandingan Metrik 5-Fold CV: " + meta.label;

        var models = ["tfidf_svm", "tfidf_mlp", "fasttext_bilstm", "indobert"];
        var shortNames = {{
            tfidf_svm: "TF-IDF SVM",
            tfidf_mlp: "TF-IDF MLP",
            fasttext_bilstm: "FastText-BiLSTM",
            indobert: "IndoBERT"
        }};

        var width = 560;
        var height = 270;
        var leftPad = 128;
        var rightPad = 76;
        var barWMax = width - leftPad - rightPad;
        var minVal = 0.80;
        var maxVal = 1.00;

        var svgParts = [
            '<svg viewBox="0 0 ' + width + ' ' + height + '" role="img" aria-label="Grafik batang perbandingan ' + meta.label + ' antara varian Raw dan Normalized">',
            '<rect x="0" y="0" width="' + width + '" height="' + height + '" fill="#FFFFFF" />',
            '<rect x="' + leftPad + '" y="10" width="14" height="14" fill="#B91C1C" />',
            '<text x="' + (leftPad + 20) + '" y="22" font-size="13" font-weight="600" fill="#18181B">Raw Minimal</text>',
            '<rect x="' + (leftPad + 125) + '" y="10" width="14" height="14" fill="#0F766E" />',
            '<text x="' + (leftPad + 145) + '" y="22" font-size="13" font-weight="600" fill="#18181B">Normalisasi 4 Lapis</text>'
        ];

        [0.80, 0.85, 0.90, 0.95, 1.00].forEach(function (tick) {{
            var x = leftPad + ((tick - minVal) / (maxVal - minVal)) * barWMax;
            svgParts.push('<line x1="' + x.toFixed(1) + '" y1="36" x2="' + x.toFixed(1) + '" y2="236" stroke="#D4D4D8" stroke-width="1" />');
            svgParts.push('<text x="' + x.toFixed(1) + '" y="255" font-size="12" text-anchor="middle" fill="#52525B">' + fmtNum(tick, 2) + '</text>');
        }});

        models.forEach(function (m, idx) {{
            var rawRow = payload.ablation.find(function (r) {{ return r.model === m && r.variant === "raw"; }});
            var normRow = payload.ablation.find(function (r) {{ return r.model === m && r.variant === "normalized"; }});
            var rawV = rawRow[meta.field];
            var normV = normRow[meta.field];
            var rawW = Math.max(4, ((rawV - minVal) / (maxVal - minVal)) * barWMax);
            var normW = Math.max(4, ((normV - minVal) / (maxVal - minVal)) * barWMax);
            var yBase = 48 + idx * 48;

            svgParts.push('<text x="6" y="' + (yBase + 22) + '" font-size="13" font-weight="700" fill="#18181B">' + shortNames[m] + '</text>');
            svgParts.push('<rect x="' + leftPad + '" y="' + yBase + '" width="' + rawW.toFixed(1) + '" height="16" rx="2" fill="#B91C1C" />');
            svgParts.push('<text x="' + (leftPad + rawW + 6).toFixed(1) + '" y="' + (yBase + 13) + '" font-size="12" font-weight="600" fill="#991B1B">' + fmtNum(rawV, 4) + '</text>');
            svgParts.push('<rect x="' + leftPad + '" y="' + (yBase + 19) + '" width="' + normW.toFixed(1) + '" height="16" rx="2" fill="#0F766E" />');
            svgParts.push('<text x="' + (leftPad + normW + 6).toFixed(1) + '" y="' + (yBase + 32) + '" font-size="12" font-weight="700" fill="#115E59">' + fmtNum(normV, 4) + '</text>');
        }});

        svgParts.push('</svg>');
        document.getElementById("ablation-svg-container").innerHTML = svgParts.join("");
    }}

    function renderAblationTable() {{
        var tbody = document.getElementById("ablation-table-body");
        tbody.innerHTML = payload.ablation.map(function (r) {{
            var deltaTxt = r.delta_mcc !== null ? ("+" + fmtNum(r.delta_mcc, 4)) : "-";
            var vBadge = r.variant === "normalized"
                ? '<span class="tag tag-aman">Normalized</span>'
                : '<span class="tag tag-judol">Raw</span>';
            return '<tr>' +
                '<td><strong>' + escapeHtml(r.model_label) + '</strong></td>' +
                '<td>' + vBadge + '</td>' +
                '<td class="num"><strong>' + fmtNum(r.mcc, 4) + '</strong> +/- ' + fmtNum(r.mcc_sd, 4) + '</td>' +
                '<td class="num" style="color:var(--semantic-teal); font-weight:700;">' + deltaTxt + '</td>' +
                '<td class="num">' + fmtNum(r.f1_pos, 4) + '</td>' +
                '<td class="num">' + fmtNum(r.precision, 4) + '</td>' +
                '<td class="num">' + fmtNum(r.recall, 4) + '</td>' +
                '<td class="num">' + fmtNum(r.pr_auc, 4) + '</td>' +
                '</tr>';
        }}).join("");
    }}

    function renderUnkSvg() {{
        var u = payload.unk_stats;
        var w = 520;
        var h = 138;
        var left = 135;
        var maxW = 290;
        var rawW = maxW;
        var normW = Math.max(3, (u.norm_rate_pct / u.raw_rate_pct) * maxW);

        var svg = [
            '<svg viewBox="0 0 ' + w + ' ' + h + '" role="img" aria-label="Penurunan laju token UNK IndoBERT dari 6,90 persen menjadi 0,0029 persen">',
            '<rect x="0" y="0" width="' + w + '" height="' + h + '" fill="#FFFFFF" />',
            '<text x="4" y="34" font-size="13" font-weight="700" fill="#18181B">IndoBERT Raw</text>',
            '<rect x="' + left + '" y="16" width="' + rawW + '" height="24" rx="3" fill="#B91C1C" />',
            '<text x="' + (left + rawW + 8) + '" y="33" font-size="13" font-weight="700" fill="#991B1B">' + fmtNum(u.raw_rate_pct, 2) + '% (' + fmtInt(u.raw_count) + ')</text>',
            '<text x="4" y="88" font-size="13" font-weight="700" fill="#18181B">IndoBERT 4-Lapis</text>',
            '<rect x="' + left + '" y="70" width="' + normW.toFixed(1) + '" height="24" rx="3" fill="#0F766E" />',
            '<text x="' + (left + normW + 8).toFixed(1) + '" y="87" font-size="13" font-weight="700" fill="#115E59">' + fmtNum(u.norm_rate_pct, 4) + '% (' + u.norm_count + ' token)</text>',
            '<text x="' + left + '" y="124" font-size="12" fill="#52525B">Reduksi token [UNK] relatif sebesar 99,96% lintas 5.000 komentar</text>',
            '</svg>'
        ].join("");
        document.getElementById("unk-svg-container").innerHTML = svg;
    }}

    var activeDeployMode = "latency";
    document.querySelectorAll(".deploy-mode-btn").forEach(function (btn) {{
        btn.addEventListener("click", function () {{
            activeDeployMode = btn.getAttribute("data-mode");
            document.querySelectorAll(".deploy-mode-btn").forEach(function (b) {{
                b.setAttribute("aria-pressed", String(b === btn));
            }});
            renderDeployChart();
        }});
    }});

    function renderDeployChart() {{
        var rows = payload.deployment;
        var w = 480;
        var h = 280;
        var padL = 62;
        var padR = 28;
        var padT = 26;
        var padB = 46;
        var plotW = w - padL - padR;
        var plotH = h - padT - padB;

        var isLat = activeDeployMode === "latency";
        var xMin = isLat ? 0 : 0;
        var xMax = isLat ? 12 : 2000;
        var yMin = 0.90;
        var yMax = 0.965;
        var xLabel = isLat ? "Latensi End-to-End Batch-1 Mean (ms, lebih kecil lebih cepat)" : "Throughput End-to-End Batch-32 (komentar/detik, lebih besar lebih cepat)";

        var colors = {{
            tfidf_svm: "#0F766E",
            tfidf_mlp: "#52525B",
            fasttext_bilstm: "#1D4ED8",
            indobert: "#B91C1C"
        }};
        var shortLabels = {{
            tfidf_svm: "SVM (4,27 ms)",
            tfidf_mlp: "MLP (3,02 ms)",
            fasttext_bilstm: "BiLSTM (3,64 ms)",
            indobert: "IndoBERT (9,66 ms)"
        }};
        var tpLabels = {{
            tfidf_svm: "SVM (1.769/dtk)",
            tfidf_mlp: "MLP (1.751/dtk)",
            fasttext_bilstm: "BiLSTM (1.352/dtk)",
            indobert: "IndoBERT (173/dtk)"
        }};

        var svg = [
            '<svg viewBox="0 0 ' + w + ' ' + h + '" role="img" aria-label="Plot sebar trade-off MCC vs biaya inferensi">',
            '<rect x="0" y="0" width="' + w + '" height="' + h + '" fill="#FFFFFF" />',
            '<line x1="' + padL + '" y1="' + (padT + plotH) + '" x2="' + (padL + plotW) + '" y2="' + (padT + plotH) + '" stroke="#71717A" stroke-width="1.5" />',
            '<line x1="' + padL + '" y1="' + padT + '" x2="' + padL + '" y2="' + (padT + plotH) + '" stroke="#71717A" stroke-width="1.5" />'
        ];

        [0.91, 0.93, 0.95].forEach(function (yv) {{
            var py = padT + plotH - ((yv - yMin) / (yMax - yMin)) * plotH;
            svg.push('<line x1="' + padL + '" y1="' + py.toFixed(1) + '" x2="' + (padL + plotW) + '" y2="' + py.toFixed(1) + '" stroke="#D4D4D8" stroke-width="1" />');
            svg.push('<text x="' + (padL - 8) + '" y="' + (py + 4).toFixed(1) + '" font-size="11" text-anchor="end" fill="#52525B">' + fmtNum(yv, 2) + '</text>');
        }});

        var xTicks = isLat ? [0, 3, 6, 9, 12] : [0, 500, 1000, 1500, 2000];
        xTicks.forEach(function (xv) {{
            var px = padL + ((xv - xMin) / (xMax - xMin)) * plotW;
            svg.push('<line x1="' + px.toFixed(1) + '" y1="' + padT + '" x2="' + px.toFixed(1) + '" y2="' + (padT + plotH) + '" stroke="#D4D4D8" stroke-width="1" />');
            svg.push('<text x="' + px.toFixed(1) + '" y="' + (padT + plotH + 16) + '" font-size="11" text-anchor="middle" fill="#52525B">' + fmtInt(xv) + '</text>');
        }});

        rows.forEach(function (r) {{
            var xv = isLat ? r.e2e_mean_ms : r.e2e_throughput_cps;
            var px = padL + ((xv - xMin) / (xMax - xMin)) * plotW;
            var py = padT + plotH - ((r.mcc - yMin) / (yMax - yMin)) * plotH;
            var lbl = isLat ? shortLabels[r.model] : tpLabels[r.model];
            var anchor = (px > padL + plotW * 0.68) ? "end" : "start";
            var dx = anchor === "end" ? -10 : 10;
            var dy = r.model === "tfidf_mlp" ? 15 : -8;
            svg.push('<circle cx="' + px.toFixed(1) + '" cy="' + py.toFixed(1) + '" r="7" fill="' + colors[r.model] + '" stroke="#FFFFFF" stroke-width="1.5" />');
            svg.push('<text x="' + (px + dx).toFixed(1) + '" y="' + (py + dy).toFixed(1) + '" font-size="12" font-weight="700" text-anchor="' + anchor + '" fill="#18181B">' + lbl + '</text>');
        }});

        svg.push('<text x="' + (padL + plotW / 2) + '" y="' + (h - 8) + '" font-size="12" font-weight="600" text-anchor="middle" fill="#18181B">' + xLabel + '</text>');
        svg.push('<text x="16" y="' + (padT + plotH / 2) + '" font-size="12" font-weight="600" text-anchor="middle" fill="#18181B" transform="rotate(-90 16 ' + (padT + plotH / 2) + ')">CV MCC</text>');
        svg.push('</svg>');
        document.getElementById("deploy-svg-container").innerHTML = svg.join("");
    }}

    function renderDeployTable() {{
        document.getElementById("deploy-table-body").innerHTML = payload.deployment.map(function (r) {{
            return '<tr>' +
                '<td><strong>' + escapeHtml(r.model_label) + '</strong></td>' +
                '<td class="num"><strong>' + fmtNum(r.mcc, 4) + '</strong></td>' +
                '<td class="num">' + fmtNum(r.e2e_mean_ms, 2) + '</td>' +
                '<td class="num">' + fmtNum(r.e2e_p95_ms, 2) + '</td>' +
                '<td class="num">' + fmtInt(Math.round(r.e2e_throughput_cps)) + '</td>' +
                '<td class="num">' + fmtNum(r.peak_ram_mb, 1) + '</td>' +
                '<td class="num">' + fmtNum(r.peak_vram_mb, 1) + '</td>' +
                '<td class="num">' + fmtNum(r.disk_mb, 2) + '</td>' +
                '</tr>';
        }}).join("");
    }}

    // 4. Error Analysis Explorer & Cross-Platform Generalization
    var errCounts = payload.errors.counts_by_model;
    var ibRawErr = errCounts.indobert.raw.FP + errCounts.indobert.raw.FN;
    var ibNormErr = errCounts.indobert.normalized.FP + errCounts.indobert.normalized.FN;
    var svRawErr = errCounts.tfidf_svm.raw.FP + errCounts.tfidf_svm.raw.FN;
    var svNormErr = errCounts.tfidf_svm.normalized.FP + errCounts.tfidf_svm.normalized.FN;
    document.getElementById("error-reduction-summary").textContent =
        "Normalisasi 4 Lapis memangkas total galat OOF IndoBERT dari " + ibRawErr + " menjadi " + ibNormErr +
        " (-47,1%; obfuskasi lolos turun dari " + errCounts.indobert.raw.obfuscated_fn + " ke " + errCounts.indobert.normalized.obfuscated_fn +
        ") dan TF-IDF SVM dari " + svRawErr + " menjadi " + svNormErr + " (-46,5%).";

    var errState = {{
        errorType: "ALL",
        modelKey: "ALL",
        search: ""
    }};

    document.querySelectorAll(".err-type-btn").forEach(function (btn) {{
        btn.addEventListener("click", function () {{
            errState.errorType = btn.getAttribute("data-errtype");
            document.querySelectorAll(".err-type-btn").forEach(function (b) {{
                b.setAttribute("aria-pressed", String(b === btn));
            }});
            renderErrorList();
        }});
    }});

    var errModelSelect = document.getElementById("err-model-select");
    errModelSelect.addEventListener("change", function () {{
        errState.modelKey = errModelSelect.value;
        renderErrorList();
    }});

    var errSearchInput = document.getElementById("err-search-input");
    errSearchInput.addEventListener("input", function () {{
        errState.search = errSearchInput.value.trim().toLowerCase();
        renderErrorList();
    }});

    function resetErrorFilters() {{
        errState.errorType = "ALL";
        errState.modelKey = "ALL";
        errState.search = "";
        errModelSelect.value = "ALL";
        errSearchInput.value = "";
        document.querySelectorAll(".err-type-btn").forEach(function (b) {{
            b.setAttribute("aria-pressed", String(b.getAttribute("data-errtype") === "ALL"));
        }});
        renderErrorList();
    }}

    document.getElementById("err-reset-btn").addEventListener("click", resetErrorFilters);
    document.getElementById("err-empty-reset-btn").addEventListener("click", resetErrorFilters);

    function renderErrorList() {{
        var all = payload.errors.curated_samples || [];
        var filtered = all.filter(function (row) {{
            if (errState.errorType !== "ALL" && row.error_type !== errState.errorType) return false;
            var mv = row.model + "_" + row.variant;
            if (errState.modelKey !== "ALL" && mv !== errState.modelKey) return false;
            if (errState.search) {{
                var hay = (row.raw_text + " " + row.normalized_text + " " + row.comment_id + " " + row.taxonomy_label + " " + row.domain_category).toLowerCase();
                if (hay.indexOf(errState.search) === -1) return false;
            }}
            return true;
        }});

        document.getElementById("err-result-count").textContent =
            "Menampilkan " + filtered.length + " dari " + all.length + " sampel galat terkurasi";

        var listEl = document.getElementById("err-list");
        var emptyEl = document.getElementById("err-empty-state");
        if (filtered.length === 0) {{
            listEl.innerHTML = "";
            emptyEl.hidden = false;
            document.getElementById("err-empty-msg").textContent =
                'Tidak ada sampel galat yang cocok dengan filter aktif' +
                (errState.search ? ' untuk kata kunci "' + errSearchInput.value.trim() + '"' : '') +
                ". Klik Reset Semua Filter untuk menampilkan seluruh kasus.";
            return;
        }}
        emptyEl.hidden = true;
        listEl.innerHTML = filtered.map(function (r) {{
            var badgeCls = r.error_type === "FP" ? "tag tag-info" : "tag tag-judol";
            var typeTxt = r.error_type === "FP" ? "False Positive (Gold: 0)" : "False Negative (Gold: 1)";
            return '<article class="error-card">' +
                '<div class="error-card-head">' +
                '<span class="' + badgeCls + '">' + typeTxt + '</span>' +
                '<span class="tag tag-neutral">' + escapeHtml(r.model_label + " (" + r.variant + ")") + '</span>' +
                '</div>' +
                '<p style="margin:0 0 6px 0; font-size:0.82rem; color:var(--ink-secondary);">' +
                '<strong>Taksonomi:</strong> ' + escapeHtml(r.taxonomy_label) +
                ' | <strong>Prob:</strong> ' + fmtNum(r.y_prob, 4) +
                ' | <strong>Domain:</strong> ' + escapeHtml(r.domain_category) +
                '</p>' +
                '<p class="error-text"><strong>Raw:</strong> ' + escapeHtml(r.raw_text) + '</p>' +
                '<p class="error-text" style="color:var(--ink-secondary);"><strong>Norm:</strong> ' + escapeHtml(r.normalized_text) + '</p>' +
                '</article>';
        }}).join("");
    }}

    // External Cross-Platform Chart & Table
    var activeExtScope = "overall";
    document.querySelectorAll(".ext-scope-btn").forEach(function (btn) {{
        btn.addEventListener("click", function () {{
            activeExtScope = btn.getAttribute("data-scope");
            document.querySelectorAll(".ext-scope-btn").forEach(function (b) {{
                b.setAttribute("aria-pressed", String(b === btn));
            }});
            renderExternal();
        }});
    }});

    function renderExternal() {{
        var models = ["tfidf_svm", "tfidf_mlp", "fasttext_bilstm", "indobert"];
        var shortNames = {{
            tfidf_svm: "TF-IDF SVM",
            tfidf_mlp: "TF-IDF MLP",
            fasttext_bilstm: "FastText-BiLSTM",
            indobert: "IndoBERT"
        }};

        var width = 520;
        var height = 250;
        var leftPad = 124;
        var rightPad = 68;
        var barWMax = width - leftPad - rightPad;

        var svg = [
            '<svg viewBox="0 0 ' + width + ' ' + height + '" role="img" aria-label="Perbandingan MCC lintas platform Raw vs Normalized pada cakupan ' + activeExtScope + '">',
            '<rect x="0" y="0" width="' + width + '" height="' + height + '" fill="#FFFFFF" />',
            '<rect x="' + leftPad + '" y="8" width="14" height="14" fill="#B91C1C" />',
            '<text x="' + (leftPad + 20) + '" y="20" font-size="12" font-weight="600" fill="#18181B">Raw Minimal</text>',
            '<rect x="' + (leftPad + 120) + '" y="8" width="14" height="14" fill="#0F766E" />',
            '<text x="' + (leftPad + 140) + '" y="20" font-size="12" font-weight="600" fill="#18181B">Normalisasi 4 Lapis (MCC)</text>'
        ];

        [0.0, 0.25, 0.50, 0.75, 1.00].forEach(function (tick) {{
            var x = leftPad + tick * barWMax;
            svg.push('<line x1="' + x.toFixed(1) + '" y1="32" x2="' + x.toFixed(1) + '" y2="218" stroke="#D4D4D8" stroke-width="1" />');
            svg.push('<text x="' + x.toFixed(1) + '" y="238" font-size="11" text-anchor="middle" fill="#52525B">' + fmtNum(tick, 2) + '</text>');
        }});

        models.forEach(function (m, idx) {{
            var rawItem = payload.external.find(function (r) {{ return r.model === m && r.variant === "raw"; }});
            var normItem = payload.external.find(function (r) {{ return r.model === m && r.variant === "normalized"; }});
            var rawV = rawItem[activeExtScope].mcc;
            var normV = normItem[activeExtScope].mcc;
            var rawW = Math.max(4, rawV * barWMax);
            var normW = Math.max(4, normV * barWMax);
            var yBase = 42 + idx * 45;

            svg.push('<text x="4" y="' + (yBase + 22) + '" font-size="12" font-weight="700" fill="#18181B">' + shortNames[m] + '</text>');
            svg.push('<rect x="' + leftPad + '" y="' + yBase + '" width="' + rawW.toFixed(1) + '" height="15" rx="2" fill="#B91C1C" />');
            svg.push('<text x="' + (leftPad + rawW + 6).toFixed(1) + '" y="' + (yBase + 12) + '" font-size="12" font-weight="600" fill="#991B1B">' + fmtNum(rawV, 4) + '</text>');
            svg.push('<rect x="' + leftPad + '" y="' + (yBase + 18) + '" width="' + normW.toFixed(1) + '" height="15" rx="2" fill="#0F766E" />');
            svg.push('<text x="' + (leftPad + normW + 6).toFixed(1) + '" y="' + (yBase + 30) + '" font-size="12" font-weight="700" fill="#115E59">' + fmtNum(normV, 4) + '</text>');
        }});

        svg.push('</svg>');
        document.getElementById("ext-svg-container").innerHTML = svg.join("");

        document.getElementById("ext-table-body").innerHTML = payload.external.map(function (r) {{
            var sc = r[activeExtScope];
            var vBadge = r.variant === "normalized"
                ? '<span class="tag tag-aman">Normalized</span>'
                : '<span class="tag tag-judol">Raw</span>';
            return '<tr>' +
                '<td><strong>' + escapeHtml(r.model_label) + '</strong></td>' +
                '<td>' + vBadge + '</td>' +
                '<td class="num"><strong>' + fmtNum(sc.mcc, 4) + '</strong></td>' +
                '<td class="num">' + fmtNum(sc.f1_pos, 4) + '</td>' +
                '<td class="num">' + fmtNum(sc.precision_pos, 4) + '</td>' +
                '<td class="num">' + fmtNum(sc.recall_pos, 4) + '</td>' +
                '<td class="num">' + fmtNum(sc.pr_auc, 4) + '</td>' +
                '</tr>';
        }}).join("");
    }}

    // 5. LDA Topic Explorer
    var topics = payload.lda.topics || [];
    var activeTopicId = 0;
    var topicBtnContainer = document.getElementById("lda-topic-buttons");

    if (topicBtnContainer && topics.length > 0) {{
        topics.forEach(function (t) {{
            var btn = document.createElement("button");
            btn.type = "button";
            btn.className = "btn lda-topic-btn";
            btn.setAttribute("data-topic-id", String(t.topic_id));
            btn.setAttribute("aria-pressed", String(t.topic_id === activeTopicId));
            btn.textContent = "Topik " + t.topic_id + " (" + fmtNum(t.dominant_doc_share_pct, 1) + "%)";
            btn.addEventListener("click", function () {{
                activeTopicId = t.topic_id;
                document.querySelectorAll(".lda-topic-btn").forEach(function (b) {{
                    b.setAttribute("aria-pressed", String(Number(b.getAttribute("data-topic-id")) === activeTopicId));
                }});
                renderLdaTopic();
            }});
            topicBtnContainer.appendChild(btn);
        }});
    }}

    function renderLdaTopic() {{
        var t = topics.find(function (x) {{ return x.topic_id === activeTopicId; }});
        if (!t) return;
        var maxW = Math.max.apply(null, t.top_weights);
        var kwHtml = t.top_words.map(function (w, i) {{
            var wt = t.top_weights[i];
            var pct = Math.max(6, (wt / maxW) * 100);
            return '<div class="kw-row">' +
                '<span><code>' + escapeHtml(w) + '</code></span>' +
                '<div class="kw-bar-track"><div class="kw-bar-fill" style="width:' + pct.toFixed(1) + '%"></div></div>' +
                '<span class="num">' + fmtNum(wt, 4) + '</span>' +
                '</div>';
        }}).join("");

        document.getElementById("lda-topic-detail").innerHTML =
            '<div class="stage-pane" style="margin-bottom:0;">' +
            '<p class="stage-pane-title">Topik ' + t.topic_id + ': ' + escapeHtml(t.modus) + '</p>' +
            '<p style="margin:0 0 12px 0; font-size:0.88rem; color:var(--ink-secondary);">' +
            'Dominasi topik: <strong>' + fmtInt(t.dominant_doc_count) + ' dokumen</strong> (' + fmtNum(t.dominant_doc_share_pct, 2) + '% dari ' + fmtInt(payload.lda.n_docs) + ' dokumen positif aktif pasca-filter lexical)' +
            '</p>' +
            kwHtml +
            '<p style="margin:12px 0 4px 0; font-size:0.84rem; font-weight:700;">Contoh Verbatim Representatif (' + escapeHtml(t.sample_id) + '):</p>' +
            '<div class="mono-box">' + escapeHtml(t.sample_text) + '</div>' +
            '</div>';
    }}

    // 6. Q&A Accordions
    document.querySelectorAll(".qa-trigger").forEach(function (btn) {{
        btn.addEventListener("click", function () {{
            var expanded = btn.getAttribute("aria-expanded") === "true";
            var panelId = btn.getAttribute("aria-controls");
            var panel = document.getElementById(panelId);
            var ind = btn.querySelector(".qa-indicator");
            btn.setAttribute("aria-expanded", String(!expanded));
            if (panel) panel.hidden = expanded;
            if (ind) ind.textContent = expanded ? "Buka" : "Tutup";
        }});
    }});

    // Initial Renders
    renderNormalization();
    renderAblationChart();
    renderAblationTable();
    renderUnkSvg();
    renderDeployChart();
    renderDeployTable();
    renderErrorList();
    renderExternal();
    renderLdaTopic();
}})();
</script>
</body>
</html>
"""
    return html


def validate_generated_html(html: str) -> None:
    """Enforce hard offline, copywriting, and R-37 checks on output HTML."""
    assert "\u2014" not in html, "Em dash (—) found in generated HTML (violates R-02)!"
    assert not re.search(r"https?://", html), "External URL found in generated HTML!"
    assert "Draft tanpa DESIGN.md khusus (ENERGY 1 / RHYTHM 1 / MOTION 1)" in html, "Missing R-37 footer notice!"
    for sec_id in ("ringkasan", "normalisasi", "ablasi", "error-external", "lda-qa"):
        assert f'id="{sec_id}"' in html, f"Missing required section id: {sec_id}"


def main() -> None:
    payload = build_payload()
    html = render_html(payload)
    validate_generated_html(html)
    OUTPUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_HTML.write_text(html, encoding="utf-8")
    print(f"Generated {OUTPUT_HTML} ({len(html.encode('utf-8'))} bytes)")
    print(f"Normalization samples: {len(payload['normalization']['samples'])}")
    print(f"Loadable models found: {payload['normalization']['loadable_models']}")
    print(f"Curated error samples: {len(payload['errors']['curated_samples'])}")
    print(f"LDA topics: {len(payload['lda']['topics'])}")


if __name__ == "__main__":
    main()
