import ast
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = sys.executable
MOD_08_PATH = PROJECT_ROOT / "src" / "08_lda_clustering_error.py"
MOD_09_PATH = PROJECT_ROOT / "src" / "09_benchmark_and_external.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod08 = _load_module("downstream_08_test", MOD_08_PATH)
mod09 = _load_module("downstream_09_test", MOD_09_PATH)


def _write_synthetic_gold_csv(path: Path) -> Path:
    rows = [
        # Positive Judol rows (clusters: slot hype, deposit/wd, togel)
        ("c_pos_01", "Gaming Esports", "judol_candidate_unique", "Pulau777 gacor maxwin hari ini slot terbaik", 1),
        ("c_pos_02", "Gaming Esports", "judol_candidate_unique", "Mona4d gacor jp besar maxwin slot", 1),
        ("c_pos_03", "Gaming Esports", "judol_candidate_unique", "Pulauwin resmi maxwin gacor tiap hari", 1),
        ("c_pos_04", "Umum / Snowball", "judol_candidate_unique", "Depo 50 ribu langsung wd jutaan saldo cair", 1),
        ("c_pos_05", "Umum / Snowball", "judol_candidate_unique", "Modal receh depo cepet wd lancar banget", 1),
        ("c_pos_06", "Umum / Snowball", "judol_candidate_unique", "Baru deposit langsung cair wd kilat", 1),
        ("c_pos_07", "Politik & Debat Live", "judol_candidate_unique", "Togel 4d angka jitu keluaran hk sgp akurat", 1),
        ("c_pos_08", "Politik & Debat Live", "judol_candidate_unique", "Prediksi angka togel 4d sgp hk tembus terus", 1),
        ("c_pos_09", "Politik & Debat Live", "judol_candidate_unique", "Pasang angka togel 4d prediksi jitu malam ini", 1),
        ("c_pos_10", "Sepak Bola & Podcast Olahraga", "judol_candidate_unique", "P/U/L/A/U/W/I/N", 1),
        ("c_pos_11", "Sepak Bola & Podcast Olahraga", "judol_candidate_unique", "wd", 1),
        ("c_pos_12", "Umum / Snowball", "judol_candidate_unique", "Kemarin coba akhirnya cair juga lumayan", 1),
        # Negative rows (hard negatives, anti-judol, whitelist, bot template fp)
        ("c_neg_01", "Sepak Bola & Podcast Olahraga", "hard_negative", "Timnas gacor banget menang 2-1 lawan rival", 0),
        ("c_neg_02", "Politik & Debat Live", "hard_negative", "Stop deposit berhenti judi online haram bikin hancur", 0),
        ("c_neg_03", "Sepak Bola & Podcast Olahraga", "hard_negative", "Nonton analisis Sport77 tentang Liga 1 2026", 0),
        ("c_neg_04", "Kuliner & Hiburan Umum", "normal_stratified", "Cek bio ya kak rekomendasi terbaik auto cuan 🔥🔥🔥", 0),
        ("c_neg_05", "Kuliner & Hiburan Umum", "normal_stratified", "Resep mie goreng enak banget mantap", 0),
        ("c_neg_06", "Gaming Esports", "normal_stratified", "Mabar push rank malam ini seru abis", 0),
    ]
    df = pd.DataFrame(
        rows,
        columns=["comment_id", "domain_category", "sampling_bucket", "raw_text", "gold_label"],
    )
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _fit_smoke_tfidf_svm(gold_csv: Path, models_dir: Path, variant: str = "normalized") -> Path:
    df = pd.read_csv(gold_csv, encoding="utf-8-sig")
    norm_raw, norm_4layer = mod09.get_normalizers()
    if variant == "raw":
        texts = [norm_raw(t) for t in df["raw_text"].tolist()]
    else:
        texts = [norm_4layer(t, profile="lexical", return_meta=False) for t in df["raw_text"].tolist()]
    y = df["gold_label"].astype(int).to_numpy()

    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), smooth_idf=True, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), smooth_idf=True, sublinear_tf=True)),
        ]
    )
    base_svc = LinearSVC(class_weight="balanced", random_state=42)
    clf = CalibratedClassifierCV(base_svc, cv=3)
    pipe = Pipeline([("features", features), ("clf", clf)])
    pipe.fit(texts, y)

    models_dir.mkdir(parents=True, exist_ok=True)
    out_path = models_dir / f"tfidf_svm_{variant}.joblib"
    joblib.dump(pipe, out_path)
    return out_path


def test_modules_import_without_optional_heavy_packages():
    forbidden = {"gensim", "pyLDAvis", "matplotlib", "seaborn", "umap", "torch", "transformers", "psutil"}
    for path in (MOD_08_PATH, MOD_09_PATH):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        top_level: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_level.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level.add(node.module.split(".")[0])
        assert not (top_level & forbidden), f"{path.name} has top-level forbidden imports: {top_level & forbidden}"

    assert mod08.SEED == 42
    assert mod09.SEED == 42
    assert callable(mod08.run_text_clustering)
    assert callable(mod08.run_error_and_ablation_analysis)
    assert callable(mod09.benchmark_model)
    assert callable(mod09.evaluate_external_test_set)


def test_safe_cluster_metrics_handles_all_noise_and_single_cluster():
    X = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [0.2, 0.8]])
    all_noise = mod08.safe_cluster_metrics(X, np.array([-1, -1, -1, -1]))
    assert all_noise["metrics_status"] == "all_noise"
    assert all_noise["silhouette_score"] is None
    assert all_noise["davies_bouldin_score"] is None
    assert all_noise["noise_ratio"] == 1.0

    single = mod08.safe_cluster_metrics(X, np.array([0, 0, -1, 0]))
    assert single["metrics_status"] == "single_cluster"
    assert single["silhouette_score"] is None
    assert single["davies_bouldin_score"] is None
    assert single["n_clusters"] == 1
    assert single["n_noise"] == 1


def test_text_clustering_on_synthetic_positive_docs(tmp_path: Path):
    gold_csv = _write_synthetic_gold_csv(tmp_path / "gold.csv")
    out_dir = tmp_path / "out_cluster"

    res = mod08.run_text_clustering(gold_csv=gold_csv, output_dir=out_dir, seed=42, smoke_test=True)
    comp_path = out_dir / "metrics" / "clustering_comparison.json"
    assert comp_path.exists()

    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    assert comp["seed"] == 42
    assert comp["n_positive_docs"] == 12
    assert "tfidf_svd" in comp["representations"]
    tfidf_rep = comp["representations"]["tfidf_svd"]

    assert tfidf_rep["n_dims"] <= 50
    for algo in ("kmeans", "agglomerative_ward", "dbscan"):
        assert algo in tfidf_rep
        assert "best" in tfidf_rep[algo]

    assert tfidf_rep["kmeans"]["best"]["silhouette_score"] is not None
    assert tfidf_rep["kmeans"]["best"]["davies_bouldin_score"] is not None
    assert tfidf_rep["agglomerative_ward"]["best"]["silhouette_score"] is not None
    assert tfidf_rep["agglomerative_ward"]["best"]["davies_bouldin_score"] is not None
    assert comp["representations"]["fasttext_mean"]["status"] == "skipped_model_not_found"
    assert res["n_positive_docs"] == 12


def test_text_clustering_determinism_seed42(tmp_path: Path):
    gold_csv = _write_synthetic_gold_csv(tmp_path / "gold.csv")
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"

    r1 = mod08.run_text_clustering(gold_csv=gold_csv, output_dir=out1, seed=42, smoke_test=True)
    r2 = mod08.run_text_clustering(gold_csv=gold_csv, output_dir=out2, seed=42, smoke_test=True)

    assert r1["representations"]["tfidf_svd"]["kmeans"]["best"] == r2["representations"]["tfidf_svd"]["kmeans"]["best"]
    assert (
        r1["representations"]["tfidf_svd"]["agglomerative_ward"]["best"]
        == r2["representations"]["tfidf_svd"]["agglomerative_ward"]["best"]
    )


def test_error_analysis_taxonomy_and_ablation_summary(tmp_path: Path):
    gold_csv = _write_synthetic_gold_csv(tmp_path / "gold.csv")
    out_dir = tmp_path / "out_err"
    metrics_dir = out_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # Create synthetic OOF CSVs (raw vs normalized for tfidf_svm, plus indobert normalized)
    oof_svm_raw = pd.DataFrame(
        [
            ("c_pos_10", 0, 1, 0.25, 0, "Sepak Bola & Podcast Olahraga", "judol_candidate_unique"),  # FN obfuscated
            ("c_pos_11", 0, 1, 0.30, 0, "Sepak Bola & Podcast Olahraga", "judol_candidate_unique"),  # FN short_text
            ("c_pos_12", 1, 1, 0.35, 0, "Umum / Snowball", "judol_candidate_unique"),               # FN implicit
            ("c_neg_01", 0, 0, 0.80, 1, "Sepak Bola & Podcast Olahraga", "hard_negative"),          # FP slang_hard_negative
            ("c_neg_02", 1, 0, 0.85, 1, "Politik & Debat Live", "hard_negative"),                   # FP anti_judol_negation
            ("c_neg_03", 1, 0, 0.72, 1, "Sepak Bola & Podcast Olahraga", "hard_negative"),          # FP entity_whitelist
            ("c_neg_04", 0, 0, 0.65, 1, "Kuliner & Hiburan Umum", "normal_stratified"),             # FP bot_template_fp
            ("c_neg_05", 1, 0, 0.10, 0, "Kuliner & Hiburan Umum", "normal_stratified"),             # TN
            ("c_pos_01", 0, 1, 0.92, 1, "Gaming Esports", "judol_candidate_unique"),                # TP
            ("c_pos_04", 1, 1, 0.89, 1, "Umum / Snowball", "judol_candidate_unique"),               # TP
        ],
        columns=["comment_id", "fold", "y_true", "y_prob", "y_pred", "domain_category", "sampling_bucket"],
    )
    oof_svm_raw.to_csv(metrics_dir / "oof_tfidf_svm_raw.csv", index=False, encoding="utf-8-sig")

    oof_svm_norm = oof_svm_raw.copy()
    # Fix obfuscated FN & anti-judol FP in normalized variant
    oof_svm_norm.loc[oof_svm_norm["comment_id"] == "c_pos_10", ["y_prob", "y_pred"]] = [0.95, 1]
    oof_svm_norm.loc[oof_svm_norm["comment_id"] == "c_neg_02", ["y_prob", "y_pred"]] = [0.15, 0]
    oof_svm_norm.to_csv(metrics_dir / "oof_tfidf_svm_normalized.csv", index=False, encoding="utf-8-sig")

    eval_raw = {
        "model": "tfidf_svm",
        "variant": "raw",
        "seed": 42,
        "summary_mean_std": {
            "mcc": {"mean": 0.40, "std": 0.05},
            "f1_pos": {"mean": 0.65, "std": 0.04},
            "precision_pos": {"mean": 0.60, "std": 0.05},
            "recall_pos": {"mean": 0.70, "std": 0.04},
            "pr_auc": {"mean": 0.72, "std": 0.03},
        },
        "per_fold": [{"fold": 0, "mcc": 0.40}, {"fold": 1, "mcc": 0.40}],
        "oof_overall": {"mcc": 0.40, "f1_pos": 0.65, "precision_pos": 0.60, "recall_pos": 0.70, "pr_auc": 0.72},
    }
    eval_norm = {
        "model": "tfidf_svm",
        "variant": "normalized",
        "seed": 42,
        "summary_mean_std": {
            "mcc_mean": 0.75,
            "mcc_std": 0.03,
            "f1_pos_mean": 0.85,
            "f1_pos_std": 0.02,
            "precision_pos_mean": 0.84,
            "precision_pos_std": 0.02,
            "recall_pos_mean": 0.86,
            "recall_pos_std": 0.03,
            "pr_auc_mean": 0.91,
            "pr_auc_std": 0.01,
        },
        "per_fold": [{"fold": 0, "mcc": 0.75}, {"fold": 1, "mcc": 0.75}],
        "oof_overall": {"mcc": 0.75, "f1_pos": 0.85, "precision_pos": 0.84, "recall_pos": 0.86, "pr_auc": 0.91},
    }
    eval_indobert = {
        "model": "indobert",
        "variant": "normalized",
        "seed": 42,
        "summary_mean_std": {"mcc": {"mean": 0.92, "std": 0.01}, "f1_pos": {"mean": 0.95, "std": 0.01}},
        "per_fold": [{"fold": 0, "mcc": 0.92}],
        "extra": {"unk_token_rate": 0.0025},
    }
    (metrics_dir / "eval_tfidf_svm_raw.json").write_text(json.dumps(eval_raw), encoding="utf-8")
    (metrics_dir / "eval_tfidf_svm_normalized.json").write_text(json.dumps(eval_norm), encoding="utf-8")
    (metrics_dir / "eval_indobert_normalized.json").write_text(json.dumps(eval_indobert), encoding="utf-8")

    summary = mod08.run_error_and_ablation_analysis(
        gold_csv=gold_csv,
        metrics_dir=metrics_dir,
        output_dir=out_dir,
        seed=42,
    )
    ablation_csv = out_dir / "metrics" / "ablation_summary_table.csv"
    error_csv = out_dir / "metrics" / "error_analysis_report.csv"
    assert ablation_csv.exists()
    assert error_csv.exists()

    ab_df = pd.read_csv(ablation_csv)
    assert len(ab_df) == 3
    svm_norm_row = ab_df[(ab_df["model"] == "tfidf_svm") & (ab_df["variant"] == "normalized")].iloc[0]
    assert svm_norm_row["delta_mcc"] == pytest.approx(0.35, abs=1e-6)
    assert svm_norm_row["delta_f1"] == pytest.approx(0.20, abs=1e-6)
    assert "0.7500 +/- 0.0300" == svm_norm_row["mcc_mean_sd"]

    indo_row = ab_df[ab_df["model"] == "indobert"].iloc[0]
    assert indo_row["unk_token_rate"] == pytest.approx(0.0025, abs=1e-6)

    err_df = pd.read_csv(error_csv)
    raw_errs = err_df[(err_df["model"] == "tfidf_svm") & (err_df["variant"] == "raw")]
    tags_by_cid = dict(zip(raw_errs["comment_id"], raw_errs["error_taxonomy"]))
    assert tags_by_cid["c_pos_10"] == "obfuscated_fn"
    assert tags_by_cid["c_pos_11"] == "short_text_fn"
    assert tags_by_cid["c_neg_01"] == "slang_hard_negative"
    assert tags_by_cid["c_neg_02"] == "anti_judol_negation"
    assert tags_by_cid["c_neg_03"] == "entity_whitelist"
    assert tags_by_cid["c_neg_04"] == "bot_template_fp"
    assert summary["total_error_rows"] == len(err_df)


def test_ablation_backfills_from_oof_csv_when_eval_json_missing(tmp_path: Path):
    gold_csv = _write_synthetic_gold_csv(tmp_path / "gold.csv")
    out_dir = tmp_path / "out_oof_only"
    metrics_dir = out_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    oof_df = pd.DataFrame(
        [
            ("c_pos_01", 0, 1, 0.90, 1, "Gaming Esports", "judol_candidate_unique"),
            ("c_neg_01", 0, 0, 0.20, 0, "Sepak Bola & Podcast Olahraga", "hard_negative"),
            ("c_pos_04", 1, 1, 0.85, 1, "Umum / Snowball", "judol_candidate_unique"),
            ("c_neg_05", 1, 0, 0.15, 0, "Kuliner & Hiburan Umum", "normal_stratified"),
        ],
        columns=["comment_id", "fold", "y_true", "y_prob", "y_pred", "domain_category", "sampling_bucket"],
    )
    oof_df.to_csv(metrics_dir / "oof_tfidf_mlp_normalized.csv", index=False, encoding="utf-8-sig")

    mod08.run_error_and_ablation_analysis(gold_csv=gold_csv, metrics_dir=metrics_dir, output_dir=out_dir)
    ab_df = pd.read_csv(out_dir / "metrics" / "ablation_summary_table.csv")
    assert len(ab_df) == 1
    assert ab_df.iloc[0]["model"] == "tfidf_mlp"
    assert ab_df.iloc[0]["mcc_mean"] == pytest.approx(1.0, abs=1e-6)
    assert ab_df.iloc[0]["f1_pos_mean"] == pytest.approx(1.0, abs=1e-6)


def test_08_cli_stages_clustering_error_runs_locally(tmp_path: Path):
    gold_csv = _write_synthetic_gold_csv(tmp_path / "gold.csv")
    out_dir = tmp_path / "cli_out"
    cmd = [
        PYTHON_EXE,
        str(MOD_08_PATH),
        "--stages",
        "clustering,error",
        "--gold-csv",
        str(gold_csv),
        "--metrics-dir",
        str(out_dir / "metrics"),
        "--output-dir",
        str(out_dir),
        "--smoke-test",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    assert (out_dir / "metrics" / "clustering_comparison.json").exists()
    assert (out_dir / "metrics" / "ablation_summary_table.csv").exists()
    assert (out_dir / "metrics" / "error_analysis_report.csv").exists()


def test_08_cli_parse_stages_validation():
    assert mod08.parse_stages("error, clustering") == ["clustering", "error"]
    assert mod08.parse_stages("all") == ["lda", "clustering", "error"]
    with pytest.raises(ValueError, match="Unknown stage"):
        mod08.parse_stages("clustering,invalid_stage")


def test_09_isolated_subprocess_benchmark_accumulates_entries(tmp_path: Path):
    gold_csv = _write_synthetic_gold_csv(tmp_path / "gold.csv")
    models_dir = tmp_path / "models"
    _fit_smoke_tfidf_svm(gold_csv, models_dir, variant="normalized")
    _fit_smoke_tfidf_svm(gold_csv, models_dir, variant="raw")
    bench_json = tmp_path / "metrics" / "deployment_benchmark.json"

    for variant in ("normalized", "raw"):
        cmd = [
            PYTHON_EXE,
            str(MOD_09_PATH),
            "--mode",
            "benchmark",
            "--model",
            "tfidf_svm",
            "--variant",
            variant,
            "--n-samples",
            "16",
            "--warmup",
            "3",
            "--output-json",
            str(bench_json),
            "--models-dir",
            str(models_dir),
            "--gold-csv",
            str(gold_csv),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"

    assert bench_json.exists()
    payload = json.loads(bench_json.read_text(encoding="utf-8"))
    assert "tfidf_svm_normalized" in payload
    assert "tfidf_svm_raw" in payload

    entry = payload["tfidf_svm_normalized"]
    assert entry["model"] == "tfidf_svm"
    assert entry["variant"] == "normalized"
    assert entry["n_samples"] == 16
    assert entry["warmup"] == 3
    assert entry["batch_1"]["model_only"]["mean_ms"] >= 0.0
    assert entry["batch_1"]["model_only"]["p50_ms"] >= 0.0
    assert entry["batch_1"]["model_only"]["p95_ms"] >= 0.0
    assert entry["batch_1"]["end_to_end"]["mean_ms"] >= 0.0
    assert entry["batch_1"]["end_to_end"]["p50_ms"] >= 0.0
    assert entry["batch_1"]["end_to_end"]["p95_ms"] >= 0.0
    assert entry["batch_32"]["model_only_throughput_cps"] > 0.0
    assert entry["batch_32"]["end_to_end_throughput_cps"] > 0.0
    assert entry["resources"]["peak_cpu_ram_mb"] >= 0.0
    assert entry["resources"]["peak_gpu_vram_mb"] == 0.0
    assert entry["resources"]["disk_artifact_size_mb"] > 0.0
    assert "cpu_count" in entry["machine_specs"]


def test_09_external_evaluator_graceful_skip_when_missing(tmp_path: Path):
    missing_csv = tmp_path / "does_not_exist.csv"
    out_dir = tmp_path / "out_skip"
    cmd = [
        PYTHON_EXE,
        str(MOD_09_PATH),
        "--mode",
        "external",
        "--external-csv",
        str(missing_csv),
        "--models-dir",
        str(tmp_path / "models"),
        "--output-dir",
        str(out_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"

    ext_json = out_dir / "metrics" / "external_test_results.json"
    assert ext_json.exists()
    data = json.loads(ext_json.read_text(encoding="utf-8"))
    assert data["status"] == "skipped_external_test_not_found"
    assert data["results"] == {}


def test_09_external_evaluator_scores_saved_models_on_temp_csv(tmp_path: Path):
    gold_csv = _write_synthetic_gold_csv(tmp_path / "gold.csv")
    models_dir = tmp_path / "models"
    _fit_smoke_tfidf_svm(gold_csv, models_dir, variant="normalized")

    ext_csv = tmp_path / "external_test_set.csv"
    ext_rows = [
        ("TikTok", "Pulau777 gacor maxwin slot terpercaya", 1),
        ("TikTok", "Mona4d depo cepat langsung wd", 1),
        ("X", "P/U/L/A/U/W/I/N slot gacor hari ini", 1),
        ("X", "Timnas gacor menang 2-1 di Liga 1", 0),
        ("TikTok", "Stop deposit judi online haram", 0),
        ("X", "Resep mie goreng enak banget", 0),
    ]
    pd.DataFrame(ext_rows, columns=["platform", "raw_text", "gold_label"]).to_csv(
        ext_csv, index=False, encoding="utf-8-sig"
    )

    out_dir = tmp_path / "out_ext"
    res = mod09.evaluate_external_test_set(
        external_csv=ext_csv,
        models_dir=models_dir,
        output_json=out_dir / "metrics" / "external_test_results.json",
        seed=42,
    )
    assert res["status"] == "completed"
    assert res["n_evaluated_rows"] == 6
    assert "tfidf_svm_normalized" in res["results"]
    metrics = res["results"]["tfidf_svm_normalized"]["metrics"]
    assert -1.0 <= metrics["mcc"] <= 1.0
    assert 0.0 <= metrics["f1_pos"] <= 1.0
    assert metrics["pr_auc"] is not None
    assert metrics["roc_auc"] is not None
    assert "TikTok" in res["results"]["tfidf_svm_normalized"]["per_platform"]
    assert "X" in res["results"]["tfidf_svm_normalized"]["per_platform"]


def test_09_cli_eval_external_flag_and_validation(tmp_path: Path):
    parser = mod09.build_arg_parser()
    args = parser.parse_args(["--eval-external", "--smoke-test"])
    assert args.eval_external is True
    assert args.smoke_test is True

    # --mode benchmark without --model should fail cleanly with SystemExit(2)
    with pytest.raises(SystemExit) as exc_info:
        mod09.main(["--mode", "benchmark"])
    assert exc_info.value.code == 2


def test_09_load_saved_model_validation_and_sklearn_mlp(tmp_path: Path):
    from sklearn.neural_network import MLPClassifier

    gold_csv = _write_synthetic_gold_csv(tmp_path / "gold.csv")
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(gold_csv, encoding="utf-8-sig")
    _, norm_4layer = mod09.get_normalizers()
    texts = [norm_4layer(t, profile="lexical", return_meta=False) for t in df["raw_text"].tolist()]
    y = df["gold_label"].astype(int).to_numpy()
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer="word")),
            ("clf", MLPClassifier(hidden_layer_sizes=(8,), max_iter=300, random_state=42)),
        ]
    )
    pipe.fit(texts, y)
    joblib.dump(pipe, models_dir / "tfidf_mlp_normalized.joblib")

    handle = mod09.load_saved_model("tfidf_mlp", "normalized", models_dir=models_dir)
    assert handle.backend_info == "sklearn_mlp_joblib"
    assert handle.disk_size_mb > 0.0
    probs = handle.predict_probs(["pulau777 gacor maxwin", "mabar seru malam ini"])
    assert probs.shape == (2,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    with pytest.raises(FileNotFoundError):
        mod09.load_saved_model("tfidf_svm", "raw", models_dir=models_dir)
    with pytest.raises(ValueError, match="Unsupported model"):
        mod09.load_saved_model("unknown_model", "raw", models_dir=models_dir)


def test_09_benchmark_determinism_same_inputs(tmp_path: Path):
    gold_csv = _write_synthetic_gold_csv(tmp_path / "gold.csv")
    models_dir = tmp_path / "models"
    _fit_smoke_tfidf_svm(gold_csv, models_dir, variant="normalized")

    j1 = tmp_path / "b1.json"
    j2 = tmp_path / "b2.json"
    e1 = mod09.benchmark_model(
        model_name="tfidf_svm",
        variant="normalized",
        n_samples=12,
        warmup=2,
        output_json=j1,
        models_dir=models_dir,
        gold_csv=gold_csv,
        seed=42,
        smoke_test=True,
    )
    e2 = mod09.benchmark_model(
        model_name="tfidf_svm",
        variant="normalized",
        n_samples=12,
        warmup=2,
        output_json=j2,
        models_dir=models_dir,
        gold_csv=gold_csv,
        seed=42,
        smoke_test=True,
    )
    assert e1["n_samples"] == e2["n_samples"] == 12
    assert e1["resources"]["disk_artifact_size_mb"] == e2["resources"]["disk_artifact_size_mb"]
    assert e1["batch_1"]["model_only"]["n_samples"] == e2["batch_1"]["model_only"]["n_samples"] == 12


@pytest.mark.skipif(
    importlib.util.find_spec("gensim") is None,
    reason="gensim is not installed in local .venv",
)
def test_08_lda_smoke_when_gensim_installed(tmp_path: Path):
    gold_csv = _write_synthetic_gold_csv(tmp_path / "gold.csv")
    out_dir = tmp_path / "out_lda"
    res = mod08.run_lda_topic_modeling(
        gold_csv=gold_csv,
        output_dir=out_dir,
        k_min=2,
        k_max=3,
        seed=42,
        smoke_test=True,
    )
    assert (out_dir / "metrics" / "lda_coherence_summary.json").exists()
    assert (out_dir / "metrics" / "lda_top_keywords.csv").exists()
    assert res["best_k"] in (2, 3)
