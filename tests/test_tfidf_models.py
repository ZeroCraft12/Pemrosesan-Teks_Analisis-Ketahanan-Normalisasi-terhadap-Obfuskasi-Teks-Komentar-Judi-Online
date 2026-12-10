import csv
import importlib.util
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TFIDF_MOD_PATH = PROJECT_ROOT / "src" / "05_train_tfidf_models.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tfidf_mod = _load_module("train_tfidf_models_test", TFIDF_MOD_PATH)


def _write_synthetic_splits_and_gold(
    base_dir: Path,
    n_per_fold: int = 24,
    n_folds: int = 5,
    inject_leakage: bool = False,
) -> tuple[Path, Path, pd.DataFrame]:
    """Create grouped synthetic splits + gold CSVs with realistic judol obfuscation & hard negatives."""
    pos_texts = [
        "Daftar di 𝑴0𝑵𝑨4𝑫 gacor maxwin jp terus bos",
        "Main diPulau777 auto wede cepat gachor",
        "P/U/L/A/U/W/I/N modal receh langsung jakpot",
        "𝘼𝐸ЯО88 resmi pasti cair bonus member",
        "P͟͟U͟͟L͟͟A͟͟U͟͟W͟͟I͟͟N͟͟ g4c0r jepey tiap hari",
        "buruan gabung s1ap46 wede lancar no tipu",
    ]
    neg_texts = [
        "Timnas bermain gacor banget menang 2-1 lawan rival",
        "Nonton sport77 bareng temen sambil ngopi santai",
        "Stop deposit judi online jangan jadi korban bot judol",
        "Match liga1 seru cr7 tetap tampil bagus di lapangan",
        "@user\u200b penjelasannya sangat jelas dan bermanfaat",
        "Berhenti main judol blokir semua akun spam komentar",
    ]
    domains = ["Gaming Esports", "Sepak Bola & Podcast Olahraga", "Umum / Snowball"]

    gold_rows: list[dict] = []
    split_rows: list[dict] = []
    idx = 0
    for fold_id in range(n_folds):
        n_pos = n_per_fold // 2
        n_neg = n_per_fold - n_pos
        for j in range(n_pos):
            idx += 1
            cid = f"cid_pos_{idx:04d}"
            grp = "leaked_group_key" if (inject_leakage and fold_id in (0, 1) and j == 0) else f"grp_p_{fold_id}_{j // 2}"
            dom = domains[idx % len(domains)]
            text = f"{pos_texts[(idx + fold_id) % len(pos_texts)]} unikp{idx}"
            gold_rows.append(
                {
                    "comment_id": cid,
                    "video_id": f"vid{fold_id}",
                    "domain_category": dom,
                    "source_batch": "v2_extra",
                    "sampling_bucket": "judol_candidate_unique",
                    "raw_text": text,
                    "llm_label": 1,
                    "llm_confidence": 0.98,
                    "gold_label": 1,
                    "annotator_id": "ariq",
                    "normalized_group_key": grp,
                }
            )
            split_rows.append(
                {
                    "comment_id": cid,
                    "gold_label": 1,
                    "normalized_group_key": grp,
                    "domain_category": dom,
                    "sampling_bucket": "judol_candidate_unique",
                    "fold": fold_id,
                }
            )
        for j in range(n_neg):
            idx += 1
            cid = f"cid_neg_{idx:04d}"
            grp = f"grp_n_{fold_id}_{j // 2}"
            dom = domains[idx % len(domains)]
            bucket = "hard_negative" if j % 2 == 0 else "normal_stratified"
            text = f"{neg_texts[(idx + fold_id) % len(neg_texts)]} unikn{idx}"
            gold_rows.append(
                {
                    "comment_id": cid,
                    "video_id": f"vid{fold_id}",
                    "domain_category": dom,
                    "source_batch": "v2_extra",
                    "sampling_bucket": bucket,
                    "raw_text": text,
                    "llm_label": 0,
                    "llm_confidence": 0.97,
                    "gold_label": 0,
                    "annotator_id": "renaldo",
                    "normalized_group_key": grp,
                }
            )
            split_rows.append(
                {
                    "comment_id": cid,
                    "gold_label": 0,
                    "normalized_group_key": grp,
                    "domain_category": dom,
                    "sampling_bucket": bucket,
                    "fold": fold_id,
                }
            )

    base_dir.mkdir(parents=True, exist_ok=True)
    splits_csv = base_dir / "cv_splits.csv"
    gold_csv = base_dir / "gold_labeled.csv"
    pd.DataFrame(split_rows).to_csv(splits_csv, index=False, encoding="utf-8-sig")
    pd.DataFrame(gold_rows).to_csv(gold_csv, index=False, encoding="utf-8-sig")
    return splits_csv, gold_csv, pd.DataFrame(gold_rows)


def test_module_import_and_torch_lazy_fallback(monkeypatch):
    # Importing 05_train_tfidf_models must not require torch in sys.modules.
    if not tfidf_mod.is_torch_available():
        assert "torch" not in sys.modules
        assert tfidf_mod.resolve_mlp_backend("auto") == "sklearn"
        with pytest.raises(RuntimeError, match="torch is not installed"):
            tfidf_mod.resolve_mlp_backend("pytorch")

    assert tfidf_mod.resolve_mlp_backend("sklearn") == "sklearn"
    monkeypatch.setattr(tfidf_mod, "is_torch_available", lambda: False)
    assert tfidf_mod.resolve_mlp_backend("auto") == "sklearn"
    with pytest.raises(RuntimeError, match="torch is not installed"):
        tfidf_mod.resolve_mlp_backend("pytorch")
    with pytest.raises(ValueError, match="Unsupported --mlp-backend"):
        tfidf_mod.resolve_mlp_backend("invalid_backend")


def test_dynamic_normalization_variants():
    samples = [
        "❤️ 𝑴0𝑵𝑨4𝑫 ❤︎   diPulau777   mempromosikan   stop   jangan",
        "@user\u200b timnas gacor menang 2-1",
    ]
    raw_out = tfidf_mod.preprocess_texts(samples, variant="raw")
    assert raw_out[0] == "❤️ 𝑴0𝑵𝑨4𝑫 ❤︎ diPulau777 mempromosikan stop jangan"
    assert raw_out[1] == "@user\u200b timnas gacor menang 2-1"

    norm_out = tfidf_mod.preprocess_texts(samples, variant="normalized")
    assert "mona4d" in norm_out[0]
    assert "pulau777" in norm_out[0]
    assert "promosi" in norm_out[0]
    assert "stop" in norm_out[0]
    assert "jangan" in norm_out[0]
    assert "<user>" not in norm_out[1]
    assert "2-1" in norm_out[1]


def test_feature_union_exact_parameters():
    union = tfidf_mod.build_tfidf_feature_union()
    transformers = dict(union.transformer_list)
    assert set(transformers.keys()) == {"word", "char"}

    word_params = transformers["word"].get_params()
    assert word_params["analyzer"] == "word"
    assert word_params["ngram_range"] == (1, 2)
    assert word_params["smooth_idf"] is True
    assert word_params["sublinear_tf"] is True
    assert word_params["max_features"] == 12500

    char_params = transformers["char"].get_params()
    assert char_params["analyzer"] == "char_wb"
    assert char_params["ngram_range"] == (3, 5)
    assert char_params["smooth_idf"] is True
    assert char_params["sublinear_tf"] is True
    assert char_params["max_features"] == 12500


def test_train_only_idf_fit_zero_leakage(tmp_path):
    train_texts = [
        "pulau777 gacor maxwin jp tiap hari",
        "timnas menang 2-1 sport77 seru",
        "mona4d wede cepat pasti cair",
        "stop deposit jangan main judol",
    ]
    val_texts_a = ["zxqvalonlytokenone xqvsentinelalpha"]
    val_texts_b = ["completelydifferentvaltoken yyyyyzzzzz"]

    vec_a = tfidf_mod.build_tfidf_feature_union()
    X_train_a = vec_a.fit_transform(train_texts)
    _ = vec_a.transform(val_texts_a)

    vec_b = tfidf_mod.build_tfidf_feature_union()
    X_train_b = vec_b.fit_transform(train_texts)
    _ = vec_b.transform(val_texts_b)

    word_a = dict(vec_a.transformer_list)["word"]
    char_a = dict(vec_a.transformer_list)["char"]
    word_b = dict(vec_b.transformer_list)["word"]
    char_b = dict(vec_b.transformer_list)["char"]

    assert "zxqvalonlytokenone" not in word_a.vocabulary_
    assert "xqvsentinelalpha" not in word_a.vocabulary_
    assert "zxqval" not in char_a.vocabulary_
    np.testing.assert_allclose(word_a.idf_, word_b.idf_)
    np.testing.assert_allclose(char_a.idf_, char_b.idf_)
    np.testing.assert_allclose(X_train_a.toarray(), X_train_b.toarray())

    # End-to-end check: fold-0-only sentinel token must NOT appear in best model when fold 0 is saved or evaluated.
    splits_csv, gold_csv, gold_df = _write_synthetic_splits_and_gold(tmp_path, n_per_fold=20, n_folds=5)
    gold_df.loc[gold_df["comment_id"] == "cid_pos_0001", "raw_text"] += " foldzerosentinelxyz"
    gold_df.to_csv(gold_csv, index=False, encoding="utf-8-sig")

    # Directly verify fit_predict_svm_fold excludes val_texts tokens from fitted vectorizer vocabulary.
    df = tfidf_mod.load_joined_dataset(splits_csv, gold_csv)
    pre = tfidf_mod.preprocess_texts(df["raw_text"].tolist(), variant="normalized")
    val_mask = (df["fold"] == 0).to_numpy()
    train_subset = [t for t, m in zip(pre, val_mask) if not m]
    val_subset = [t for t, m in zip(pre, val_mask) if m]
    y_train = df.loc[~val_mask, "gold_label"].to_numpy(dtype=int)
    groups_train = df.loc[~val_mask, "normalized_group_key"].to_numpy()

    _, _, pipeline, _ = tfidf_mod.fit_predict_svm_fold(
        train_texts=train_subset,
        y_train=y_train,
        groups_train=groups_train,
        val_texts=val_subset,
        seed=42,
        fold_id=0,
    )
    fitted_word = dict(pipeline.named_steps["features"].transformer_list)["word"]
    assert "foldzerosentinelxyz" not in fitted_word.vocabulary_


def test_load_joined_dataset_detects_group_leakage(tmp_path):
    splits_csv, gold_csv, _ = _write_synthetic_splits_and_gold(
        tmp_path, n_per_fold=16, n_folds=5, inject_leakage=True
    )
    with pytest.raises(ValueError, match="Group leakage detected"):
        tfidf_mod.load_joined_dataset(splits_csv, gold_csv)


def test_svm_smoke_test_end_to_end_cli(tmp_path):
    splits_csv, gold_csv, _ = _write_synthetic_splits_and_gold(tmp_path, n_per_fold=24, n_folds=5)
    out_dir = tmp_path / "out_svm"

    rc = tfidf_mod.main(
        [
            "--variant", "both",
            "--models", "svm",
            "--splits-csv", str(splits_csv),
            "--gold-csv", str(gold_csv),
            "--output-dir", str(out_dir),
            "--smoke-test",
        ]
    )
    assert rc == 0
    for variant in ("raw", "normalized"):
        assert (out_dir / "metrics" / f"oof_tfidf_svm_{variant}.csv").exists()
        assert (out_dir / "metrics" / f"eval_tfidf_svm_{variant}.json").exists()
        assert (out_dir / "models" / f"tfidf_svm_{variant}.joblib").exists()


def test_mlp_auto_sklearn_smoke_test_end_to_end_cli(tmp_path, monkeypatch):
    splits_csv, gold_csv, _ = _write_synthetic_splits_and_gold(tmp_path, n_per_fold=24, n_folds=5)
    out_dir = tmp_path / "out_mlp"

    # Force sklearn fallback via --mlp-backend auto when torch is absent.
    monkeypatch.setattr(tfidf_mod, "is_torch_available", lambda: False)
    rc = tfidf_mod.main(
        [
            "--variant", "both",
            "--models", "mlp",
            "--mlp-backend", "auto",
            "--splits-csv", str(splits_csv),
            "--gold-csv", str(gold_csv),
            "--output-dir", str(out_dir),
            "--smoke-test",
        ]
    )
    assert rc == 0
    for variant in ("raw", "normalized"):
        oof_path = out_dir / "metrics" / f"oof_tfidf_mlp_{variant}.csv"
        eval_path = out_dir / "metrics" / f"eval_tfidf_mlp_{variant}.json"
        model_path = out_dir / "models" / f"tfidf_mlp_{variant}.joblib"
        assert oof_path.exists()
        assert eval_path.exists()
        assert model_path.exists()
        payload = json.loads(eval_path.read_text(encoding="utf-8"))
        assert payload["extra"]["backend"] == "sklearn"


def test_oof_csv_exact_schema_and_values(tmp_path):
    splits_csv, gold_csv, gold_df = _write_synthetic_splits_and_gold(tmp_path, n_per_fold=20, n_folds=5)
    out_dir = tmp_path / "out_oof"

    tfidf_mod.run_tfidf_training(
        variant="normalized",
        models="both",
        mlp_backend="sklearn",
        splits_csv=splits_csv,
        gold_csv=gold_csv,
        output_dir=out_dir,
        smoke_test=True,
    )

    expected_cols = [
        "comment_id",
        "fold",
        "y_true",
        "y_prob",
        "y_pred",
        "domain_category",
        "sampling_bucket",
    ]
    for model_name in ("tfidf_svm", "tfidf_mlp"):
        oof_path = out_dir / "metrics" / f"oof_{model_name}_normalized.csv"
        # Read with strict utf-8 (no BOM) to ensure cross-script compatibility.
        with oof_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == expected_cols
            rows = list(reader)

        assert len(rows) == len(gold_df)
        assert [r["comment_id"] for r in rows] == gold_df["comment_id"].tolist()
        for r in rows:
            fold_val = int(r["fold"])
            y_true = int(r["y_true"])
            y_prob = float(r["y_prob"])
            y_pred = int(r["y_pred"])
            assert 0 <= fold_val <= 4
            assert y_true in (0, 1)
            assert 0.0 <= y_prob <= 1.0
            assert y_pred == (1 if y_prob >= 0.5 else 0)
            assert r["domain_category"] != ""
            assert r["sampling_bucket"] != ""


def test_eval_json_exact_schema_and_metrics_consistency(tmp_path):
    splits_csv, gold_csv, gold_df = _write_synthetic_splits_and_gold(tmp_path, n_per_fold=24, n_folds=5)
    out_dir = tmp_path / "out_eval"

    tfidf_mod.run_tfidf_training(
        variant="raw",
        models="both",
        mlp_backend="sklearn",
        splits_csv=splits_csv,
        gold_csv=gold_csv,
        output_dir=out_dir,
        smoke_test=True,
    )

    expected_top_keys = {
        "model",
        "variant",
        "seed",
        "best_hyperparams",
        "per_fold",
        "summary_mean_std",
        "oof_overall",
        "extra",
    }
    expected_fold_keys = {
        "fold",
        "mcc",
        "f1_pos",
        "f1_macro",
        "precision_pos",
        "recall_pos",
        "pr_auc",
        "roc_auc",
        "confusion_matrix",
    }
    scalar_keys = ("mcc", "f1_pos", "f1_macro", "precision_pos", "recall_pos", "pr_auc", "roc_auc")

    for model_name in ("tfidf_svm", "tfidf_mlp"):
        eval_path = out_dir / "metrics" / f"eval_{model_name}_raw.json"
        oof_path = out_dir / "metrics" / f"oof_{model_name}_raw.csv"

        payload = json.loads(eval_path.read_text(encoding="utf-8"))
        assert set(payload.keys()) == expected_top_keys
        assert payload["model"] == model_name
        assert payload["variant"] == "raw"
        assert payload["seed"] == 42
        assert isinstance(payload["best_hyperparams"], dict)

        per_fold = payload["per_fold"]
        assert len(per_fold) == 5
        assert [f["fold"] for f in per_fold] == [0, 1, 2, 3, 4]
        for fold_dict in per_fold:
            assert set(fold_dict.keys()) == expected_fold_keys
            cm = fold_dict["confusion_matrix"]
            assert len(cm) == 2 and len(cm[0]) == 2 and len(cm[1]) == 2
            assert sum(sum(r) for r in cm) == 24

        summary = payload["summary_mean_std"]
        for metric in scalar_keys:
            vals = [f[metric] for f in per_fold]
            assert summary[metric]["mean"] == pytest.approx(float(np.mean(vals)))
            assert summary[metric]["std"] == pytest.approx(float(np.std(vals, ddof=1)))

        oof_df = pd.read_csv(oof_path, encoding="utf-8")
        yt = oof_df["y_true"].to_numpy(dtype=int)
        yp_prob = oof_df["y_prob"].to_numpy(dtype=float)
        yp = oof_df["y_pred"].to_numpy(dtype=int)

        overall = payload["oof_overall"]
        assert overall["mcc"] == pytest.approx(float(matthews_corrcoef(yt, yp)))
        assert overall["f1_pos"] == pytest.approx(float(f1_score(yt, yp, pos_label=1, zero_division=0)))
        assert overall["f1_macro"] == pytest.approx(float(f1_score(yt, yp, average="macro", zero_division=0)))
        assert overall["precision_pos"] == pytest.approx(float(precision_score(yt, yp, pos_label=1, zero_division=0)))
        assert overall["recall_pos"] == pytest.approx(float(recall_score(yt, yp, pos_label=1, zero_division=0)))
        assert overall["pr_auc"] == pytest.approx(float(average_precision_score(yt, yp_prob)))
        assert overall["roc_auc"] == pytest.approx(float(roc_auc_score(yt, yp_prob)))
        assert overall["confusion_matrix"] == confusion_matrix(yt, yp, labels=[0, 1]).tolist()
        assert sum(sum(r) for r in overall["confusion_matrix"]) == len(gold_df)

        extra = payload["extra"]
        assert extra["vocab_size"] > 0
        assert 0.0 <= extra["sparsity"] <= 1.0
        assert extra["backend"] in {"sklearn_linear_svc_calibrated", "sklearn", "pytorch"}


def test_seed_42_determinism_svm_and_mlp(tmp_path):
    splits_csv, gold_csv, _ = _write_synthetic_splits_and_gold(tmp_path, n_per_fold=24, n_folds=5)
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    res_a = tfidf_mod.run_tfidf_training(
        variant="normalized",
        models="both",
        mlp_backend="sklearn",
        splits_csv=splits_csv,
        gold_csv=gold_csv,
        output_dir=out_a,
        seed=42,
        smoke_test=True,
    )
    res_b = tfidf_mod.run_tfidf_training(
        variant="normalized",
        models="both",
        mlp_backend="sklearn",
        splits_csv=splits_csv,
        gold_csv=gold_csv,
        output_dir=out_b,
        seed=42,
        smoke_test=True,
    )

    for model_name in ("tfidf_svm", "tfidf_mlp"):
        oof_a = pd.read_csv(out_a / "metrics" / f"oof_{model_name}_normalized.csv")
        oof_b = pd.read_csv(out_b / "metrics" / f"oof_{model_name}_normalized.csv")
        np.testing.assert_allclose(oof_a["y_prob"].to_numpy(), oof_b["y_prob"].to_numpy())
        np.testing.assert_array_equal(oof_a["y_pred"].to_numpy(), oof_b["y_pred"].to_numpy())

        key = f"{model_name}_normalized"
        assert res_a[key]["best_hyperparams"] == res_b[key]["best_hyperparams"]
        assert res_a[key]["per_fold"] == res_b[key]["per_fold"]
        assert res_a[key]["oof_overall"] == res_b[key]["oof_overall"]


def test_saved_model_reload_and_predict_svm_and_mlp(tmp_path):
    splits_csv, gold_csv, _ = _write_synthetic_splits_and_gold(tmp_path, n_per_fold=24, n_folds=5)
    out_dir = tmp_path / "out_reload"

    tfidf_mod.run_tfidf_training(
        variant="normalized",
        models="both",
        mlp_backend="sklearn",
        splits_csv=splits_csv,
        gold_csv=gold_csv,
        output_dir=out_dir,
        seed=42,
        smoke_test=True,
    )

    test_raw_comments = [
        "Daftar sekarang 𝑴0𝑵𝑨4𝑫 gacor maxwin jp tiap hari",
        "Timnas main bagus menang 2-1 di sport77",
    ]
    test_norm_comments = tfidf_mod.preprocess_texts(test_raw_comments, variant="normalized")

    for model_name in ("tfidf_svm", "tfidf_mlp"):
        model_path = out_dir / "models" / f"{model_name}_normalized.joblib"
        direct_pipe = joblib.load(model_path)
        assert isinstance(direct_pipe, Pipeline)

        direct_probs = direct_pipe.predict_proba(test_norm_comments)[:, 1]
        direct_preds = direct_pipe.predict(test_norm_comments)

        bundle = tfidf_mod.load_tfidf_model(model_path)
        helper_probs, helper_preds = tfidf_mod.predict_tfidf_model(bundle, test_norm_comments)

        np.testing.assert_allclose(direct_probs, helper_probs)
        np.testing.assert_array_equal(direct_preds, helper_preds)
        assert np.all((helper_probs >= 0.0) & (helper_probs <= 1.0))
        assert set(helper_preds.tolist()).issubset({0, 1})
        assert helper_probs[0] > helper_probs[1]


def test_smoke_test_never_overwrites_production_outputs(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="production directory"):
        tfidf_mod.run_tfidf_training(
            variant="raw",
            models="svm",
            output_dir=tfidf_mod.DEFAULT_OUTPUT_DIR,
            smoke_test=True,
        )

    # Redirect DEFAULT_SMOKE_OUTPUT_DIR inside tmp_path to verify default smoke path never touches production outputs/.
    safe_smoke_dir = tmp_path / "smoke_default"
    prod_metrics = tfidf_mod.DEFAULT_OUTPUT_DIR / "metrics"
    prod_models = tfidf_mod.DEFAULT_OUTPUT_DIR / "models"
    before_metrics = {p.name: p.stat().st_mtime_ns for p in prod_metrics.glob("*tfidf*")}
    before_models = {p.name: p.stat().st_mtime_ns for p in prod_models.glob("*tfidf*")}

    splits_csv, gold_csv, _ = _write_synthetic_splits_and_gold(tmp_path, n_per_fold=20, n_folds=5)
    monkeypatch.setattr(tfidf_mod, "DEFAULT_SMOKE_OUTPUT_DIR", safe_smoke_dir)
    monkeypatch.setattr(tfidf_mod, "DEFAULT_SPLITS_CSV", splits_csv)
    monkeypatch.setattr(tfidf_mod, "DEFAULT_GOLD_CSV", gold_csv)

    rc = tfidf_mod.main(["--variant", "raw", "--models", "svm", "--smoke-test"])
    assert rc == 0
    assert (safe_smoke_dir / "metrics" / "eval_tfidf_svm_raw.json").exists()

    after_metrics = {p.name: p.stat().st_mtime_ns for p in prod_metrics.glob("*tfidf*")}
    after_models = {p.name: p.stat().st_mtime_ns for p in prod_models.glob("*tfidf*")}
    assert before_metrics == after_metrics
    assert before_models == after_models


def test_smoke_test_synthetic_fallback_and_subsample_preserves_groups(tmp_path, monkeypatch):
    # When default CSVs do not exist in --smoke-test mode, synthetic grouped fallback runs cleanly.
    monkeypatch.setattr(tfidf_mod, "DEFAULT_SPLITS_CSV", tmp_path / "missing_splits.csv")
    monkeypatch.setattr(tfidf_mod, "DEFAULT_GOLD_CSV", tmp_path / "missing_gold.csv")
    out_dir = tmp_path / "fallback_smoke"

    results = tfidf_mod.run_tfidf_training(
        variant="raw",
        models="svm",
        output_dir=out_dir,
        smoke_test=True,
    )
    assert "tfidf_svm_raw" in results
    assert results["tfidf_svm_raw"]["extra"]["n_samples"] == 150
    assert results["tfidf_svm_raw"]["extra"]["n_folds"] == 5

    # Subsampling helper preserves 0 group leakage across folds.
    _, _, _ = _write_synthetic_splits_and_gold(tmp_path / "sub", n_per_fold=60, n_folds=5)
    large_df = tfidf_mod.load_joined_dataset(
        tmp_path / "sub" / "cv_splits.csv",
        tmp_path / "sub" / "gold_labeled.csv",
    )
    sub_df = tfidf_mod.subsample_for_smoke_test(large_df, max_per_fold=20, seed=42)
    assert len(sub_df) < len(large_df)
    assert sorted(sub_df["fold"].unique().tolist()) == [0, 1, 2, 3, 4]
    tfidf_mod._assert_zero_group_leakage(sub_df)


@pytest.mark.skipif(not tfidf_mod.is_torch_available(), reason="torch not installed locally")
def test_pytorch_mlp_smoke_test_and_pt_reload(tmp_path):
    splits_csv, gold_csv, _ = _write_synthetic_splits_and_gold(tmp_path, n_per_fold=24, n_folds=5)
    out_dir = tmp_path / "out_pytorch"

    rc = tfidf_mod.main(
        [
            "--variant", "normalized",
            "--models", "mlp",
            "--mlp-backend", "pytorch",
            "--splits-csv", str(splits_csv),
            "--gold-csv", str(gold_csv),
            "--output-dir", str(out_dir),
            "--smoke-test",
        ]
    )
    assert rc == 0

    pt_path = out_dir / "models" / "tfidf_mlp_normalized.pt"
    eval_path = out_dir / "metrics" / "eval_tfidf_mlp_normalized.json"
    assert pt_path.exists()
    payload = json.loads(eval_path.read_text(encoding="utf-8"))
    assert payload["extra"]["backend"] == "pytorch"

    bundle = tfidf_mod.load_tfidf_model(pt_path)
    probs, preds = tfidf_mod.predict_tfidf_model(
        bundle,
        ["mona4d gacor maxwin jp", "timnas menang 2-1 sport77"],
    )
    assert probs.shape == (2,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert set(preds.tolist()).issubset({0, 1})
