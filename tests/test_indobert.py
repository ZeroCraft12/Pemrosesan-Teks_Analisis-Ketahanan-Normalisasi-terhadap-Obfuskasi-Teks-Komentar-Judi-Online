import importlib.util
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INDOBERT_SCRIPT = PROJECT_ROOT / "src" / "07_train_indobert.py"


def _load_indobert_module():
    spec = importlib.util.spec_from_file_location("train_indobert_07_test", INDOBERT_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


indobert = _load_indobert_module()


def test_module_imports_lazily_without_torch_or_transformers():
    assert indobert.SEED == 42
    assert indobert.DEFAULT_MODEL_NAME == "indobenchmark/indobert-base-p1"
    if not indobert.has_torch():
        assert "torch" not in sys.modules
        with pytest.raises(ImportError, match="PyTorch"):
            indobert._lazy_import_torch()
    if not indobert.has_transformers():
        assert "transformers" not in sys.modules
        with pytest.raises(ImportError, match="transformers"):
            indobert._lazy_import_transformers()


def test_dynamic_normalizers_and_preprocess_variants():
    raw_fn, norm_fn = indobert.load_normalizers()
    assert callable(raw_fn)
    assert callable(norm_fn)

    samples = [
        "❤️ 𝑴0𝑵𝑨4𝑫 ❤︎   g4c0r",
        "@user\u200b jangan main di P/U/L/A/U/W/I/N tidak aman",
        None,
    ]
    raw_out = indobert.preprocess_texts(samples, variant="raw")
    norm_out = indobert.preprocess_texts(samples, variant="normalized")

    assert raw_out[0] == "❤️ 𝑴0𝑵𝑨4𝑫 ❤︎ g4c0r"
    assert "mona4d" in norm_out[0]
    assert "gacor" in norm_out[0]
    assert raw_out[2] == ""
    assert norm_out[2] == ""

    # Neural profile preserves negations ("jangan", "tidak") and normalizes mentions -> <user>.
    assert "<user>" in norm_out[1]
    assert "jangan" in norm_out[1]
    assert "tidak" in norm_out[1]
    assert "pulauwin" in norm_out[1]

    with pytest.raises(ValueError, match="Unsupported variant"):
        indobert.preprocess_texts(["halo"], variant="invalid")


def test_unk_token_stats_excludes_structural_specials_but_keeps_unk():
    # Simulate Hugging Face BertTokenizer special IDs where UNK=1 IS inside all_special_ids!
    cls_id, sep_id, pad_id, unk_id, mask_id = 2, 3, 0, 1, 4
    hf_all_special_ids = [unk_id, sep_id, pad_id, cls_id, mask_id]

    input_ids = [
        [cls_id, 10, unk_id, 11, sep_id, pad_id, pad_id],  # 3 content tokens, 1 UNK
        [cls_id, 12, 13, 14, 15, sep_id, pad_id],          # 4 content tokens, 0 UNK
        [cls_id, unk_id, unk_id, sep_id, pad_id, pad_id, pad_id],  # 2 content tokens, 2 UNK
    ]
    attention_mask = [
        [1, 1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 0, 0, 0],
    ]

    stats = indobert.compute_unk_token_stats(
        input_ids=input_ids,
        unk_token_id=unk_id,
        special_token_ids=hf_all_special_ids,
        attention_mask=attention_mask,
    )
    assert stats["total_non_special_tokens"] == 9
    assert stats["unk_token_count"] == 3
    assert stats["samples_with_unk"] == 2
    assert stats["total_samples"] == 3
    assert stats["unk_token_rate"] == pytest.approx(3 / 9)
    assert stats["sample_with_unk_rate"] == pytest.approx(2 / 3)
    assert stats["sample_with_unk_pct"] == pytest.approx(200 / 3)

    empty_stats = indobert.compute_unk_token_stats(
        input_ids=[[cls_id, sep_id, pad_id]],
        unk_token_id=unk_id,
        special_token_ids=hf_all_special_ids,
    )
    assert empty_stats["total_non_special_tokens"] == 0
    assert empty_stats["unk_token_rate"] == 0.0
    assert empty_stats["sample_with_unk_rate"] == 0.0


def test_unk_token_stats_raw_vs_normalized_comparison():
    specials = [0, 1, 2, 3]  # PAD=0, UNK=1, CLS=2, SEP=3
    raw_ids = [
        [2, 1, 1, 1, 20, 3],
        [2, 1, 21, 22, 3],
    ]
    norm_ids = [
        [2, 30, 31, 32, 20, 3],
        [2, 33, 21, 22, 3],
    ]
    raw_stats = indobert.compute_unk_token_stats(raw_ids, unk_token_id=1, special_token_ids=specials)
    norm_stats = indobert.compute_unk_token_stats(norm_ids, unk_token_id=1, special_token_ids=specials)

    assert raw_stats["unk_token_rate"] == pytest.approx(4 / 7)
    assert raw_stats["sample_with_unk_rate"] == pytest.approx(1.0)
    assert norm_stats["unk_token_rate"] == 0.0
    assert norm_stats["sample_with_unk_rate"] == 0.0
    assert raw_stats["unk_token_rate"] > norm_stats["unk_token_rate"]


def test_compute_inverse_class_weights_matches_sklearn_balanced():
    y_train = np.array([0] * 675 + [1] * 325, dtype=np.int64)
    got = indobert.compute_inverse_class_weights(y_train)
    expected = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    assert got.shape == (2,)
    assert np.allclose(got, expected, atol=1e-12)
    assert got[1] > got[0]
    # Expected sample weight over dataset is 1.0
    assert float((675 * got[0] + 325 * got[1]) / 1000) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="non-empty"):
        indobert.compute_inverse_class_weights([])
    with pytest.raises(ValueError, match="binary"):
        indobert.compute_inverse_class_weights([0, 1, 2])


def test_weighted_cross_entropy_numpy_reference():
    logits = np.array([[2.0, 0.5], [0.2, 1.8], [1.5, 0.3], [0.9, 0.1]], dtype=np.float64)
    targets = np.array([0, 1, 1, 0], dtype=np.int64)
    weights = np.array([0.75, 1.50], dtype=np.float64)

    # Analytic verification
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    ce = -log_probs[np.arange(4), targets]

    expected_unweighted = float(np.mean(ce))
    got_unweighted = indobert.weighted_cross_entropy_numpy(logits, targets, class_weights=None)
    assert got_unweighted == pytest.approx(expected_unweighted, rel=1e-12, abs=1e-12)

    sample_w = weights[targets]
    expected_weighted = float(np.sum(sample_w * ce) / np.sum(sample_w))
    got_weighted = indobert.weighted_cross_entropy_numpy(logits, targets, class_weights=weights)
    assert got_weighted == pytest.approx(expected_weighted, rel=1e-12, abs=1e-12)
    # Misclassified sample 2 (class 1) gets higher relative weight -> weighted loss > unweighted.
    assert got_weighted > got_unweighted


def test_focal_loss_numpy_gamma_and_alpha_properties():
    logits = np.array([[3.0, 0.0], [0.0, 3.0], [2.0, -1.0], [-1.0, 1.5]], dtype=np.float64)
    targets = np.array([0, 1, 1, 0], dtype=np.int64)

    # At gamma=0, alpha=None, Focal Loss equals standard Cross-Entropy.
    ce_ref = indobert.weighted_cross_entropy_numpy(logits, targets, class_weights=None)
    fl_gamma0 = indobert.focal_loss_numpy(logits, targets, gamma=0.0, alpha=None)
    assert fl_gamma0 == pytest.approx(ce_ref, rel=1e-12, abs=1e-12)

    # For easy correct example (p_t ~ 0.9526), gamma=2.0 strongly suppresses loss vs gamma=0.
    easy_logits = np.array([[3.0, 0.0]], dtype=np.float64)
    easy_target = np.array([0], dtype=np.int64)
    pt_easy = 1.0 / (1.0 + math.exp(-3.0))
    ce_easy = -math.log(pt_easy)
    expected_easy_fl = ((1.0 - pt_easy) ** 2.0) * ce_easy
    assert indobert.focal_loss_numpy(easy_logits, easy_target, gamma=2.0) == pytest.approx(
        expected_easy_fl, rel=1e-12, abs=1e-12
    )
    assert indobert.focal_loss_numpy(easy_logits, easy_target, gamma=2.0) < 0.01 * ce_easy

    # Alpha weighting scales each sample cleanly.
    alpha = np.array([0.75, 1.5], dtype=np.float64)
    fl_alpha = indobert.focal_loss_numpy(logits, targets, gamma=2.0, alpha=alpha)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    ce = -log_probs[np.arange(4), targets]
    pt = np.exp(-ce)
    expected_fl_alpha = float(np.mean(alpha[targets] * ((1.0 - pt) ** 2.0) * ce))
    assert fl_alpha == pytest.approx(expected_fl_alpha, rel=1e-12, abs=1e-12)

    with pytest.raises(ValueError, match="gamma"):
        indobert.focal_loss_numpy(logits, targets, gamma=-1.0)


def test_compute_binary_metrics_and_summary_mean_std():
    y_true = np.array([0, 0, 0, 1, 1, 1, 0, 1], dtype=np.int64)
    y_prob = np.array([0.1, 0.2, 0.7, 0.8, 0.9, 0.4, 0.15, 0.85], dtype=np.float64)
    metrics = indobert.compute_binary_metrics(y_true, y_prob)

    y_pred = (y_prob >= 0.5).astype(int)
    assert metrics["mcc"] == pytest.approx(matthews_corrcoef(y_true, y_pred))
    assert metrics["f1_pos"] == pytest.approx(f1_score(y_true, y_pred, pos_label=1))
    assert metrics["f1_macro"] == pytest.approx(f1_score(y_true, y_pred, average="macro"))
    assert metrics["pr_auc"] == pytest.approx(average_precision_score(y_true, y_prob))
    assert metrics["roc_auc"] == pytest.approx(roc_auc_score(y_true, y_prob))
    assert metrics["confusion_matrix"] == [[3, 1], [1, 3]]

    # Single-class edge case should not emit NaN.
    single_cls = indobert.compute_binary_metrics([0, 0, 0], [0.1, 0.2, 0.3])
    assert single_cls["mcc"] == 0.0
    assert single_cls["roc_auc"] == 0.5
    assert single_cls["confusion_matrix"] == [[3, 0], [0, 0]]

    summary = indobert.summarize_fold_metrics(
        [
            {k: 0.8 for k in indobert.METRIC_KEYS},
            {k: 0.9 for k in indobert.METRIC_KEYS},
        ]
    )
    assert summary["mcc"]["mean"] == pytest.approx(0.85)
    assert summary["mcc"]["std"] == pytest.approx(np.std([0.8, 0.9], ddof=1))


def test_oof_csv_and_eval_json_contract_verification(tmp_path):
    oof_df = indobert.build_oof_dataframe(
        comment_ids=["c1", "c2", "c3", "c4"],
        folds=[0, 0, 1, 1],
        y_true=[0, 1, 0, 1],
        y_prob=[0.1, 0.9, 0.2, 0.8],
        domain_categories=["Gaming Esports", "Umum / Snowball", "Gaming Esports", "Umum / Snowball"],
        sampling_buckets=["normal_stratified", "judol_candidate_unique", "hard_negative", "judol_candidate_unique"],
    )
    assert list(oof_df.columns) == [
        "comment_id",
        "fold",
        "y_true",
        "y_prob",
        "y_pred",
        "domain_category",
        "sampling_bucket",
    ]
    assert oof_df["y_pred"].tolist() == [0, 1, 0, 1]

    per_fold = []
    for f in (0, 1):
        sub = oof_df[oof_df["fold"] == f]
        per_fold.append(
            {
                "fold": f,
                **indobert.compute_binary_metrics(sub["y_true"], sub["y_prob"]),
            }
        )

    extra = {
        "unk_token_rate": 0.02,
        "sample_with_unk_rate": 0.25,
        "total_non_special_tokens": 100,
        "unk_token_count": 2,
    }
    payload = indobert.build_eval_payload(
        variant="normalized",
        seed=42,
        best_hyperparams={"lr": 2e-5, "batch_size": 16, "epochs": 4},
        per_fold=per_fold,
        oof_df=oof_df,
        extra=extra,
    )
    oof_path, eval_path = indobert.save_variant_outputs(tmp_path, "normalized", oof_df, payload)
    assert oof_path == tmp_path / "metrics" / "oof_indobert_normalized.csv"
    assert eval_path == tmp_path / "metrics" / "eval_indobert_normalized.json"
    assert oof_path.exists()
    assert eval_path.exists()

    reloaded_oof = pd.read_csv(oof_path)
    assert list(reloaded_oof.columns) == indobert.OOF_COLUMNS
    assert len(reloaded_oof) == 4

    reloaded_eval = json.loads(eval_path.read_text(encoding="utf-8"))
    expected_top_keys = {
        "model",
        "variant",
        "seed",
        "best_hyperparams",
        "per_fold",
        "summary_mean_std",
        "oof_overall",
        "extra",
        "generated_at",
    }
    assert expected_top_keys.issubset(reloaded_eval.keys())
    assert reloaded_eval["model"] == "indobert"
    assert reloaded_eval["variant"] == "normalized"
    assert reloaded_eval["seed"] == 42
    assert {
        "unk_token_rate",
        "sample_with_unk_rate",
        "total_non_special_tokens",
        "unk_token_count",
    }.issubset(reloaded_eval["extra"].keys())
    for fold_rec in reloaded_eval["per_fold"]:
        assert {
            "fold",
            "mcc",
            "f1_pos",
            "f1_macro",
            "precision_pos",
            "recall_pos",
            "pr_auc",
            "roc_auc",
            "confusion_matrix",
        }.issubset(fold_rec.keys())

    # Verify missing required [UNK] keys is rejected.
    with pytest.raises(ValueError, match="extra dict missing"):
        indobert.build_eval_payload(
            variant="raw",
            seed=42,
            best_hyperparams={},
            per_fold=per_fold,
            oof_df=oof_df,
            extra={"unk_token_rate": 0.1},
        )


def test_load_joined_dataset_and_anti_leakage_guard(tmp_path):
    gold_csv = tmp_path / "gold.csv"
    splits_csv = tmp_path / "splits.csv"

    pd.DataFrame(
        [
            {
                "comment_id": "id1",
                "raw_text": "timnas gacor banget",
                "gold_label": 0,
                "domain_category": "Sepak Bola",
                "sampling_bucket": "hard_negative",
                "normalized_group_key": "g1",
            },
            {
                "comment_id": "id2",
                "raw_text": "gas main di pulau777",
                "gold_label": 1,
                "domain_category": "Gaming",
                "sampling_bucket": "judol_candidate_unique",
                "normalized_group_key": "g2",
            },
        ]
    ).to_csv(gold_csv, index=False)

    pd.DataFrame(
        [
            {
                "comment_id": "id1",
                "gold_label": 0,
                "normalized_group_key": "g1",
                "domain_category": "Sepak Bola",
                "sampling_bucket": "hard_negative",
                "fold": 0,
            },
            {
                "comment_id": "id2",
                "gold_label": 1,
                "normalized_group_key": "g2",
                "domain_category": "Gaming",
                "sampling_bucket": "judol_candidate_unique",
                "fold": 1,
            },
        ]
    ).to_csv(splits_csv, index=False)

    joined = indobert.load_joined_dataset(splits_csv=splits_csv, gold_csv=gold_csv)
    assert len(joined) == 2
    assert joined["raw_text"].tolist() == ["timnas gacor banget", "gas main di pulau777"]

    # Leakage check: same normalized_group_key across fold 0 and fold 1 must raise.
    leaked_splits = tmp_path / "leaked_splits.csv"
    pd.DataFrame(
        [
            {
                "comment_id": "id1",
                "gold_label": 0,
                "normalized_group_key": "same_key",
                "domain_category": "Sepak Bola",
                "sampling_bucket": "hard_negative",
                "fold": 0,
            },
            {
                "comment_id": "id2",
                "gold_label": 1,
                "normalized_group_key": "same_key",
                "domain_category": "Gaming",
                "sampling_bucket": "judol_candidate_unique",
                "fold": 1,
            },
        ]
    ).to_csv(leaked_splits, index=False)

    with pytest.raises(ValueError, match="Group leakage"):
        indobert.load_joined_dataset(splits_csv=leaked_splits, gold_csv=gold_csv)


def test_set_seed_deterministic_reproducibility():
    indobert.set_seed(42)
    py_seq_1 = [random.random() for _ in range(5)]
    np_seq_1 = np.random.rand(5).tolist()

    indobert.set_seed(42)
    py_seq_2 = [random.random() for _ in range(5)]
    np_seq_2 = np.random.rand(5).tolist()

    assert py_seq_1 == py_seq_2
    assert np_seq_1 == np_seq_2


def test_cli_arg_parser_flags_and_defaults():
    parser = indobert.build_arg_parser()
    default_args = parser.parse_args([])
    assert default_args.variant == "both"
    assert default_args.model_name == "indobenchmark/indobert-base-p1"
    assert default_args.loss == "weighted_ce"
    assert default_args.smoke_test is False
    assert default_args.tune is False
    assert default_args.max_length == 128
    assert default_args.seed == 42
    assert default_args.output_dir is None

    custom_args = parser.parse_args(
        [
            "--variant",
            "normalized",
            "--model-name",
            "custom/indobert",
            "--loss",
            "focal",
            "--smoke-test",
            "--output-dir",
            "tmp_out",
            "--tune",
        ]
    )
    assert custom_args.variant == "normalized"
    assert custom_args.model_name == "custom/indobert"
    assert custom_args.loss == "focal"
    assert custom_args.smoke_test is True
    assert custom_args.output_dir == Path("tmp_out")
    assert custom_args.tune is True

    with pytest.raises(SystemExit):
        parser.parse_args(["--loss", "unsupported_loss"])


def test_cli_help_subprocess_runs_cleanly_without_torch():
    proc = subprocess.run(
        [sys.executable, str(INDOBERT_SCRIPT), "--help"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--variant" in proc.stdout
    assert "--loss" in proc.stdout
    assert "--smoke-test" in proc.stdout
    assert "--tune" in proc.stdout


@pytest.mark.skipif(
    not indobert.has_torch_and_transformers(),
    reason="torch and transformers are not installed in local .venv",
)
def test_smoke_test_end_to_end_tiny_bert_and_focal_loss_parity(tmp_path):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    # 1. Verify PyTorch FocalLoss and CrossEntropyLoss match NumPy reference math.
    logits_np = np.array([[1.8, -0.4], [-0.5, 1.2], [0.7, 0.9], [-1.3, 0.2]], dtype=np.float64)
    targets_np = np.array([0, 1, 0, 1], dtype=np.int64)
    cw = indobert.compute_inverse_class_weights([0, 0, 0, 1])

    logits_t = torch.tensor(logits_np, dtype=torch.float32)
    targets_t = torch.tensor(targets_np, dtype=torch.long)

    ce_torch = indobert._build_torch_loss("weighted_ce", cw, 2.0, torch, nn, F, torch.device("cpu"))
    fl_torch = indobert._build_torch_loss("focal", cw, 2.0, torch, nn, F, torch.device("cpu"))
    assert float(ce_torch(logits_t, targets_t).item()) == pytest.approx(
        indobert.weighted_cross_entropy_numpy(logits_np, targets_np, cw), abs=1e-5
    )
    assert float(fl_torch(logits_t, targets_t).item()) == pytest.approx(
        indobert.focal_loss_numpy(logits_np, targets_np, gamma=2.0, alpha=cw), abs=1e-5
    )

    # 2. Build a synthetic 5-fold grouped dataset with Unicode obfuscation + normal comments.
    rows_gold = []
    rows_splits = []
    pos_templates = [
        "❤️ 𝑴0𝑵𝑨4𝑫 ❤︎ gas depo jp",
        "P/U/L/A/U/W/I/N g4c0r maxwin",
        "di🄿🅄🄻🄰🅄777 gampang menang wd",
    ]
    neg_templates = [
        "timnas main bagus menang dua kosong",
        "sport77 bahas liga1 minggu ini",
        "jangan main judi stop deposit teman",
    ]
    idx = 0
    for fold in range(5):
        for i in range(3):
            cid_p = f"pos_{fold}_{i}_{idx}"
            text_p = f"{pos_templates[i]} versi {fold}"
            rows_gold.append(
                {
                    "comment_id": cid_p,
                    "raw_text": text_p,
                    "gold_label": 1,
                    "domain_category": "Gaming Esports",
                    "sampling_bucket": "judol_candidate_unique",
                    "normalized_group_key": f"grp_{cid_p}",
                }
            )
            rows_splits.append(
                {
                    "comment_id": cid_p,
                    "gold_label": 1,
                    "normalized_group_key": f"grp_{cid_p}",
                    "domain_category": "Gaming Esports",
                    "sampling_bucket": "judol_candidate_unique",
                    "fold": fold,
                }
            )
            idx += 1

            cid_n = f"neg_{fold}_{i}_{idx}"
            text_n = f"{neg_templates[i]} sesi {fold}"
            rows_gold.append(
                {
                    "comment_id": cid_n,
                    "raw_text": text_n,
                    "gold_label": 0,
                    "domain_category": "Sepak Bola & Podcast Olahraga",
                    "sampling_bucket": "hard_negative",
                    "normalized_group_key": f"grp_{cid_n}",
                }
            )
            rows_splits.append(
                {
                    "comment_id": cid_n,
                    "gold_label": 0,
                    "normalized_group_key": f"grp_{cid_n}",
                    "domain_category": "Sepak Bola & Podcast Olahraga",
                    "sampling_bucket": "hard_negative",
                    "fold": fold,
                }
            )
            idx += 1

    gold_csv = tmp_path / "gold.csv"
    splits_csv = tmp_path / "splits.csv"
    out_dir = tmp_path / "smoke_out"
    pd.DataFrame(rows_gold).to_csv(gold_csv, index=False)
    pd.DataFrame(rows_splits).to_csv(splits_csv, index=False)

    rc = indobert.main(
        [
            "--variant",
            "both",
            "--loss",
            "focal",
            "--smoke-test",
            "--tune",
            "--epochs",
            "1",
            "--splits-csv",
            str(splits_csv),
            "--gold-csv",
            str(gold_csv),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    raw_eval = json.loads((out_dir / "metrics" / "eval_indobert_raw.json").read_text(encoding="utf-8"))
    norm_eval = json.loads(
        (out_dir / "metrics" / "eval_indobert_normalized.json").read_text(encoding="utf-8")
    )

    for variant, payload in (("raw", raw_eval), ("normalized", norm_eval)):
        assert payload["model"] == "indobert"
        assert payload["variant"] == variant
        assert payload["seed"] == 42
        assert len(payload["per_fold"]) == 5
        assert payload["best_hyperparams"]["tuned"] is True
        assert len(payload["best_hyperparams"]["tuning_trials"]) == 4

        oof_df = pd.read_csv(out_dir / "metrics" / f"oof_indobert_{variant}.csv")
        assert list(oof_df.columns) == indobert.OOF_COLUMNS
        assert len(oof_df) == 30

        model_dir = out_dir / "models" / f"indobert_{variant}"
        tok = AutoTokenizer.from_pretrained(model_dir)
        mdl = AutoModelForSequenceClassification.from_pretrained(model_dir)
        enc = tok("pulau777 gacor", return_tensors="pt")
        with torch.inference_mode():
            out_logits = mdl(**enc).logits
        assert out_logits.shape == (1, 2)

    assert raw_eval["extra"]["unk_token_rate"] > norm_eval["extra"]["unk_token_rate"]
