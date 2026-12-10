import ast
import csv
import hashlib
import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MOD_PATH = PROJECT_ROOT / "src" / "06_train_fasttext_bilstm.py"
RAW_V1_CSV = PROJECT_ROOT / "data" / "raw" / "raw_youtube_comments.csv"
RAW_V2_CSV = PROJECT_ROOT / "data" / "raw" / "raw_youtube_comments_v2_extra.csv"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_package(pkg: str) -> bool:
    return importlib.util.find_spec(pkg) is not None


HAS_TORCH = _has_package("torch")
HAS_GENSIM = _has_package("gensim")

ft_bilstm = _load_module("train_fasttext_bilstm_test", MOD_PATH)


def _file_fingerprint(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest, path.stat().st_mtime_ns


def _make_synthetic_corpus_csv(path: Path, n_rows: int = 60) -> Path:
    rows = []
    for i in range(n_rows):
        if i % 3 == 0:
            text = f"gas di 𝐏𝐔𝐋𝐀𝐔𝟕𝟕𝟕 gacor maxwin jp ke {i}"
        elif i % 3 == 1:
            text = f"timnas main gacor menang 2-1 lawan jepang ke {i}"
        else:
            text = f"stop judi online blokir situs slot ke {i}"
        rows.append({"comment_id": f"cid_corpus_{i:04d}", "raw_text": text})
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _make_synthetic_splits_and_gold(tmp_dir: Path, n_rows: int = 50) -> tuple[Path, Path]:
    domains = [
        "Gaming Esports",
        "Sepak Bola & Podcast Olahraga",
        "Politik & Debat Live",
        "Kuliner & Hiburan Umum",
    ]
    buckets = ["judol_candidate_unique", "hard_negative", "normal_stratified"]
    gold_rows = []
    split_rows = []
    for i in range(n_rows):
        fold = i % 5
        label = 1 if i % 3 == 0 else 0
        domain = domains[i % len(domains)]
        bucket = buckets[i % len(buckets)]
        group_key = f"grp_{fold}_{i // 2:03d}"
        if label == 1:
            raw_text = f"daftar 𝑴0𝑵𝑨4𝑫 depo wd cepat g4c0r #{i}"
        elif bucket == "hard_negative":
            raw_text = f"stop deposit judol nonton sport77 timnas gacor 2-1 #{i}"
        else:
            raw_text = f"@user\u200b komentar santai bahas game hari ini #{i}"
        cid = f"cid_cv_{i:04d}"
        gold_rows.append(
            {
                "comment_id": cid,
                "video_id": f"vid_{i % 5}",
                "domain_category": domain,
                "source_batch": "v2_extra",
                "sampling_bucket": bucket,
                "raw_text": raw_text,
                "llm_label": label,
                "llm_confidence": 0.95,
                "gold_label": label,
                "annotator_id": "ariq",
                "normalized_group_key": group_key,
            }
        )
        split_rows.append(
            {
                "comment_id": cid,
                "gold_label": label,
                "normalized_group_key": group_key,
                "domain_category": domain,
                "sampling_bucket": bucket,
                "fold": fold,
            }
        )

    gold_csv = tmp_dir / "gold_standard_labeled.csv"
    splits_csv = tmp_dir / "cv_splits_seed42.csv"
    pd.DataFrame(gold_rows).to_csv(gold_csv, index=False, encoding="utf-8-sig")
    pd.DataFrame(split_rows).to_csv(splits_csv, index=False, encoding="utf-8")
    return splits_csv, gold_csv


def test_no_top_level_torch_or_gensim_imports():
    tree = ast.parse(MOD_PATH.read_text(encoding="utf-8"))
    top_level_modules: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level_modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_modules.add(node.module.split(".")[0])

    assert "torch" not in top_level_modules
    assert "gensim" not in top_level_modules


def test_dynamic_normalizer_routing_raw_vs_normalized():
    sample = "@user\u200b tidak main di 𝑴0𝑵𝑨4𝑫 g4c0r"
    raw_out = ft_bilstm.normalize_for_variant(sample, variant="raw")
    norm_out = ft_bilstm.normalize_for_variant(sample, variant="normalized")

    assert "𝑴0𝑵𝑨4𝑫" in raw_out
    assert "g4c0r" in raw_out

    assert "<user>" in norm_out
    assert "tidak" in norm_out
    assert "di" in norm_out
    assert "mona4d" in norm_out
    assert "gacor" in norm_out

    with pytest.raises(ValueError, match="Unsupported variant"):
        ft_bilstm.normalize_for_variant(sample, variant="lexical")


def test_load_unsupervised_corpus_real_combined_and_raw_immutability():
    fp_v1_before = _file_fingerprint(RAW_V1_CSV)
    fp_v2_before = _file_fingerprint(RAW_V2_CSV)

    df, stats = ft_bilstm.load_unsupervised_corpus(return_stats=True)

    assert stats["total_input_rows"] == 81066
    assert stats["dedup_dropped_rows"] == 0
    assert stats["dropped_empty_rows"] == 22
    assert stats["kept_rows"] == 81044
    assert len(df) == 81044
    assert df["comment_id"].nunique() == 81044
    assert (df["raw_text"].astype(str).str.strip() == "").sum() == 0

    assert _file_fingerprint(RAW_V1_CSV) == fp_v1_before
    assert _file_fingerprint(RAW_V2_CSV) == fp_v2_before


def test_load_unsupervised_corpus_override_and_dedup(tmp_path):
    v2_df, v2_stats = ft_bilstm.load_unsupervised_corpus(input_csv=RAW_V2_CSV, return_stats=True)
    assert v2_stats["total_input_rows"] == 49437
    assert v2_stats["dropped_empty_rows"] == 19
    assert len(v2_df) == 49418

    custom_csv = tmp_path / "custom_raw.csv"
    pd.DataFrame(
        [
            {"comment_id": "c1", "raw_text": "komentar pertama"},
            {"comment_id": "c1", "raw_text": "duplikat id harus di-drop"},
            {"comment_id": "c2", "raw_text": "   \t\n "},
            {"comment_id": "c3", "raw_text": ""},
            {"comment_id": "c4", "raw_text": "komentar kedua"},
        ]
    ).to_csv(custom_csv, index=False, encoding="utf-8")

    df, stats = ft_bilstm.load_unsupervised_corpus(input_csv=custom_csv, return_stats=True)
    assert stats["total_input_rows"] == 5
    assert stats["dedup_dropped_rows"] == 1
    assert stats["dropped_empty_rows"] == 2
    assert stats["kept_rows"] == 2
    assert df["comment_id"].tolist() == ["c1", "c4"]
    assert df["raw_text"].tolist() == ["komentar pertama", "komentar kedua"]


def test_tokenization_vocab_padding_max_len_96_and_oov(tmp_path):
    train_texts = [
        "pulau777 gacor banget",
        "pulau777 mantap",
        "timnas gacor",
    ]
    tokenized_train = [ft_bilstm.tokenize_text(t) for t in train_texts]
    vocab = ft_bilstm.build_vocab(tokenized_train, min_freq=1)

    assert vocab["<pad>"] == 0
    assert vocab["<unk>"] == 1
    # Most frequent tokens ('gacor', 'pulau777') appear first deterministically.
    assert vocab["gacor"] in (2, 3)
    assert vocab["pulau777"] in (2, 3)

    long_tokens = ["pulau777"] * 120
    tokenized_val = [
        ["pulau777", "unseen_tok"],
        [],
        long_tokens,
    ]
    input_ids, lengths, enc_stats = ft_bilstm.encode_and_pad(
        tokenized_val,
        vocab,
        max_len=ft_bilstm.MAX_LEN,
    )

    assert input_ids.shape == (3, 96)
    assert input_ids.dtype == np.int64
    assert lengths.tolist() == [2, 0, 96]
    assert input_ids[0, 0] == vocab["pulau777"]
    assert input_ids[0, 1] == ft_bilstm.UNK_IDX
    assert np.all(input_ids[0, 2:] == ft_bilstm.PAD_IDX)
    assert np.all(input_ids[1, :] == ft_bilstm.PAD_IDX)
    assert np.all(input_ids[2, :] == vocab["pulau777"])
    assert enc_stats["truncated_sequences"] == 1
    assert enc_stats["empty_sequences"] == 1

    oov = ft_bilstm.compute_oov_rate([["pulau777", "x1"], ["x2", "gacor"]], vocab)
    assert oov["total_tokens"] == 4
    assert oov["unk_tokens"] == 2
    assert oov["oov_rate"] == pytest.approx(0.5)
    assert oov["sample_oov_rate"] == pytest.approx(1.0)

    vocab_path = tmp_path / "vocab.json"
    ft_bilstm.save_vocab_json(vocab_path, vocab, max_len=96, variant="normalized")
    reloaded = ft_bilstm.load_vocab_json(vocab_path)
    assert reloaded == vocab


def test_build_embedding_matrix_with_mock_fasttext():
    class FakeWV:
        def __init__(self):
            self.vectors = {
                "pulau777": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
                "gacor": np.array([3.0, 4.0, 5.0, 6.0], dtype=np.float32),
            }
            self.key_to_index = {"pulau777": 0}

        def __getitem__(self, key: str) -> np.ndarray:
            if key not in self.vectors:
                raise KeyError(key)
            return self.vectors[key]

    class FakeFT:
        def __init__(self):
            self.wv = FakeWV()

    vocab = {"<pad>": 0, "<unk>": 1, "pulau777": 2, "gacor": 3, "unknown_symbol": 4}
    matrix, stats = ft_bilstm.build_embedding_matrix(vocab, FakeFT(), vector_size=4, seed=42)

    assert matrix.shape == (5, 4)
    assert matrix.dtype == np.float32
    assert np.allclose(matrix[0], np.zeros(4, dtype=np.float32))
    assert np.allclose(matrix[2], np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    assert np.allclose(matrix[3], np.array([3.0, 4.0, 5.0, 6.0], dtype=np.float32))
    expected_unk = np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    assert np.allclose(matrix[1], expected_unk)
    assert np.allclose(matrix[4], expected_unk)
    assert stats["in_ft_vocab"] == 1
    assert stats["subword_resolved"] == 1
    assert stats["subword_missed"] == 1


def test_compute_pos_weight():
    assert ft_bilstm.compute_pos_weight([0, 1, 0, 1]) == pytest.approx(1.0)
    y_imb = [0] * 3373 + [1] * 1627
    assert ft_bilstm.compute_pos_weight(y_imb) == pytest.approx(3373 / 1627)
    assert ft_bilstm.compute_pos_weight([0, 0, 0]) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="empty"):
        ft_bilstm.compute_pos_weight([])


def test_load_cv_dataset_join_and_leakage_detection(tmp_path):
    splits_csv, gold_csv = _make_synthetic_splits_and_gold(tmp_path, n_rows=20)
    merged = ft_bilstm.load_cv_dataset(splits_csv=splits_csv, gold_csv=gold_csv)
    assert len(merged) == 20
    assert {"comment_id", "fold", "gold_label", "raw_text", "domain_category", "sampling_bucket"}.issubset(
        merged.columns
    )

    # Inject cross-fold group leakage and confirm strict rejection.
    leaked_df = pd.read_csv(splits_csv, dtype={"comment_id": str})
    leaked_df.loc[0, "normalized_group_key"] = "shared_leak_key"
    leaked_df.loc[1, "normalized_group_key"] = "shared_leak_key"
    leaked_df.loc[0, "fold"] = 0
    leaked_df.loc[1, "fold"] = 1
    leaked_path = tmp_path / "leaked_splits.csv"
    leaked_df.to_csv(leaked_path, index=False)

    with pytest.raises(ValueError, match="Group leakage"):
        ft_bilstm.load_cv_dataset(splits_csv=leaked_path, gold_csv=gold_csv)


def test_oof_csv_and_eval_json_shared_interface_contract(tmp_path):
    rng = np.random.default_rng(42)
    oof_rows = []
    per_fold = []
    for fold in range(5):
        y_true = np.array([0, 0, 0, 1, 1, 0, 1, 0], dtype=np.int64)
        y_prob = np.clip(y_true * 0.75 + rng.uniform(0.05, 0.25, size=len(y_true)), 0.01, 0.99)
        y_pred = (y_prob >= 0.5).astype(np.int64)
        fold_m = ft_bilstm.compute_binary_metrics(y_true, y_prob)
        fold_m["fold"] = fold
        per_fold.append(fold_m)
        for j in range(len(y_true)):
            oof_rows.append(
                {
                    "comment_id": f"cid_{fold}_{j}",
                    "fold": fold,
                    "y_true": int(y_true[j]),
                    "y_prob": float(y_prob[j]),
                    "y_pred": int(y_pred[j]),
                    "domain_category": "Gaming Esports",
                    "sampling_bucket": "hard_negative",
                }
            )

    oof_df = pd.DataFrame(oof_rows)
    eval_payload = ft_bilstm.build_eval_payload(
        variant="normalized",
        seed=42,
        best_hyperparams={"vector_size": 200, "num_layers": 2, "hidden_size": 128},
        per_fold=per_fold,
        oof_df=oof_df,
        extra={"vocab_size": 500, "vector_size": 200, "oov_rate": 0.04},
    )
    oof_path, eval_path = ft_bilstm.save_oof_and_eval(
        output_dir=tmp_path,
        variant="normalized",
        oof_df=oof_df,
        eval_payload=eval_payload,
    )

    assert oof_path == tmp_path / "metrics" / "oof_fasttext_bilstm_normalized.csv"
    assert eval_path == tmp_path / "metrics" / "eval_fasttext_bilstm_normalized.json"

    with oof_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        data_rows = list(reader)
    assert header == ["comment_id", "fold", "y_true", "y_prob", "y_pred", "domain_category", "sampling_bucket"]
    assert len(data_rows) == 40

    loaded_eval = json.loads(eval_path.read_text(encoding="utf-8"))
    assert set(loaded_eval.keys()) >= {
        "model",
        "variant",
        "seed",
        "best_hyperparams",
        "per_fold",
        "summary_mean_std",
        "oof_overall",
        "extra",
    }
    assert loaded_eval["model"] == "fasttext_bilstm"
    assert loaded_eval["variant"] == "normalized"
    assert loaded_eval["seed"] == 42
    assert len(loaded_eval["per_fold"]) == 5
    required_fold_keys = {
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
    for fold_item in loaded_eval["per_fold"]:
        assert required_fold_keys.issubset(fold_item.keys())
        assert len(fold_item["confusion_matrix"]) == 2
        assert len(fold_item["confusion_matrix"][0]) == 2
    for metric_name in ft_bilstm.METRIC_NAMES:
        assert set(loaded_eval["summary_mean_std"][metric_name].keys()) == {"mean", "std"}
    assert {"vocab_size", "vector_size", "oov_rate"}.issubset(loaded_eval["extra"].keys())


def test_hyperparam_grid_and_cli_parsing(tmp_path):
    assert ft_bilstm.HYPERPARAM_GRID == {
        "num_layers": [1, 2],
        "hidden_size": [64, 128],
        "dropout": [0.2, 0.3, 0.5],
        "lr": [1e-3, 5e-4],
        "batch_size": [32, 64],
    }
    all_candidates = ft_bilstm.build_hyperparam_candidates()
    assert len(all_candidates) == 2 * 2 * 2 * 3 * 2 * 2  # 96 combinations

    sample_a = ft_bilstm.build_hyperparam_candidates(max_trials=6, seed=42)
    sample_b = ft_bilstm.build_hyperparam_candidates(max_trials=6, seed=42)
    assert sample_a == sample_b
    assert len(sample_a) == 6

    parser = ft_bilstm.build_arg_parser()
    args = parser.parse_args(
        [
            "--variant",
            "normalized",
            "--input-csv",
            str(tmp_path / "in.csv"),
            "--smoke-test",
            "--output-dir",
            str(tmp_path / "out"),
            "--tune",
            "--vector-size",
            "100",
        ]
    )
    assert args.variant == "normalized"
    assert args.input_csv == tmp_path / "in.csv"
    assert args.smoke_test is True
    assert args.output_dir == tmp_path / "out"
    assert args.tune is True
    assert args.vector_size == 100

    # --smoke-test without --output-dir never resolves to production outputs/
    smoke_default_out = ft_bilstm.resolve_output_dir(None, smoke_test=True)
    assert smoke_default_out != ft_bilstm.DEFAULT_OUTPUT_DIR
    assert ft_bilstm.resolve_output_dir(tmp_path / "custom", smoke_test=True) == tmp_path / "custom"


def test_set_seed_determinism_without_torch():
    ft_bilstm.set_seed(42)
    py_a = [random.random() for _ in range(5)]
    np_a = np.random.rand(5)

    ft_bilstm.set_seed(42)
    py_b = [random.random() for _ in range(5)]
    np_b = np.random.rand(5)

    assert py_a == py_b
    assert np.allclose(np_a, np_b)


def test_normalize_texts_and_binary_metrics_edge_cases():
    normed = ft_bilstm.normalize_texts([None, float("nan"), "  halo   g4c0r  "], variant="normalized")
    assert normed == ["", "", "halo gacor"]

    # Single-class edge case should not crash roc_auc / mcc.
    single_cls = ft_bilstm.compute_binary_metrics([0, 0, 0], [0.1, 0.2, 0.8])
    assert single_cls["mcc"] == 0.0
    assert single_cls["roc_auc"] == 0.0
    assert single_cls["confusion_matrix"] == [[2, 1], [0, 0]]

    # Perfect separation
    perfect = ft_bilstm.compute_binary_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert perfect["mcc"] == pytest.approx(1.0)
    assert perfect["f1_pos"] == pytest.approx(1.0)
    assert perfect["pr_auc"] == pytest.approx(1.0)
    assert perfect["roc_auc"] == pytest.approx(1.0)
    assert perfect["confusion_matrix"] == [[2, 0], [0, 2]]


@pytest.mark.skipif(not HAS_TORCH, reason="Requires torch for Bi-LSTM forward pass verification")
def test_bilstm_forward_handles_single_item_and_all_pad_sequences():
    import torch

    emb = np.random.default_rng(42).normal(0, 0.1, size=(10, 8)).astype(np.float32)
    emb[0] = 0.0
    model = ft_bilstm.build_bilstm_model(
        embedding_matrix=emb,
        hidden_size=6,
        num_layers=1,
        dropout=0.2,
    )
    model.train()
    x_single = torch.tensor([[2, 3, 0, 0]], dtype=torch.long)
    out_single = model(x_single)
    assert out_single.shape == (1,)
    assert torch.isfinite(out_single).all()

    model.eval()
    x_mixed = torch.tensor([[0, 0, 0, 0], [2, 4, 5, 0]], dtype=torch.long)
    out_mixed = model(x_mixed)
    assert out_mixed.shape == (2,)
    assert torch.isfinite(out_mixed).all()


@pytest.mark.skipif(
    not (HAS_TORCH and HAS_GENSIM),
    reason="Requires torch and gensim for end-to-end --smoke-test",
)
def test_full_smoke_test_cli_end_to_end(tmp_path):
    corpus_csv = _make_synthetic_corpus_csv(tmp_path / "corpus.csv", n_rows=60)
    splits_csv, gold_csv = _make_synthetic_splits_and_gold(tmp_path, n_rows=50)
    out_dir = tmp_path / "smoke_out"

    rc = ft_bilstm.main(
        [
            "--variant",
            "both",
            "--input-csv",
            str(corpus_csv),
            "--splits-csv",
            str(splits_csv),
            "--gold-csv",
            str(gold_csv),
            "--output-dir",
            str(out_dir),
            "--smoke-test",
            "--tune",
        ]
    )
    assert rc == 0

    for variant in ("raw", "normalized"):
        oof_csv = out_dir / "metrics" / f"oof_fasttext_bilstm_{variant}.csv"
        eval_json = out_dir / "metrics" / f"eval_fasttext_bilstm_{variant}.json"
        ft_model = out_dir / "models" / f"fasttext_{variant}.model"
        pt_ckpt = out_dir / "models" / f"fasttext_bilstm_{variant}.pt"
        vocab_json = out_dir / "models" / f"fasttext_bilstm_{variant}_vocab.json"

        assert oof_csv.exists()
        assert eval_json.exists()
        assert ft_model.exists()
        assert pt_ckpt.exists()
        assert vocab_json.exists()

        oof_df = pd.read_csv(oof_csv)
        assert list(oof_df.columns) == ft_bilstm.OOF_COLUMNS
        assert len(oof_df) == 50

        payload = json.loads(eval_json.read_text(encoding="utf-8"))
        assert payload["model"] == "fasttext_bilstm"
        assert payload["variant"] == variant
        assert payload["seed"] == 42
        assert len(payload["per_fold"]) == 5

        model, vocab, _ = ft_bilstm.load_bilstm_checkpoint(pt_ckpt, vocab_path=vocab_json, device="cpu")
        probs = ft_bilstm.predict_bilstm_probs(
            model,
            ["daftar 𝑴0𝑵𝑨4𝑫 gacor", "", "kata " * 110],
            vocab,
            variant=variant,
            device="cpu",
        )
        assert probs.shape == (3,)
        assert np.all((probs >= 0.0) & (probs <= 1.0))
