import ast
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = PROJECT_ROOT / "src" / "04_splits_and_eda.py"
GOLD_CSV = PROJECT_ROOT / "data" / "processed" / "gold_standard_labeled.csv"
REAL_SPLITS_CSV = PROJECT_ROOT / "data" / "processed" / "cv_splits_seed42.csv"
REAL_SPLITS_SUMMARY = PROJECT_ROOT / "outputs" / "metrics" / "cv_splits_summary.json"
V1_RAW_CSV = PROJECT_ROOT / "data" / "raw" / "raw_youtube_comments.csv"
V2_RAW_CSV = PROJECT_ROOT / "data" / "raw" / "raw_youtube_comments_v2_extra.csv"

import importlib.util


def _load_module():
    spec = importlib.util.spec_from_file_location("splits_and_eda_04", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = _load_module()


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _make_synthetic_gold_rows() -> list[dict]:
    domains = [
        "Gaming Esports",
        "Sepak Bola & Podcast Olahraga",
        "Kuliner & Hiburan Umum",
        "Politik & Debat Live",
        "Umum / Snowball",
    ]
    buckets = ["normal_stratified", "judol_candidate_unique", "hard_negative"]
    rows: list[dict] = []
    idx = 0
    # 15 unique groups, each with 3 duplicate rows -> 45 rows total, mixed classes across groups
    for g in range(15):
        label = 1 if g % 3 == 0 else 0
        domain = domains[g % len(domains)]
        bucket = buckets[g % len(buckets)]
        raw_text = (
            "🔥 𝑴0𝑵𝑨4𝑫 g4c0r diPulau777 P/U/L/A/U/W/I/N"
            if label == 1
            else "Timnas gacor menang 2-1 di sport77!"
        )
        for rep in range(3):
            rows.append(
                {
                    "comment_id": f"cid_{idx}",
                    "video_id": f"vid_{g % 4}",
                    "domain_category": domain,
                    "source_batch": "v2_extra",
                    "sampling_bucket": bucket,
                    "raw_text": raw_text,
                    "llm_label": label,
                    "llm_confidence": 0.99,
                    "gold_label": label,
                    "annotator_id": "najwan",
                    "normalized_group_key": f"group_{g:03d}",
                }
            )
            idx += 1
    return rows


def test_lazy_imports_no_optional_deps_at_module_top_level():
    tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"))
    banned_top_level = {
        "matplotlib",
        "seaborn",
        "wordcloud",
        "umap",
        "gensim",
        "torch",
        "transformers",
        "pyLDAvis",
        "psutil",
    }
    imported_roots: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])

    assert imported_roots.isdisjoint(banned_top_level), (
        f"Top-level optional imports found: {sorted(imported_roots & banned_top_level)}"
    )


def test_dynamic_import_normalizers_from_02():
    normalize_raw_minimal, normalize_4layer = mod.get_normalizers()
    assert normalize_raw_minimal("  𝑴0𝑵𝑨4𝑫   g4c0r  ") == "𝑴0𝑵𝑨4𝑫 g4c0r"
    assert normalize_4layer("  𝑴0𝑵𝑨4𝑫   g4c0r  ", profile="neural") == "mona4d gacor"


def test_build_cv_splits_zero_group_leakage(tmp_path: Path):
    gold_path = tmp_path / "gold.csv"
    splits_path = tmp_path / "splits.csv"
    summary_path = tmp_path / "summary.json"
    rows = _make_synthetic_gold_rows()
    _write_csv(gold_path, list(rows[0].keys()), rows)

    summary = mod.build_cv_splits(gold_path, splits_path, summary_path, n_splits=5, seed=42)
    assert summary["total_rows"] == len(rows)
    assert summary["unique_groups"] == 15
    assert summary["group_leakage_count"] == 0
    assert len(summary["folds"]) == 5

    with splits_path.open("r", encoding="utf-8-sig", newline="") as f:
        split_rows = list(csv.DictReader(f))
    assert len(split_rows) == len(rows)
    assert list(split_rows[0].keys()) == mod.CV_SPLIT_COLUMNS

    group_to_folds: dict[str, set[int]] = {}
    for r in split_rows:
        group_to_folds.setdefault(r["normalized_group_key"], set()).add(int(r["fold"]))
    assert all(len(fs) == 1 for fs in group_to_folds.values())


def test_build_cv_splits_deterministic_seed42(tmp_path: Path):
    gold_path = tmp_path / "gold.csv"
    rows = _make_synthetic_gold_rows()
    _write_csv(gold_path, list(rows[0].keys()), rows)

    s1 = tmp_path / "splits_1.csv"
    s2 = tmp_path / "splits_2.csv"
    j1 = tmp_path / "sum_1.json"
    j2 = tmp_path / "sum_2.json"

    sum1 = mod.build_cv_splits(gold_path, s1, j1, n_splits=5, seed=42)
    sum2 = mod.build_cv_splits(gold_path, s2, j2, n_splits=5, seed=42)

    assert s1.read_text(encoding="utf-8-sig") == s2.read_text(encoding="utf-8-sig")
    assert sum1["folds"] == sum2["folds"]
    assert sum1["overall_label_distribution"] == sum2["overall_label_distribution"]


def test_build_cv_splits_rejects_missing_gold_label(tmp_path: Path):
    gold_path = tmp_path / "gold_incomplete.csv"
    rows = _make_synthetic_gold_rows()
    rows[3]["gold_label"] = ""
    _write_csv(gold_path, list(rows[0].keys()), rows)

    with pytest.raises(ValueError, match="missing/invalid gold_label"):
        mod.build_cv_splits(
            gold_path,
            tmp_path / "splits.csv",
            tmp_path / "summary.json",
            n_splits=5,
            seed=42,
        )


def test_real_cv_splits_seed42_audit_5000_rows():
    assert REAL_SPLITS_CSV.exists(), "Run --only-splits to generate data/processed/cv_splits_seed42.csv"
    assert REAL_SPLITS_SUMMARY.exists(), "Run --only-splits to generate outputs/metrics/cv_splits_summary.json"

    with REAL_SPLITS_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == mod.CV_SPLIT_COLUMNS
        split_rows = list(reader)

    with GOLD_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        gold_rows = list(csv.DictReader(f))

    assert len(split_rows) == 5000
    assert len({r["comment_id"] for r in split_rows}) == 5000
    assert {r["comment_id"] for r in split_rows} == {r["comment_id"] for r in gold_rows}

    folds = {int(r["fold"]) for r in split_rows}
    assert folds == {0, 1, 2, 3, 4}

    label_counts = {0: 0, 1: 0}
    group_folds: dict[str, set[int]] = {}
    fold_labels: dict[int, set[int]] = {k: set() for k in range(5)}
    fold_domains: dict[int, set[str]] = {k: set() for k in range(5)}
    for r in split_rows:
        y = int(r["gold_label"])
        fold = int(r["fold"])
        label_counts[y] += 1
        group_folds.setdefault(r["normalized_group_key"], set()).add(fold)
        fold_labels[fold].add(y)
        fold_domains[fold].add(r["domain_category"])

    assert label_counts == {0: 3373, 1: 1627}
    assert len(group_folds) == 4675
    assert all(len(fs) == 1 for fs in group_folds.values()), "Zero group leakage violated!"
    for k in range(5):
        assert fold_labels[k] == {0, 1}
        assert len(fold_domains[k]) == 5

    summary = json.loads(REAL_SPLITS_SUMMARY.read_text(encoding="utf-8"))
    assert summary["seed"] == 42
    assert summary["n_splits"] == 5
    assert summary["total_rows"] == 5000
    assert summary["unique_groups"] == 4675
    assert summary["group_leakage_count"] == 0
    assert summary["overall_label_distribution"] == {"0": 3373, "1": 1627}
    assert sum(f["val_rows"] for f in summary["folds"]) == 5000
    assert all(f["group_overlap_count"] == 0 for f in summary["folds"])


def test_compute_vocabulary_shrinkage_helper():
    normalize_raw_minimal, normalize_4layer = mod.get_normalizers()
    samples = [
        "𝑴0𝑵𝑨4𝑫 g4c0r sekali",
        "MONA4D gacor sekali",
        "P/U/L/A/U/W/I/N bagusss",
        "P͟͟U͟͟L͟͟A͟͟U͟͟W͟͟I͟͟N͟͟ bagus",
        "diPulau777 gacir",
        "di pulau777 gacor",
    ]
    raw = [normalize_raw_minimal(t) for t in samples]
    norm = [normalize_4layer(t, profile="neural") for t in samples]

    stats = mod.compute_vocabulary_shrinkage(raw, norm)
    assert stats["n_docs"] == 6
    assert stats["raw_vocab_size"] > stats["norm_vocab_size"]
    assert stats["vocab_reduction_count"] == stats["raw_vocab_size"] - stats["norm_vocab_size"]
    assert 0.0 < stats["vocab_shrinkage_pct"] < 100.0


def test_compute_cross_fold_oov_reduction_helper():
    normalize_raw_minimal, normalize_4layer = mod.get_normalizers()
    samples = [
        "pulauwin gacor banget",
        "mona4d menang terus",
        "timnas main bagus",
        "P/U/L/A/U/W/I/N g4c0r bangettt",
        "𝑴0𝑵𝑨4𝑫 menangg teruss",
    ]
    folds = [0, 0, 0, 1, 1]
    raw = [normalize_raw_minimal(t) for t in samples]
    norm = [normalize_4layer(t, profile="neural") for t in samples]

    oov = mod.compute_cross_fold_oov_reduction(raw, norm, folds)
    assert oov["n_folds"] == 2
    assert oov["raw_mean_oov_token_rate"] > oov["norm_mean_oov_token_rate"]
    assert oov["oov_token_reduction_pct"] > 0.0
    assert len(oov["per_fold"]) == 2


def test_compute_obfuscation_by_domain_all_7_types_and_zwsp_guard():
    records = [
        {"raw_text": "𝑴𝑶𝑵𝑨", "domain_category": "Gaming Esports", "gold_label": 1},
        {"raw_text": "𝐷𝑂Я𝑨77 pasτi", "domain_category": "Gaming Esports", "gold_label": 1},
        {"raw_text": "P͟͟U͟͟L͟͟A͟͟U͟͟W͟͟I͟͟N͟͟", "domain_category": "Sepak Bola & Podcast Olahraga", "gold_label": 1},
        {"raw_text": "P/U/L/A/U/W/I/N", "domain_category": "Sepak Bola & Podcast Olahraga", "gold_label": 1},
        {"raw_text": "de po 50", "domain_category": "Umum / Snowball", "gold_label": 1},
        {"raw_text": "diPulau777 mantap", "domain_category": "Umum / Snowball", "gold_label": 1},
        {"raw_text": "g4c0r parah", "domain_category": "Politik & Debat Live", "gold_label": 1},
        {"raw_text": "@user\u200b komentar biasa bang", "domain_category": "Kuliner & Hiburan Umum", "gold_label": 0},
    ]
    res = mod.compute_obfuscation_by_domain(records)
    assert res["total_rows"] == 8
    assert res["obfuscated_rows"] == 7
    for obf_t in mod.OBFUSCATION_TYPES:
        assert res["overall_type_counts"][obf_t] >= 1
    kuliner = res["by_domain"]["Kuliner & Hiburan Umum"]
    assert kuliner["obfuscated_rows"] == 0
    assert kuliner["zero_width_nonzero_rows"] == 1


def test_compute_text_length_stats_judol_vs_non_judol():
    raw = ["pendek", "ini komentar biasa panjangnya sedang", "promo situs panjang sekali gacor banget"]
    norm = ["pendek", "ini komentar biasa panjangnya sedang", "promo situs panjang sekali gacor banget"]
    labels = [0, 0, 1]
    stats = mod.compute_text_length_stats(raw, norm, labels)
    assert stats["all"]["raw_word_len"]["count"] == 3
    assert stats["non_judol_0"]["raw_word_len"]["count"] == 2
    assert stats["judol_1"]["raw_word_len"]["count"] == 1
    assert stats["judol_1"]["raw_word_len"]["median"] == 6.0


def test_compute_tfidf_sparsity_comparison_helper():
    normalize_raw_minimal, normalize_4layer = mod.get_normalizers()
    samples = [
        "𝑴0𝑵𝑨4𝑫 g4c0r diPulau777 P/U/L/A/U/W/I/N",
        "MONA4D gacor di pulau777 pulauwin",
        "timnas main bagus di sport77",
        "pemain timnas gacor sekali hari ini",
        "stop judi online dan jangan deposit",
        "P͟͟U͟͟L͟͟A͟͟U͟͟W͟͟I͟͟N͟͟ gacir maxwin",
    ]
    raw = [normalize_raw_minimal(t) for t in samples]
    norm = [normalize_4layer(t, profile="lexical") for t in samples]

    res = mod.compute_tfidf_sparsity_comparison(raw, norm)
    for key in ("raw", "normalized_lexical"):
        block = res[key]
        assert block["n_docs"] == 6
        assert block["n_features"] == block["word_n_features"] + block["char_n_features"]
        assert block["n_features"] > 0
        assert 0.0 <= block["sparsity_pct"] <= 100.0
        assert block["sparsity_pct"] + block["density_pct"] == pytest.approx(100.0)
        assert block["avg_nonzero_per_doc"] > 0.0


def test_top_k_cosine_neighbors_pure_numpy():
    emb = {
        "pulau777": np.array([1.0, 0.0, 0.0]),
        "pulauwin": np.array([0.95, 0.1, 0.0]),
        "gacor": np.array([0.8, 0.4, 0.0]),
        "sport77": np.array([0.0, 1.0, 0.0]),
        "timnas": np.array([-0.5, 0.8, 0.0]),
        "zero": np.array([0.0, 0.0, 0.0]),
    }
    top2 = mod.top_k_cosine_neighbors("pulau777", emb, k=2)
    assert [x["word"] for x in top2] == ["pulauwin", "gacor"]
    assert top2[0]["cosine_similarity"] > top2[1]["cosine_similarity"]
    assert top2[0]["rank"] == 1
    assert all(x["word"] != "pulau777" for x in top2)

    with pytest.raises(KeyError):
        mod.top_k_cosine_neighbors("missing_word", emb, k=5)


def test_load_unsupervised_corpus_tmp_and_real_readonly(tmp_path: Path):
    v1_tmp = tmp_path / "v1.csv"
    v2_tmp = tmp_path / "v2.csv"
    _write_csv(
        v1_tmp,
        ["comment_id", "raw_text"],
        [
            {"comment_id": "c1", "raw_text": "komentar satu"},
            {"comment_id": "c2", "raw_text": "   "},
        ],
    )
    _write_csv(
        v2_tmp,
        ["comment_id", "raw_text"],
        [
            {"comment_id": "c1", "raw_text": "komentar satu duplikat"},
            {"comment_id": "c3", "raw_text": "komentar tiga"},
        ],
    )
    combined_texts, combined_meta = mod.load_unsupervised_corpus(v1_csv=v1_tmp, v2_csv=v2_tmp)
    assert combined_texts == ["komentar satu", "komentar tiga"]
    assert combined_meta["dropped_empty_rows"] == 1
    assert combined_meta["dropped_duplicate_rows"] == 1

    single_texts, single_meta = mod.load_unsupervised_corpus(input_csv=v2_tmp)
    assert single_texts == ["komentar satu duplikat", "komentar tiga"]
    assert single_meta["loaded_rows"] == 2

    if V1_RAW_CSV.exists() and V2_RAW_CSV.exists():
        real_texts, real_meta = mod.load_unsupervised_corpus()
        assert len(real_texts) == 81044
        assert real_meta["total_input_rows"] == 81066
        assert real_meta["dropped_empty_rows"] == 22

        v2_only_texts, v2_meta = mod.load_unsupervised_corpus(input_csv=V2_RAW_CSV)
        assert len(v2_only_texts) == 49418
        assert v2_meta["dropped_empty_rows"] == 19


def test_cli_only_splits_and_smoke_test_end_to_end(tmp_path: Path):
    gold_path = tmp_path / "gold.csv"
    splits_path = tmp_path / "splits.csv"
    out_only_splits = tmp_path / "out_only_splits"
    rows = _make_synthetic_gold_rows()
    _write_csv(gold_path, list(rows[0].keys()), rows)

    res_splits = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--only-splits",
            "--gold-csv",
            str(gold_path),
            "--splits-csv",
            str(splits_path),
            "--output-dir",
            str(out_only_splits),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_splits.returncode == 0, res_splits.stderr
    assert splits_path.exists()
    assert (out_only_splits / "metrics" / "cv_splits_summary.json").exists()
    assert not (out_only_splits / "metrics" / "eda_stage1_summary.json").exists()

    smoke_out = tmp_path / "smoke_out"
    res_smoke = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--smoke-test",
            "--gold-csv",
            str(gold_path),
            "--output-dir",
            str(smoke_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_smoke.returncode == 0, res_smoke.stderr
    assert (smoke_out / "cv_splits_seed42.csv").exists()
    assert (smoke_out / "metrics" / "cv_splits_summary.json").exists()
    assert (smoke_out / "metrics" / "eda_stage1_summary.json").exists()
    assert (smoke_out / "metrics" / "eda_obfuscation_by_domain.csv").exists()
    assert (smoke_out / "metrics" / "eda_text_length_stats.csv").exists()
    assert (smoke_out / "metrics" / "eda_tfidf_sparsity.json").exists()
    assert (smoke_out / "metrics" / "eda_stage2_summary.json").exists()
