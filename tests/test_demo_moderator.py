import ast
import importlib.util
import json
import re
import sys
from pathlib import Path

import joblib
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_ROOT / "app" / "demo_moderator.py"
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "Main_Pipeline_Pemteks_Judol.ipynb"
PS1_PATH = PROJECT_ROOT / "scripts" / "run_all_on_gpu.ps1"
SH_PATH = PROJECT_ROOT / "scripts" / "run_all_on_gpu.sh"
NEW_REPO_SLUG = "Pemrosesan-Teks_Analisis-Ketahanan-Normalisasi-terhadap-Obfuskasi-Teks-Komentar-Judi-Online"


def _load_demo_module():
    spec = importlib.util.spec_from_file_location("demo_moderator_test", APP_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


demo = _load_demo_module()


def _fit_smoke_tfidf_svm_pipeline() -> Pipeline:
    _, normalize_4layer = demo.get_normalizers()
    samples = [
        ("Daftar sekarang di mona4d gacor maxwin jp tiap hari", 1),
        ("Main di pulau777 auto wede cepat gacor bos", 1),
        ("Gabung di pulauwin resmi pasti cair depo 50", 1),
        ("Promo aero88 bonus member baru slot jackpot maxwin", 1),
        ("Pulauwin gacor banget langsung wd jutaan hari ini", 1),
        ("Timnas Indonesia bermain gacor menang 2-1 lawan rival", 0),
        ("Nonton analisis pertandingan di sport77 sangat seru", 0),
        ("Stop deposit judi online jangan mau jadi korban bot judol", 0),
        ("Resep mie goreng spesial enak banget buat makan malam", 0),
        ("Pertandingan liga1 musim ini sangat kompetitif dan adil", 0),
    ]
    texts = [str(normalize_4layer(t, profile="lexical", return_meta=False)) for t, _ in samples]
    y = [lbl for _, lbl in samples]

    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), smooth_idf=True, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), smooth_idf=True, sublinear_tf=True)),
        ]
    )
    clf = CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=42), cv=3)
    pipe = Pipeline([("features", features), ("clf", clf)])
    pipe.fit(texts, y)
    return pipe


def test_demo_moderator_lazy_imports_no_forbidden_top_level():
    forbidden = {"streamlit", "torch", "transformers", "gensim", "matplotlib", "seaborn", "pyLDAvis"}
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    top_level: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level.add(node.module.split(".")[0])

    assert not (top_level & forbidden), f"Unexpected top-level heavy imports: {top_level & forbidden}"
    assert demo.SEED == 42
    assert callable(demo.discover_available_models)
    assert callable(demo.load_best_available_model)
    assert callable(demo.predict_comment)
    assert callable(demo.render_streamlit_app)


def test_explain_normalization_steps_layers_1_to_4():
    _, normalize_4layer = demo.get_normalizers()
    raw_obf = "@user\u200b de po 50 di 𝘼𝐸ЯО88 P/U/L/A/U/W/I/N g4c0r diPulau777"
    steps = demo.explain_normalization_steps(raw_obf, profile="neural")

    assert steps["raw_input"] == raw_obf
    assert "𝘼𝐸ЯО88" in steps["raw_minimal"]
    assert "AERO88" in steps["layer2_homoglyphs"]
    assert "aero88" in steps["layer4_final"]
    assert "pulauwin" in steps["layer4_final"]
    assert "gacor" in steps["layer4_final"]
    assert "pulau777" in steps["layer4_final"]
    assert steps["layer4_final"] == normalize_4layer(raw_obf, profile="neural", return_meta=False)

    meta = steps["obfuscation_meta"]
    assert meta["has_obfuscation"] is True
    assert meta["zero_width_count"] >= 1
    assert set(meta["obfuscation_types"]) >= {"unicode_styling", "homoglyph", "separator_split", "leetspeak"}

    safe_steps = demo.explain_normalization_steps(
        "Timnas menang 2-1 di Sport77! STOP DEPOSIT JUDI ONLINE.", profile="neural"
    )
    assert "2-1" in safe_steps["layer4_final"]
    assert "sport77" in safe_steps["layer4_final"]
    assert "stop" in safe_steps["layer4_final"]


def test_discover_available_models_priority_and_placeholder_filtering(tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Empty dir without config.json / weights must be ignored
    (models_dir / "indobert_raw").mkdir()

    # Valid artifacts in mixed order
    (models_dir / "tfidf_svm_raw.joblib").write_bytes(b"dummy")
    (models_dir / "tfidf_svm_normalized.joblib").write_bytes(b"dummy")
    (models_dir / "tfidf_mlp_normalized.joblib").write_bytes(b"dummy")
    (models_dir / "fasttext_bilstm_normalized.pt").write_bytes(b"dummy")
    indobert_norm = models_dir / "indobert_normalized"
    indobert_norm.mkdir()
    (indobert_norm / "config.json").write_text('{"model_type": "bert"}', encoding="utf-8")

    found = demo.discover_available_models(models_dir)
    keys = [item["key"] for item in found]

    assert "indobert_raw" not in keys
    assert keys == [
        "indobert_normalized",
        "fasttext_bilstm_normalized",
        "tfidf_mlp_normalized",
        "tfidf_svm_normalized",
        "tfidf_svm_raw",
    ]
    svm_norm = next(item for item in found if item["key"] == "tfidf_svm_normalized")
    assert svm_norm["loadable"] is True
    assert svm_norm["profile"] == "lexical"


def test_predict_comment_missing_model_never_fabricates_scores(tmp_path: Path):
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()

    with pytest.raises(FileNotFoundError, match="No trained model weights found"):
        demo.load_best_available_model(empty_models)

    with pytest.raises(FileNotFoundError):
        demo.predict_comment("de po 50 di 𝘼𝐸ЯО88", model_bundle=None, models_dir=empty_models, raise_on_missing=True)

    res = demo.predict_comment("de po 50 di 𝘼𝐸ЯО88", model_bundle=None, models_dir=empty_models, raise_on_missing=False)
    assert res["status"] == "no_trained_model"
    assert res["probability"] is None
    assert res["predicted_label"] is None
    assert res["model_used"] is None
    assert "aero88" in res["normalized_text"]
    assert res["obfuscation_meta"]["has_obfuscation"] is True
    assert res["latency_ms"] >= 0.0


def test_predict_comment_with_smoke_tfidf_svm_bundle(tmp_path: Path):
    pipe = _fit_smoke_tfidf_svm_pipeline()
    bundle_dict = {
        "pipeline": pipe,
        "threshold": 0.5,
        "model_used": "tfidf_svm_normalized",
        "model_name": "tfidf_svm",
        "variant": "normalized",
        "profile": "lexical",
    }

    judol_text = "05:35 ⚡️Ｐ ＵＬ 4 Ｕ Ｗ 1 Ｎ ⚡️ g4c0r maxwin jp diPulau777"
    res_pos = demo.predict_comment(judol_text, model_bundle=bundle_dict)
    assert res_pos["status"] == "ok"
    assert res_pos["raw_text"] == judol_text
    assert "pulauwin" in res_pos["normalized_text"]
    assert "gacor" in res_pos["normalized_text"]
    assert res_pos["obfuscation_meta"]["has_obfuscation"] is True
    assert res_pos["model_used"] == "tfidf_svm_normalized"
    assert isinstance(res_pos["probability"], float)
    assert 0.0 <= res_pos["probability"] <= 1.0
    assert res_pos["predicted_label"] == 1
    assert res_pos["decision"] == demo.DECISION_JUDOL
    assert res_pos["latency_ms"] >= 0.0

    safe_text = "Stop deposit judi online jangan mau jadi korban bot, nonton sport77 menang 2-1"
    res_neg = demo.predict_comment(safe_text, model_bundle=bundle_dict)
    assert res_neg["status"] == "ok"
    assert res_neg["predicted_label"] == 0
    assert res_neg["decision"] == demo.DECISION_AMAN
    assert "sport77" in res_neg["normalized_text"]
    assert "2-1" in res_neg["normalized_text"]


def test_load_best_available_model_from_disk_and_predict(tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    pipe = _fit_smoke_tfidf_svm_pipeline()
    joblib.dump(pipe, models_dir / "tfidf_svm_normalized.joblib")

    loaded = demo.load_best_available_model(models_dir)
    assert loaded["model_used"] == "tfidf_svm_normalized"

    res = demo.predict_comment("de po 50 di 𝘼𝐸ЯО88 g4c0r maxwin", model_bundle=None, models_dir=models_dir)
    assert res["status"] == "ok"
    assert res["model_used"] == "tfidf_svm_normalized"
    assert res["predicted_label"] in (0, 1)
    assert res["decision"] in (demo.DECISION_JUDOL, demo.DECISION_AMAN)


def test_demo_sample_comments_normalize_cleanly(tmp_path: Path):
    empty_dir = tmp_path / "no_models"
    empty_dir.mkdir()
    assert len(demo.SAMPLE_DEMO_COMMENTS) >= 5
    for _, sample_text in demo.SAMPLE_DEMO_COMMENTS:
        res = demo.predict_comment(sample_text, models_dir=empty_dir)
        assert res["status"] == "no_trained_model"
        assert res["normalized_text"].strip() != ""
        assert res["probability"] is None


def test_notebook_schema_sections_ast_and_bagian9():
    assert NOTEBOOK_PATH.exists(), f"Missing notebook: {NOTEBOOK_PATH}"
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] >= 5
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 20

    markdown_text = "\n".join(
        "".join(cell["source"])
        for cell in nb["cells"]
        if cell["cell_type"] == "markdown"
    )
    code_cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) >= 10

    # Verify all 10 sections (Bagian 0..9) + anchor links + repo URL
    for idx in range(10):
        assert re.search(rf"^#+\s+Bagian {idx}\b", markdown_text, flags=re.MULTILINE), f"Missing Bagian {idx} heading"
        assert f"#bagian-{idx}" in markdown_text, f"Missing TOC anchor #bagian-{idx}"
        assert f'id="bagian-{idx}"' in markdown_text, f"Missing HTML anchor id='bagian-{idx}'"

    assert NEW_REPO_SLUG in markdown_text
    full_code = "\n".join("".join(c["source"]) for c in code_cells)
    assert NEW_REPO_SLUG in full_code
    assert re.search(r"^\s*RUN_FULL_TRAINING\s*=\s*False\b", full_code, flags=re.MULTILINE)

    # Every code cell must parse cleanly as valid Python (no raw ! or % IPython magics)
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src)

    # Bagian 9 must invoke 09_benchmark_and_external.py via subprocess.run for each of the 4 models
    bagian9_idx = next(
        i for i, c in enumerate(nb["cells"])
        if c["cell_type"] == "markdown" and "Bagian 9" in "".join(c["source"])
    )
    bagian9_code = "\n".join(
        "".join(c["source"])
        for c in nb["cells"][bagian9_idx:]
        if c["cell_type"] == "code"
    )
    assert "09_benchmark_and_external.py" in bagian9_code
    assert "subprocess.run" in bagian9_code
    for model_name in ("tfidf_svm", "tfidf_mlp", "fasttext_bilstm", "indobert"):
        assert model_name in bagian9_code, f"Missing {model_name} in Bagian 9 benchmark loop"
    assert "deployment_benchmark.json" in bagian9_code
    assert "predict_comment" in bagian9_code


def test_gpu_runner_scripts_exist_and_cover_all_stages():
    assert PS1_PATH.exists(), f"Missing {PS1_PATH}"
    assert SH_PATH.exists(), f"Missing {SH_PATH}"

    ps1_text = PS1_PATH.read_text(encoding="utf-8")
    sh_text = SH_PATH.read_text(encoding="utf-8")

    # PowerShell 5.1 must not contain bash && chaining
    assert "&&" not in ps1_text

    required_fragments = [
        "torch.cuda.is_available()",
        "src/04_splits_and_eda.py",
        "--stage",
        "src/05_train_tfidf_models.py",
        "src/06_train_fasttext_bilstm.py",
        "src/07_train_indobert.py",
        "src/08_lda_clustering_error.py",
        "lda,clustering,error",
        "src/09_benchmark_and_external.py",
        "tfidf_svm",
        "tfidf_mlp",
        "fasttext_bilstm",
        "indobert",
        "--mode",
        "external",
        "nbconvert",
        "--execute",
        "notebooks/Main_Pipeline_Pemteks_Judol.ipynb",
        "--ExecutePreprocessor.timeout=1800",
    ]
    for frag in required_fragments:
        assert frag in ps1_text, f"Missing {frag!r} in run_all_on_gpu.ps1"
        assert frag in sh_text, f"Missing {frag!r} in run_all_on_gpu.sh"

    assert "LASTEXITCODE" in ps1_text
    assert "set -euo pipefail" in sh_text
