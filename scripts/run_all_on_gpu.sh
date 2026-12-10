#!/usr/bin/env bash
# End-to-End GPU Experiment & Notebook Execution Runner (Linux / macOS / WSL / Git Bash)
# Usage: bash scripts/run_all_on_gpu.sh
#
# Note on Step 7 (nbconvert --execute):
#   notebooks/Main_Pipeline_Pemteks_Judol.ipynb ships with `RUN_FULL_TRAINING = False`
#   so that Step 7 displays and verifies all freshly generated metrics, tables, and
#   300 DPI figures from Steps 1-6 without redundantly re-running full GPU training.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON_EXE="${REPO_ROOT}/.venv/bin/python"
elif [[ -x "${REPO_ROOT}/.venv/Scripts/python.exe" ]]; then
    PYTHON_EXE="${REPO_ROOT}/.venv/Scripts/python.exe"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_EXE="$(command -v python3)"
    echo "[WARNING] .venv not found; falling back to PATH python3: ${PYTHON_EXE}" >&2
elif command -v python >/dev/null 2>&1; then
    PYTHON_EXE="$(command -v python)"
    echo "[WARNING] .venv not found; falling back to PATH python: ${PYTHON_EXE}" >&2
else
    echo "[ERROR] Python executable not found in .venv or PATH." >&2
    exit 1
fi

echo "========================================================================"
echo " Pemteks UAS — Full GPU Pipeline Runner (Bash)"
echo " Repo Root : ${REPO_ROOT}"
echo " Python    : ${PYTHON_EXE}"
echo "========================================================================"

"${PYTHON_EXE}" - <<'PY'
import sys
print("Python Version :", sys.version.split()[0])
try:
    import torch
except ImportError as exc:
    print("ERROR: PyTorch is not installed:", exc)
    sys.exit(2)
cuda_ok = torch.cuda.is_available()
print("PyTorch Version:", torch.__version__)
print("CUDA Available :", cuda_ok)
if cuda_ok:
    print("GPU Count      :", torch.cuda.device_count())
    print("GPU Name       :", torch.cuda.get_device_name(0))
else:
    print("WARNING: torch.cuda.is_available() is False; deep models will run on CPU.")
PY

TOTAL_START_TS=$(date +%s)

run_step() {
    local step_label="$1"
    shift
    local start_ts
    start_ts=$(date +%s)
    echo ""
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] >>> START: ${step_label}"
    echo "Command: ${PYTHON_EXE} $*"
    "${PYTHON_EXE}" "$@"
    local end_ts
    end_ts=$(date +%s)
    local elapsed=$((end_ts - start_ts))
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] <<< DONE : ${step_label} (elapsed: ${elapsed}s)"
}

# 1. StratifiedGroupKFold Splits & Stage 1/2 EDA
run_step "Step 1/7: Splits & EDA (Stage 1 + Stage 2)" \
    src/04_splits_and_eda.py --stage all

# 2. Generation 1: TF-IDF Word+Char SVM & MLP (Raw vs 4-Layer Normalized)
run_step "Step 2/7: Train TF-IDF SVM & MLP (both variants)" \
    src/05_train_tfidf_models.py --variant both --models both

# 3. Generation 2: Custom FastText + Bi-LSTM from scratch (Raw vs 4-Layer Normalized)
run_step "Step 3/7: Train Custom FastText + Bi-LSTM (both variants)" \
    src/06_train_fasttext_bilstm.py --variant both

# 4. Generation 3: Fine-Tuned IndoBERT (Raw vs 4-Layer Normalized)
run_step "Step 4/7: Fine-Tune IndoBERT (both variants)" \
    src/07_train_indobert.py --variant both

# 5. Downstream Unsupervised Analysis & Error Analysis
run_step "Step 5/7: LDA, Text Clustering & Error Analysis" \
    src/08_lda_clustering_error.py --stages lda,clustering,error

# 6. Isolated Deployment Profiling (separate subprocess per model) + External Test
for model_name in tfidf_svm tfidf_mlp fasttext_bilstm indobert; do
    run_step "Step 6/7: Isolated Deployment Benchmark (${model_name} normalized)" \
        src/09_benchmark_and_external.py --model "${model_name}" --variant normalized --mode benchmark
done

run_step "Step 6b/7: External Cross-Platform Test Evaluation" \
    src/09_benchmark_and_external.py --mode external

# 7. Execute Master Notebook in-place (RUN_FULL_TRAINING = False displays all freshly generated outputs)
run_step "Step 7/7: Execute Master Notebook via nbconvert" \
    -m jupyter nbconvert --to notebook --execute --inplace \
    notebooks/Main_Pipeline_Pemteks_Judol.ipynb \
    --ExecutePreprocessor.timeout=1800

TOTAL_END_TS=$(date +%s)
TOTAL_ELAPSED=$((TOTAL_END_TS - TOTAL_START_TS))
echo ""
echo "========================================================================"
echo " ALL PIPELINE STEPS COMPLETED SUCCESSFULLY!"
echo " Total Elapsed Time: ${TOTAL_ELAPSED}s"
echo " Next: inspect outputs/metrics/, outputs/figures/, and push updated"
echo "       metrics/figures/notebook back to GitHub (excluding outputs/models/)."
echo "========================================================================"
