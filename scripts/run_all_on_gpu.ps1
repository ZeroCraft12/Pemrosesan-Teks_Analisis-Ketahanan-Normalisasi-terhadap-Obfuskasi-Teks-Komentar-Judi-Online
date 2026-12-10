# End-to-End GPU Experiment & Notebook Execution Runner (Windows PowerShell 5.1+)
# Usage: .\scripts\run_all_on_gpu.ps1
#
# Note on Step 7 (nbconvert --execute):
#   notebooks/Main_Pipeline_Pemteks_Judol.ipynb ships with `RUN_FULL_TRAINING = False`
#   so that Step 7 displays and verifies all freshly generated metrics, tables, and
#   300 DPI figures from Steps 1-6 without redundantly re-running full GPU training.

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptDir
Set-Location $RepoRoot

$VenvPythonWin = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$VenvPythonPosix = Join-Path $RepoRoot ".venv\bin\python"

if (Test-Path $VenvPythonWin) {
    $PythonExe = $VenvPythonWin
} elseif (Test-Path $VenvPythonPosix) {
    $PythonExe = $VenvPythonPosix
} else {
    $CmdPython = Get-Command python -ErrorAction SilentlyContinue
    if ($null -eq $CmdPython) {
        Write-Error "Python executable not found in .venv or PATH. Create .venv and install requirements.txt first."
        exit 1
    }
    $PythonExe = $CmdPython.Source
    Write-Warning ".venv not found at '$VenvPythonWin'; falling back to PATH python: $PythonExe"
}

Write-Host "========================================================================"
Write-Host " Pemteks UAS — Full GPU Pipeline Runner (PowerShell)"
Write-Host " Repo Root : $RepoRoot"
Write-Host " Python    : $PythonExe"
Write-Host "========================================================================"

$GpuCheckScript = @"
import sys
print('Python Version :', sys.version.split()[0])
try:
    import torch
except ImportError as exc:
    print('ERROR: PyTorch is not installed:', exc)
    sys.exit(2)
cuda_ok = torch.cuda.is_available()
print('PyTorch Version:', torch.__version__)
print('CUDA Available :', cuda_ok)
if cuda_ok:
    print('GPU Count      :', torch.cuda.device_count())
    print('GPU Name       :', torch.cuda.get_device_name(0))
else:
    print('WARNING: torch.cuda.is_available() is False; deep models will run on CPU.')
"@

& $PythonExe -c $GpuCheckScript
if ($LASTEXITCODE -ne 0) {
    Write-Error "Environment / PyTorch check failed with exit code $LASTEXITCODE."
    exit $LASTEXITCODE
}

$TotalStopwatch = [System.Diagnostics.Stopwatch]::StartNew()

function Invoke-PipelineStep {
    param(
        [Parameter(Mandatory = $true)][string]$StepLabel,
        [Parameter(Mandatory = $true)][string[]]$CliArgs
    )
    $TsStart = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host ""
    Write-Host "[$TsStart] >>> START: $StepLabel"
    Write-Host "Command: $PythonExe $($CliArgs -join ' ')"
    $Sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $PythonExe @CliArgs
    $ExitCode = $LASTEXITCODE
    $Sw.Stop()
    if ($ExitCode -ne 0) {
        Write-Error "FAILED ($StepLabel) with exit code $ExitCode after $([math]::Round($Sw.Elapsed.TotalSeconds, 2))s."
        exit $ExitCode
    }
    $TsEnd = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$TsEnd] <<< DONE : $StepLabel (elapsed: $($Sw.Elapsed.ToString('hh\:mm\:ss\.ff')))"
}

# 1. StratifiedGroupKFold Splits & Stage 1/2 EDA
Invoke-PipelineStep -StepLabel "Step 1/7: Splits & EDA (Stage 1 + Stage 2)" -CliArgs @(
    "src/04_splits_and_eda.py", "--stage", "all"
)

# 2. Generation 1: TF-IDF Word+Char SVM & MLP (Raw vs 4-Layer Normalized)
Invoke-PipelineStep -StepLabel "Step 2/7: Train TF-IDF SVM & MLP (both variants)" -CliArgs @(
    "src/05_train_tfidf_models.py", "--variant", "both", "--models", "both"
)

# 3. Generation 2: Custom FastText + Bi-LSTM from scratch (Raw vs 4-Layer Normalized)
Invoke-PipelineStep -StepLabel "Step 3/7: Train Custom FastText + Bi-LSTM (both variants)" -CliArgs @(
    "src/06_train_fasttext_bilstm.py", "--variant", "both"
)

# 4. Generation 3: Fine-Tuned IndoBERT (Raw vs 4-Layer Normalized)
Invoke-PipelineStep -StepLabel "Step 4/7: Fine-Tune IndoBERT (both variants)" -CliArgs @(
    "src/07_train_indobert.py", "--variant", "both"
)

# 5. Downstream Unsupervised Analysis & Error Analysis
Invoke-PipelineStep -StepLabel "Step 5/7: LDA, Text Clustering & Error Analysis" -CliArgs @(
    "src/08_lda_clustering_error.py", "--stages", "lda,clustering,error"
)

# 6. Isolated Deployment Profiling (separate subprocess per model) + External Test
$BenchmarkModels = @("tfidf_svm", "tfidf_mlp", "fasttext_bilstm", "indobert")
foreach ($ModelName in $BenchmarkModels) {
    Invoke-PipelineStep -StepLabel "Step 6/7: Isolated Deployment Benchmark ($ModelName normalized)" -CliArgs @(
        "src/09_benchmark_and_external.py", "--model", $ModelName, "--variant", "normalized", "--mode", "benchmark"
    )
}

Invoke-PipelineStep -StepLabel "Step 6b/7: External Cross-Platform Test Evaluation" -CliArgs @(
    "src/09_benchmark_and_external.py", "--mode", "external"
)

# 7. Execute Master Notebook in-place (RUN_FULL_TRAINING = False displays all freshly generated outputs)
Invoke-PipelineStep -StepLabel "Step 7/7: Execute Master Notebook via nbconvert" -CliArgs @(
    "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
    "notebooks/Main_Pipeline_Pemteks_Judol.ipynb",
    "--ExecutePreprocessor.timeout=1800"
)

$TotalStopwatch.Stop()
Write-Host ""
Write-Host "========================================================================"
Write-Host " ALL PIPELINE STEPS COMPLETED SUCCESSFULLY!"
Write-Host " Total Elapsed Time: $($TotalStopwatch.Elapsed.ToString('hh\:mm\:ss'))"
Write-Host " Next: inspect outputs/metrics/, outputs/figures/, and push updated"
Write-Host "       metrics/figures/notebook back to GitHub (excluding outputs/models/)."
Write-Host "========================================================================"
