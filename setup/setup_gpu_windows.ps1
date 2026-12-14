# Create the project virtual environment and install its single consolidated dependency set.
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $ProjectRoot
try {
    # Keep environment creation at the project root so documented commands remain portable.
    py -3.11 -m venv .venv
    $Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
    & $Python -m pip install --upgrade pip setuptools wheel
    & $Python -m pip install -r setup\requirements.txt
    # GPU-specific wheels are intentionally selected separately for local driver compatibility.
    Write-Host 'Python project dependencies installed.'
    Write-Host 'For GPU training, install matching torch/torchvision using the official PyTorch selector.'
    Write-Host 'For InsightFace CUDA, install onnxruntime-gpu instead of onnxruntime.'
    Write-Host 'For Intel/DirectML, replace CPU ONNX Runtime: uninstall onnxruntime, then install onnxruntime-directml.'
    Write-Host 'See README.md for the pinned DirectML command and runtime verification.'
    Write-Host 'Verify with: .\.venv\Scripts\python.exe setup\gpu_check.py'
    Write-Host 'Run the dashboard with: .\.venv\Scripts\python.exe main.py dashboard'
}
finally {
    Pop-Location
}
