param(
    [string]$Python = "3.12",
    [string]$TorchIndex = "https://download.pytorch.org/whl/cu124",
    [string]$Venv = ".venv"
)

$ErrorActionPreference = "Stop"
if (-not $env:UV_CACHE_DIR) {
    $env:UV_CACHE_DIR = Join-Path (Get-Location) ".uvcache"
}
Write-Host "UV_CACHE_DIR = $env:UV_CACHE_DIR"

uv venv $Venv --python $Python
$py = Join-Path $Venv "Scripts\python.exe"

Write-Host "Installing CUDA torch/torchvision from $TorchIndex"
uv pip install --python $py "torch==2.14.0" "torchvision==0.29.0" --index-url $TorchIndex

Write-Host "Installing the project in editable mode"
uv pip install --python $py -e ".[mltf]"

& $py -c "import torch, torchvision; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('torchvision', torchvision.__version__)"
