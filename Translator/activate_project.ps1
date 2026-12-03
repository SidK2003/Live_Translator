
# Project directory
$projectRoot = $PSScriptRoot

# Model storage
$modelCache = Join-Path $projectRoot "model_cache"

# Configure Hugging Face
$env:HF_HOME = $modelCache
$env:HF_HUB_CACHE = Join-Path $modelCache "hub"
$env:HF_ASSETS_CACHE = Join-Path $modelCache "assets"
$env:HF_XET_CACHE = Join-Path $modelCache "xet"

# Configure PyTorch model downloads
$env:TORCH_HOME = Join-Path $projectRoot "torch_cache"

# Configure pip downloads
$env:PIP_CACHE_DIR = Join-Path $projectRoot "pip_cache"

# Configure temporary files
$tempPath = Join-Path $projectRoot "temp"
$env:TEMP = $tempPath
$env:TMP = $tempPath

# Create directories automatically
$folders = @(
    $env:HF_HUB_CACHE,
    $env:HF_ASSETS_CACHE,
    $env:HF_XET_CACHE,
    $env:TORCH_HOME,
    $env:PIP_CACHE_DIR,
    $env:TEMP
)

foreach ($folder in $folders) {
    New-Item -ItemType Directory -Force -Path $folder | Out-Null
}

# Activate existing virtual environment (one folder above)
$venvActivate = Join-Path `
(Split-Path $projectRoot -Parent) `
    ".venv\Scripts\Activate.ps1"

if (-not (Test-Path $venvActivate)) {
    throw "Virtual environment not found: $venvActivate"
}

. $venvActivate

Write-Host ""
Write-Host "===================================="
Write-Host " LIVE TRANSLATOR ENVIRONMENT READY"
Write-Host "===================================="
Write-Host "Python environment: $env:VIRTUAL_ENV"
Write-Host "Model cache: $env:HF_HOME"
Write-Host "Pip cache: $env:PIP_CACHE_DIR"
Write-Host "Temporary files: $env:TEMP"
Write-Host "===================================="

$env:USE_HUB_KERNELS = "0"