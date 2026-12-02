<#
.SYNOPSIS
  Official Hugging Face Hub CLI (`hf`) Release Publisher for JINXAI RF-AI COMPUTE SYSTEM.
.DESCRIPTION
  Creates (or updates) the official Hugging Face Hub model repository using the modern `hf` CLI
  and uploads the verified Model Card, architecture docs, and (optionally) proprietary GGUF/SafeTensors weights.
.EXAMPLE
  # Publish official Model Card + docs (public):
  .\deploy\huggingface\publish_hf_release.ps1 -RepoId "YOUR_HF_USER/JINXAI-RF-AI-Compute-System"

  # Also upload the Pure FP32 0.5B GGUF artifact (add -Private for exclusive/gated weights):
  .\deploy\huggingface\publish_hf_release.ps1 -RepoId "YOUR_HF_USER/JINXAI-RF-AI-Compute-System" -IncludeFp32
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$RepoId,
    [switch]$Private,
    [switch]$IncludeFp32,
    [switch]$IncludeAllWeights
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)

Write-Host "=== JINXAI RF-AI COMPUTE SYSTEM · Official Hugging Face CLI Release ===" -ForegroundColor Cyan
hf auth whoami
if ($LASTEXITCODE -ne 0) {
    Write-Host "Not authenticated with Hugging Face Hub. Run: hf auth login" -ForegroundColor Yellow
    exit 1
}

$visFlag = if ($Private) { "--private" } else { "--public" }
Write-Host "Ensuring HF repo exists: $RepoId ($visFlag)..." -ForegroundColor Green
hf repos create $RepoId --type model $visFlag --exist-ok

Write-Host "Uploading official Model Card (README.md)..." -ForegroundColor Green
hf upload $RepoId "$PSScriptRoot\README.md" "README.md" --commit-message "Release JINXAI RF-AI COMPUTE SYSTEM v4.4.0 Model Card"

if ($IncludeFp32) {
    $fp32 = Join-Path $Root "jinxai_data\proprietary_models\JINXAI-RF-AI-Compute-System-OmniRF-0.5B-FP32.gguf"
    if (Test-Path $fp32) {
        Write-Host "Uploading Pure IEEE-754 FP32 0.5B GGUF (1.89 GB)..." -ForegroundColor Cyan
        hf upload $RepoId $fp32 "JINXAI-RF-AI-Compute-System-OmniRF-0.5B-FP32.gguf" --commit-message "Upload Pure IEEE-754 FP32 0.5B GGUF"
    }
}

if ($IncludeAllWeights) {
    $modelsDir = Join-Path $Root "jinxai_data\proprietary_models"
    Write-Host "Uploading all GGUF & SafeTensors artifacts via resumable upload-large-folder..." -ForegroundColor Cyan
    hf upload-large-folder $RepoId $modelsDir --repo-type model --include "*.gguf" --include "*.safetensors"
}

Write-Host "DONE! Official release live at: https://huggingface.co/$RepoId" -ForegroundColor Green
