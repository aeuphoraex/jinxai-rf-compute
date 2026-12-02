<#
.SYNOPSIS
  1-Command Google Cloud Run Scale-to-Zero ($0 Idle) Deployer for JINXAI RF-AI COMPUTE SYSTEM.
#>
param(
    [string]$ProjectId = "cgpu-501618",
    [string]$Region = "us-central1",
    [string]$ServiceName = "jinxai-rf-ai-compute-system"
)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Push-Location $RepoRoot
try {
    gcloud run deploy $ServiceName `
      --source . `
      --project $ProjectId `
      --region $Region `
      --allow-unauthenticated `
      --port 7860 `
      --memory 2Gi `
      --cpu 2 `
      --min-instances 0 `
      --max-instances 5 `
      --set-env-vars "JINXAI_ACCEL_MODE=gcloud_cgpu_first,JINXAI_GEMINI_MODEL=gemini-flash-lite-latest"
} finally {
    Pop-Location
}
