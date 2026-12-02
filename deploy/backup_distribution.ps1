<#
.SYNOPSIS
  Creates a clean, distribution-ready, secret-scrubbed backup package + SHA-256 manifest
  for JINXAI RF-AI COMPUTE SYSTEM.
#>
param(
    [string]$Version = "v4.5.0",
    [string]$OutRoot = "E:\BACKUPS"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$BundleName = "JINXAI-RF-AI-COMPUTE-SYSTEM-$Version-DIST"
$StageDir = Join-Path $OutRoot "$BundleName-$Stamp"
$ZipPath = Join-Path $OutRoot "$BundleName-$Stamp.zip"

New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

# 1. Copy clean distribution source tree (exclude .git, __pycache__, jinxai_data secrets, binaries, outputs)
$includeFiles = @(
    "jinxai_server.py", "sd_rf_pipeline.py", "jinxai_tui.py",
    "launch_jinxai_tui.bat", "README.md", "MODEL_ROADMAP_28.md",
    "requirements.txt", ".gitignore"
)
foreach ($f in $includeFiles) {
    $src = Join-Path $RepoRoot $f
    if (Test-Path $src) { Copy-Item $src (Join-Path $StageDir $f) -Force }
}

$includeDirs = @("jinxai_core", "static", "shaders", "deploy")
foreach ($d in $includeDirs) {
    $src = Join-Path $RepoRoot $d
    if (Test-Path $src) {
        $dst = Join-Path $StageDir $d
        Copy-Item $src $dst -Recurse -Force
        # Scrub any local compiled executables or caches from distribution bundle
        Get-ChildItem $dst -Recurse -Include "__pycache__","*.pyc","caddy.exe" -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# 2. Generate SHA-256 manifest of every distribution file
$manifest = @()
Get-ChildItem $StageDir -Recurse -File | ForEach-Object {
    $rel = $_.FullName.Substring($StageDir.Length + 1).Replace("\", "/")
    $hash = (Get-FileHash $_.FullName -Algorithm SHA256).Hash
    $manifest += [PSCustomObject]@{ path = $rel; bytes = $_.Length; sha256 = $hash }
}
$manifest | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $StageDir "MANIFEST_SHA256.json") -Encoding UTF8

# 3. Catalog local proprietary models & SQLite DBs (metadata inventory only — zero secrets/weights copied into ZIP)
$vaultDir = Join-Path $RepoRoot "jinxai_data\proprietary_models"
$vaultInv = @()
if (Test-Path $vaultDir) {
    Get-ChildItem $vaultDir -File | Where-Object { $_.Extension -in ".gguf", ".safetensors" } | ForEach-Object {
        $vaultInv += [PSCustomObject]@{
            file = $_.Name
            size_mb = [Math]::Round($_.Length / 1MB, 2)
            last_write = $_.LastWriteTimeUtc.ToString("o")
        }
    }
}
$vaultInv | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $StageDir "LOCAL_VAULT_INVENTORY.json") -Encoding UTF8

# 4. Compress into distribution-ready ZIP archive
Compress-Archive -Path "$StageDir\*" -DestinationPath $ZipPath -Force

$zipSizeMb = [Math]::Round((Get-Item $ZipPath).Length / 1MB, 2)
Write-Host "DIST_BACKUP_DIR=$StageDir"
Write-Host "DIST_BACKUP_ZIP=$ZipPath"
Write-Host "DIST_FILES=$($manifest.Count) VAULT_MODELS=$($vaultInv.Count) ZIP_MB=$zipSizeMb"
