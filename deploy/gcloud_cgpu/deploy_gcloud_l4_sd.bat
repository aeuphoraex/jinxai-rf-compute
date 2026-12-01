@echo off
title JINXAI RF COMPUTE — Deploy Official Stable Diffusion L4 cGPU on Google Cloud Run
echo =========================================================================
echo   JINXAI RF COMPUTE — Official Google Cloud Run NVIDIA L4 SD Worker
echo   GPU  : NVIDIA L4 (24 GB GDDR6, Ada Lovelace SM_89 FP16/BF16 Tensor Cores)
echo   Fits : SD 1.5, SDXL-Turbo, FLUX.1-schnell FP8, AND Stable Video Diffusion!
echo   Cost : Scale-to-zero (~$0.67/hr active, $0.00/hr idle)
echo =========================================================================
where gcloud >nul 2>&1 || (
    echo [ERROR] gcloud CLI not found in PATH.
    pause
    exit /b 1
)

for /f "delims=" %%p in ('gcloud config get-value project 2^>nul') do set "GCP_PROJECT=%%p"
if "%GCP_PROJECT%"=="" (
    echo [ACTION] No active GCP project set. Launching gcloud auth login...
    call gcloud auth login
    set /p GCP_PROJECT="Enter your Google Cloud Project ID: "
    call gcloud config set project %GCP_PROJECT%
)

set "REGION=us-central1"
set "SERVICE=jinxai-sd-l4"
set "IMAGE=gcr.io/%GCP_PROJECT%/%SERVICE%:latest"

echo Enabling Cloud Run, Cloud Build, and Artifact Registry APIs...
call gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

echo Building CUDA SM_89 sd-server image via Cloud Build...
call gcloud builds submit "%~dp0" --tag %IMAGE% --file "%~dp0Dockerfile.cloudrun-l4-sd"

echo Deploying %SERVICE% to Google Cloud Run with NVIDIA L4 24GB GPU...
call gcloud run deploy %SERVICE% ^
  --image %IMAGE% ^
  --region %REGION% ^
  --gpu 1 ^
  --gpu-type nvidia-l4 ^
  --cpu 4 ^
  --memory 16Gi ^
  --max-instances 2 ^
  --no-cpu-throttling ^
  --timeout 300 ^
  --allow-unauthenticated

echo.
echo Paste the Service URL above into:
echo   JINXAI WebUI -^> ADVANCED -^> NEURAL -^> Custom Cloud Run / cGPU SD URL
echo Then set Accel to "GCloud/cGPU First" and click SAVE ^& PROBE!
pause
