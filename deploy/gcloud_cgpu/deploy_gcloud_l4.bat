@echo off
title JINXAI RF COMPUTE — Official Google Cloud Run L4 cGPU Deploy
echo =========================================================================
echo   JINXAI RF COMPUTE — Official Google Cloud Run NVIDIA L4 GPU Deploy
echo   Scale-to-zero L4 GPU (~$0.67/hr active, $0/hr idle)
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
set "SERVICE=jinxai-cgpu-l4"

echo Enabling required Google Cloud APIs (Run, Artifact Registry, Cloud Build, Vertex AI)...
call gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com aiplatform.googleapis.com

echo Building and deploying JINXAI L4 cGPU service to Google Cloud Run (%REGION%)...
call gcloud run deploy %SERVICE% ^
  --source "%~dp0" ^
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
echo Copy the Service URL above into JINXAI WebUI -> ADVANCED -> NEURAL -> GCloud/cGPU LLM URL!
pause
