# PowerShell script to run API Server
Write-Host "="*60 -ForegroundColor Cyan
Write-Host "Starting LTC AI Copilot API Server..." -ForegroundColor Green
Write-Host "="*60 -ForegroundColor Cyan

# Activate virtual environment
.\myvenv\Scripts\Activate.ps1

# Run API Server
python api_server.py
