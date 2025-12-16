# PowerShell script to start both API Server and Streamlit
Write-Host "="*60 -ForegroundColor Cyan
Write-Host "Starting LTC AI Copilot - Full System" -ForegroundColor Green
Write-Host "="*60 -ForegroundColor Cyan

# Activate virtual environment
.\myvenv\Scripts\Activate.ps1

# Start API Server in background
Write-Host ""
Write-Host "Step 1: Starting API Server..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$PWD'; .\myvenv\Scripts\Activate.ps1; python api_server.py"

# Wait for API to start
Write-Host "Waiting for API Server to start..." -ForegroundColor Yellow
Start-Sleep -Seconds 5

# Start Streamlit
Write-Host ""
Write-Host "Step 2: Starting Streamlit App..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$PWD'; .\myvenv\Scripts\Activate.ps1; streamlit run app_chatgpt_style.py"

Write-Host ""
Write-Host "="*60 -ForegroundColor Cyan
Write-Host "System Started Successfully!" -ForegroundColor Green
Write-Host "="*60 -ForegroundColor Cyan
Write-Host ""
Write-Host "API Server: http://localhost:8000" -ForegroundColor Cyan
Write-Host "API Docs: http://localhost:8000/docs" -ForegroundColor Cyan
Write-Host "Streamlit App: http://localhost:8501" -ForegroundColor Cyan
Write-Host ""
Write-Host "Press Ctrl+C in each window to stop the servers" -ForegroundColor Yellow
