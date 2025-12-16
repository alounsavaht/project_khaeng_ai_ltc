# PowerShell script to run Streamlit App
Write-Host "="*60 -ForegroundColor Cyan
Write-Host "Starting LTC AI Copilot Streamlit App..." -ForegroundColor Green
Write-Host "="*60 -ForegroundColor Cyan

# Activate virtual environment
.\myvenv\Scripts\Activate.ps1

# Run Streamlit
streamlit run app_chatgpt_style.py
