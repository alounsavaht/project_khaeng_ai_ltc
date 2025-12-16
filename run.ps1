# PowerShell script ສຳລັບເປີດໃຊ້ລະບົບ LTC AI Copilot

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  LTC AI Copilot - Auto Start Script" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# ກວດສອບວ່າມີ Virtual Environment ບໍ່
if (Test-Path ".\myvenv\Scripts\Activate.ps1") {
    Write-Host "[1/4] ກຳລັງເປີດໃຊ້ Virtual Environment..." -ForegroundColor Yellow
    & .\myvenv\Scripts\Activate.ps1
    Write-Host "      ✓ Virtual Environment ພ້ອມແລ້ວ" -ForegroundColor Green
} else {
    Write-Host "      ✗ ບໍ່ພົບ Virtual Environment!" -ForegroundColor Red
    Write-Host "      ກະລຸນາສ້າງ Virtual Environment ກ່ອນ:" -ForegroundColor Yellow
    Write-Host "      python -m venv myvenv" -ForegroundColor White
    exit
}

Write-Host ""
Write-Host "[2/4] ກຳລັງກວດສອບ Dependencies..." -ForegroundColor Yellow

# ກວດສອບວ່າມີ requirements.txt ບໍ່
if (Test-Path ".\requirements.txt") {
    $choice = Read-Host "      ຕ້ອງການຕິດຕັ້ງ/ອັບເດດ dependencies? (y/n)"
    if ($choice -eq "y") {
        pip install -r requirements.txt
        Write-Host "      ✓ Dependencies ພ້ອມແລ້ວ" -ForegroundColor Green
    }
} else {
    Write-Host "      ⚠️  ບໍ່ພົບ requirements.txt" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "[3/4] ກຳລັງເປີດ API Backend (Port 8000)..." -ForegroundColor Yellow

# ເປີດ API Backend ໃນ Terminal ໃໝ່
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$PWD'; .\myvenv\Scripts\Activate.ps1; python api.py"

Write-Host "      ✓ API Backend ກຳລັງ Start..." -ForegroundColor Green
Write-Host "      → http://localhost:8000" -ForegroundColor Cyan
Write-Host "      → http://localhost:8000/docs (API Documentation)" -ForegroundColor Cyan

# ລໍຖ້າ 3 ວິນາທີ ເພື່ອໃຫ້ API ພ້ອມ
Write-Host ""
Write-Host "      ກຳລັງລໍຖ້າ API ເປີດໃຊ້ງານ..." -ForegroundColor Yellow
Start-Sleep -Seconds 3

Write-Host ""
Write-Host "[4/4] ກຳລັງເປີດ Streamlit Web App (Port 8501)..." -ForegroundColor Yellow

# ເປີດ Streamlit ໃນ Terminal ໃໝ່
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$PWD'; .\myvenv\Scripts\Activate.ps1; streamlit run app.py"

Write-Host "      ✓ Streamlit Web App ກຳລັງ Start..." -ForegroundColor Green
Write-Host "      → http://localhost:8501" -ForegroundColor Cyan

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  ລະບົບພ້ອມໃຊ້ງານແລ້ວ!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "📌 ຂໍ້ມູນການໃຊ້ງານ:" -ForegroundColor White
Write-Host "   • Web App:  http://localhost:8501" -ForegroundColor Cyan
Write-Host "   • API:      http://localhost:8000" -ForegroundColor Cyan
Write-Host "   • API Docs: http://localhost:8000/docs" -ForegroundColor Cyan
Write-Host ""
Write-Host "💡 ຄຳແນະນຳ:" -ForegroundColor White
Write-Host "   • ເປີດ Browser ໄປທີ່ http://localhost:8501" -ForegroundColor Yellow
Write-Host "   • ໃຊ້ Ctrl+C ເພື່ອປິດລະບົບ (ໃນແຕ່ລະ Terminal)" -ForegroundColor Yellow
Write-Host ""
Write-Host "ກົດ Enter ເພື່ອປິດໜ້າຕ່າງນີ້..." -ForegroundColor Gray
Read-Host
