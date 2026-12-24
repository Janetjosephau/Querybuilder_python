# Guidewire AI Query Studio Launch Script (Python FastAPI Edition)
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Starting Guidewire AI Query Studio (Python FastAPI)" -ForegroundColor Green
Write-Host "  NPI / PII Dynamic Data Masking: Active" -ForegroundColor Green
Write-Host "  Local Ollama Text-to-SQL: Active (127.0.0.1:11434)" -ForegroundColor Green
Write-Host "  Product Lines: Residential & Commercial" -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Cyan

# 1. Check & Auto-Install Backend Python Dependencies
Write-Host "[Setup] Checking Python backend dependencies..." -ForegroundColor Yellow
$env:PYTHONIOENCODING = "utf-8"
python -m pip install -r "$PSScriptRoot\backend\requirements.txt" --quiet

# 2. Check & Auto-Install Frontend Dependencies
if (-not (Test-Path "$PSScriptRoot\client\node_modules")) {
    Write-Host "[Setup] Installing frontend dependencies (first-time setup)..." -ForegroundColor Yellow
    Push-Location "$PSScriptRoot\client"
    npm install
    Pop-Location
}

# 3. Start Python Backend API on port 5000 in separate window
Write-Host "Starting Python FastAPI Backend on port 5000..." -ForegroundColor Yellow
Start-Process -FilePath "python" -ArgumentList "main.py" -WorkingDirectory "$PSScriptRoot\backend"

Start-Sleep -Seconds 3

# 4. Start frontend dev server
Write-Host "Starting Frontend Vite Dev Server on port 3000..." -ForegroundColor Yellow
Start-Process "http://localhost:3000"
Set-Location "$PSScriptRoot\client"
npm run dev
