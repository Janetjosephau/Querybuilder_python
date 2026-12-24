@echo off
setlocal enabledelayedexpansion
title Guidewire AI Query Studio Launcher (Python FastAPI)

echo ==========================================================
echo   Starting Guidewire AI Query Studio (Python FastAPI)
echo   NPI / PII Dynamic Data Masking: Active
echo   Local Ollama Text-to-SQL: Active (127.0.0.1:11434)
echo ==========================================================

:: 1. Verify Python Installation & Backend Dependencies
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not found in PATH. Please ensure Python is installed and added to PATH.
    pause
    exit /b 1
)
echo [Setup] Checking Python backend dependencies...
python -m pip install -r "%~dp0backend\requirements.txt" --quiet
if errorlevel 1 (
    echo [WARNING] Could not auto-install some Python packages. Continuing startup...
)

:: 2. Verify or Install Frontend Dependencies
if not exist "%~dp0client\node_modules" (
    echo [Setup] First-time run detected: Installing frontend dependencies...
    cd /d "%~dp0client"
    call npm install
    if errorlevel 1 (
        echo [ERROR] Frontend npm install failed. Please ensure Node.js is installed.
        pause
        exit /b 1
    )
)

:: 3. Start Python FastAPI Backend on port 5000
echo Starting Python FastAPI Backend on port 5000...
start "Guidewire Studio - Python Backend (Port 5000)" cmd /k "cd /d "%~dp0backend" && set PYTHONIOENCODING=utf-8 && python main.py"

timeout /t 3 /nobreak >nul

:: 4. Start React Frontend Server on port 3000
echo Starting Frontend Server on port 3000...
start "Guidewire Studio - Frontend (Port 3000)" cmd /k "cd /d "%~dp0client" && npm run dev"

timeout /t 3 /nobreak >nul

:: 5. Open browser at http://localhost:3000
echo Opening browser at http://localhost:3000...
start http://localhost:3000

echo.
echo ==========================================================
echo   Studio launched successfully!
echo   Backend:  http://localhost:5000
echo   Docs:     http://localhost:5000/docs
echo   Frontend: http://localhost:3000
echo ==========================================================
echo Keep the backend and frontend terminal windows open while using the Studio.
timeout /t 5 >nul
