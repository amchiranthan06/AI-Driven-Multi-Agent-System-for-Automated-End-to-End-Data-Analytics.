@echo off
setlocal

set "ROOT=%~dp0"
set "OLLAMA_EXE=%USERPROFILE%\AppData\Local\Programs\Ollama\ollama.exe"

rem Use the project Ollama port; override it with OLLAMA_PORT if needed.
if not defined OLLAMA_PORT set "OLLAMA_PORT=11435"
set "OLLAMA_HOST=127.0.0.1:%OLLAMA_PORT%"
set "MAS_OLLAMA_BASE_URL=http://127.0.0.1:%OLLAMA_PORT%"
if not defined MAS_OLLAMA_MODELS_DIR if exist "%ROOT%backend\.env" (
  for /f "usebackq tokens=1,* delims==" %%A in ("%ROOT%backend\.env") do (
    if /I "%%A"=="MAS_OLLAMA_MODELS_DIR" set "MAS_OLLAMA_MODELS_DIR=%%B"
  )
)
if defined MAS_OLLAMA_MODELS_DIR set "OLLAMA_MODELS=%MAS_OLLAMA_MODELS_DIR%"
rem Avoid pruning when the configured model directory is read-only to this account.
if not defined OLLAMA_NOPRUNE set "OLLAMA_NOPRUNE=true"

set "BACKEND_URL=http://127.0.0.1:8000"
set "FRONTEND_URL=http://localhost:5173"
set "PYTHON_EXE=%ROOT%backend\.venv\Scripts\python.exe"

title MAS Analytics - Launcher
echo ==========================================
echo   MAS Analytics - One-Tap Launcher
echo ==========================================
echo.

rem Prerequisite checks
if not exist "%PYTHON_EXE%" (
  echo [ERROR] Python environment not found:
  echo   %PYTHON_EXE%
  echo.
  echo Run these commands first:
  echo   cd backend
  echo   python -m venv .venv
  echo   .venv\Scripts\pip install -r requirements.txt
  pause
  exit /b 1
)

if not exist "%ROOT%frontend\node_modules" (
  echo [ERROR] frontend\node_modules is missing.
  echo Run:  cd frontend ^&^& npm install
  pause
  exit /b 1
)

where.exe npm.cmd >nul 2>&1
if errorlevel 1 (
  echo [ERROR] npm not found. Install Node.js and reopen this launcher.
  pause
  exit /b 1
)

rem 1. Ollama
echo [1/3] Checking Ollama on port %OLLAMA_PORT%...
call :wait_for_url "http://%OLLAMA_HOST%/api/tags" 2
if not errorlevel 1 (
  echo        Ollama already running.
  goto backend
)

if not exist "%OLLAMA_EXE%" (
  echo [ERROR] Ollama not running and executable not found:
  echo   %OLLAMA_EXE%
  echo.
  echo Start Ollama manually or install from https://ollama.com
  pause
  exit /b 1
)
if defined MAS_OLLAMA_MODELS_DIR if not exist "%MAS_OLLAMA_MODELS_DIR%" (
  echo [ERROR] Configured Ollama model directory was not found:
  echo   %MAS_OLLAMA_MODELS_DIR%
  pause
  exit /b 1
)

echo        Starting Ollama...
set "OLLAMA_HOST=%OLLAMA_HOST%"
start "MAS Ollama" /D "%ROOT%" "%OLLAMA_EXE%" serve
call :wait_for_url "http://%OLLAMA_HOST%/api/tags" 45
if errorlevel 1 (
  echo [ERROR] Ollama did not become ready on port %OLLAMA_PORT%.
  echo Check the MAS Ollama window for errors.
  pause
  exit /b 1
)
echo        Ollama ready.

rem 2. FastAPI backend
:backend
echo [2/3] Checking FastAPI backend...
call :wait_for_url "%BACKEND_URL%/health" 2
if not errorlevel 1 (
  echo        Backend already running.
  goto frontend
)

echo        Starting FastAPI backend...
start "MAS Backend" /D "%ROOT%backend" cmd.exe /k ""%PYTHON_EXE%" -m uvicorn app.main:app --host 127.0.0.1 --port 8000"
call :wait_for_url "%BACKEND_URL%/health" 45
if errorlevel 1 (
  echo [ERROR] FastAPI did not become ready on port 8000.
  echo Check the MAS Backend window for errors.
  pause
  exit /b 1
)
echo        Backend ready.

rem 3. React frontend
:frontend
echo [3/3] Checking React frontend...
call :wait_for_url "%FRONTEND_URL%/" 2
if not errorlevel 1 (
  echo        Frontend already running.
  goto ready
)

echo        Starting React frontend...
start "MAS Frontend" /D "%ROOT%frontend" cmd.exe /k "npm.cmd run dev -- --host 0.0.0.0 --port 5173 --strictPort"
call :wait_for_url "%FRONTEND_URL%/" 45
if errorlevel 1 (
  echo [ERROR] Vite did not become ready on port 5173.
  echo Check the MAS Frontend window for errors.
  pause
  exit /b 1
)
echo        Frontend ready.

rem All services are ready
:ready
echo.
echo ==========================================
echo   All services are running
echo ==========================================
echo   Frontend : %FRONTEND_URL%
echo   Backend  : %BACKEND_URL%
echo   Ollama   : http://%OLLAMA_HOST%
echo ==========================================
echo.

if /I "%MAS_OPEN_BROWSER%"=="0" goto launcher_done
echo Opening dashboard in browser...
start "" "%FRONTEND_URL%/"

:launcher_done
echo.
pause
exit /b 0

rem Helper: poll a URL until it responds or times out
:wait_for_url
set "CHECK_URL=%~1"
set "WAIT_SECONDS=%~2"
for /L %%I in (1,1,%WAIT_SECONDS%) do (
  curl.exe --silent --fail --connect-timeout 1 --max-time 1 "%CHECK_URL%" >nul 2>&1
  if not errorlevel 1 exit /b 0
  timeout /t 1 /nobreak >nul
)
exit /b 1
