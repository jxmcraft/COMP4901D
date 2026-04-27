@echo off
setlocal enabledelayedexpansion

REM Usage:
REM   retrain_from_scratch.cmd [duration_seconds] [recording_name]
REM Example:
REM   retrain_from_scratch.cmd 180 library_v3

set "ROOT_DIR=%~dp0"
set "PROJECT_DIR=%ROOT_DIR%audio-anomaly-detection"
set "PY_EXE=%ROOT_DIR%.venv\Scripts\python.exe"

if not exist "%PROJECT_DIR%" (
  echo [ERROR] Project folder not found: %PROJECT_DIR%
  exit /b 1
)

if not exist "%PY_EXE%" (
  echo [ERROR] Python venv not found: %PY_EXE%
  echo Create it first with:
  echo   python -m venv .venv
  exit /b 1
)

set "DURATION=%~1"
if "%DURATION%"=="" set "DURATION=120"

set "REC_NAME=%~2"
if "%REC_NAME%"=="" set "REC_NAME=baseline"

echo [INFO] Root: %ROOT_DIR%
echo [INFO] Project: %PROJECT_DIR%
echo [INFO] Python: %PY_EXE%
echo [INFO] Duration: %DURATION% seconds
echo [INFO] Recording name: %REC_NAME%

echo.
echo [1/4] Clearing old normal recordings and model...
if exist "%PROJECT_DIR%\data\normal\*.wav" del /q "%PROJECT_DIR%\data\normal\*.wav"
if exist "%PROJECT_DIR%\weights\autoencoder.pth" del /q "%PROJECT_DIR%\weights\autoencoder.pth"

echo [2/4] Recording new baseline audio...
pushd "%PROJECT_DIR%"
"%PY_EXE%" src\record_data.py --duration %DURATION% --type normal --name %REC_NAME%
if errorlevel 1 (
  echo [ERROR] Recording failed.
  popd
  exit /b 1
)

echo [3/4] Training model on new recording...
"%PY_EXE%" src\train.py
if errorlevel 1 (
  echo [ERROR] Training failed.
  popd
  exit /b 1
)

echo [4/4] Done.
echo.
echo Run live pipeline with:
echo   "%PY_EXE%" src\pipeline.py

popd
exit /b 0
