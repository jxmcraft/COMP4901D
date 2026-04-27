@echo off
setlocal

REM Usage:
REM   record_30s.cmd [name]
REM Examples:
REM   record_30s.cmd
REM   record_30s.cmd clap_test

set "ROOT_DIR=%~dp0"
set "PROJECT_DIR=%ROOT_DIR%audio-anomaly-detection"
set "PY_EXE=%ROOT_DIR%.venv\Scripts\python.exe"

set "REC_TYPE=anomalous"
set "REC_NAME=%~1"
if "%REC_NAME%"=="" set "REC_NAME=record_30s"

if not exist "%PROJECT_DIR%" (
  echo [ERROR] Project folder not found: %PROJECT_DIR%
  exit /b 1
)

if not exist "%PY_EXE%" (
  echo [ERROR] Python venv not found: %PY_EXE%
  echo Create it first with: python -m venv .venv
  exit /b 1
)

echo [INFO] Clearing existing anomaly recordings...
set "OUT_DIR=%PROJECT_DIR%\data\%REC_TYPE%"
if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"
if exist "%OUT_DIR%\*.wav" del /q "%OUT_DIR%\*.wav"

echo [INFO] Recording 30 seconds

pushd "%PROJECT_DIR%"
"%PY_EXE%" src\record_data.py --duration 30 --type %REC_TYPE% --name %REC_NAME%
if errorlevel 1 (
  echo [ERROR] Recording failed.
  popd
  exit /b 1
)

popd
echo [DONE] Recording complete.
exit /b 0
