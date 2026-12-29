@echo off
REM GeoViewer Qt launcher v4 - ASCII only (avoids cmd chcp/UTF-8 parsing bug)
REM Resolution order: local .venv -> system Python on PATH

cd /d "%~dp0"
set "PYTHONUTF8=1"
set "LOG=%~dp0geoviewer_qt_run.log"
set "QT_QPA_PLATFORM_PLUGIN_PATH="

set "PY=%~dp0.venv\Scripts\python.exe"
if exist "%PY%" (
    set "QT_QPA_PLATFORM_PLUGIN_PATH=%~dp0.venv\Lib\site-packages\PySide6\plugins"
) else (
    set "PY=python"
)

"%PY%" --version >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python not found in .venv or PATH.
    echo Setup: python -m venv .venv
    echo         .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

echo ============================================== > "%LOG%"
echo GeoViewer Qt launcher v4 >> "%LOG%"
echo Python: %PY% >> "%LOG%"
echo %DATE% %TIME% >> "%LOG%"
"%PY%" --version >> "%LOG%" 2>&1
"%PY%" -c "import PySide6; print('PySide6', PySide6.__version__)" >> "%LOG%" 2>&1
echo ---------- run app_qt.py ---------- >> "%LOG%"

echo Starting GeoViewer (Qt desktop)...
"%PY%" -u app_qt.py >> "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"

echo ---------------------------------------------- >> "%LOG%"
echo exit code: %RC% >> "%LOG%"

if "%RC%"=="0" (
    echo Finished normally. Full log: %LOG%
) else (
    echo [FAILED] exit code: %RC%
    echo Check dependencies: .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo Opening log in Notepad - please check the traceback.
    start "" notepad "%LOG%"
)
pause
