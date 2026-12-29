@echo off
REM GeoViewer Qt launcher v3 - ASCII only (avoids cmd chcp/UTF-8 parsing bug)

cd /d "%~dp0"

set "QT_QPA_PLATFORM_PLUGIN_PATH=%~dp0.venv\Lib\site-packages\PySide6\plugins"
set "PYTHONUTF8=1"
set "LOG=%~dp0geoviewer_qt_run.log"
set "PY=%~dp0.venv\Scripts\python.exe"

if not exist "%PY%" (
    echo [ERROR] Python not found: %PY%
    pause
    exit /b 1
)

echo ============================================== > "%LOG%"
echo GeoViewer Qt launcher v3 >> "%LOG%"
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
    echo Opening log in Notepad - please send the content to the developer.
    start "" notepad "%LOG%"
)
pause
