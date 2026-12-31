@echo off
setlocal
set "PYTHONHOME="
set "PYTHONPATH="
set "APP_PYTHON=%~dp0runtime\python\python.exe"
if not exist "%APP_PYTHON%" (
    echo Run this tool from the installed DeepStudio folder.
    if "%~1"=="" pause
    exit /b 1
)
if "%~1"=="" (
    echo IT preparation - internet access required. Offline workstations do not need to run this tool.
    "%SystemRoot%\System32\choice.exe" /C YN /M "Download 3.47 GB from download.pytorch.org and verify the GPU pack"
    if errorlevel 2 exit /b 1
    if not errorlevel 1 exit /b 1
)
"%APP_PYTHON%" -I -B -X utf8 "%~dp0wpf_runtime.py" prepare %*
set "RESULT=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %RESULT%
