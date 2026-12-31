@echo off
setlocal
set "PYTHONHOME="
set "PYTHONPATH="
set "APP_PYTHON=%~dp0runtime\python\python.exe"
if not exist "%APP_PYTHON%" (
    echo Missing DeepStudio runtime. Repair the installation first.
    if "%~1"=="" pause
    exit /b 1
)
"%APP_PYTHON%" -I -B -X utf8 "%~dp0wpf_acceptance.py" %*
set "RESULT=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %RESULT%
