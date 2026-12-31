@echo off
setlocal
set "ENGINE=%DEEPSTUDIO_PYTHON%"
if not defined ENGINE set "ENGINE=%~dp0..\..\runtime\python\python.exe"
if not exist "%ENGINE%" (
    echo Set DEEPSTUDIO_PYTHON to the full path of the approved Python executable.
    exit /b 1
)
"%ENGINE%" -I -B -X utf8 "%~dp0pack.py" %*
exit /b %errorlevel%
