@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
set "check=import ensurepip, sys, sysconfig; sys.exit(sys.version_info[:2] != (3, 11) or sysconfig.get_platform() != 'win-amd64')"
set "launcher=py -3.11"
%launcher% -I -c "%check%" >nul 2>&1
if not errorlevel 1 goto setup
set "launcher=python"
%launcher% -I -c "%check%" >nul 2>&1
if not errorlevel 1 goto setup
echo [오류] Python 3.11 Windows x64 설치본이 필요합니다.
echo https://www.python.org/downloads/windows/
echo 설치할 때 pip와 Python Launcher 또는 Add Python to PATH를 선택하고 다시 실행하세요.
set "result=1"
goto finish

:setup
%launcher% -I -X utf8 -B "%~dp0scripts\setup_python.py" %*
set "result=%errorlevel%"
:finish
if not defined CI pause
exit /b %result%
