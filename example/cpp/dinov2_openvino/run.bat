@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if exist paths.bat call paths.bat
if defined OPENVINO_ROOT (
  call "%OPENVINO_ROOT%\setupvars.bat" || exit /b 1
  set "DVS_OPENVINO_BIN=%OPENVINO_ROOT%\runtime\bin\intel64\Release"
)
if not exist dino_seg.exe (
  echo Run build.bat first.
  exit /b 1
)
dino_seg.exe
exit /b %errorlevel%
