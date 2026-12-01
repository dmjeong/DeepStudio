@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if exist paths.bat call paths.bat
if defined OPENVINO_ROOT (
  call "%OPENVINO_ROOT%\setupvars.bat" || exit /b 1
)
if not exist dino_seg.exe (
  echo Run build.bat or place the prebuilt dino_seg.exe and its DLLs here.
  exit /b 1
)
dino_seg.exe
exit /b %errorlevel%
