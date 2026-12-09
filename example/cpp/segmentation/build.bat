@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if exist paths.bat call paths.bat
if not exist "%OPENVINO_ROOT%\runtime\include\openvino\c\openvino.h" (
  echo Copy paths.example.bat to paths.bat and set OPENVINO_ROOT to the extracted Intel SDK.
  exit /b 1
)
rem A separate build directory keeps the old SDK example cache out of this build.
rem CMake chooses the locally installed Visual Studio. VS2017 15.9 supports C++17.
cmake -S . -B build-header -A x64 "-DOPENVINO_ROOT=%OPENVINO_ROOT%" || exit /b 1
cmake --build build-header --config Release --target seg_infer || exit /b 1
copy /Y "build-header\Release\seg_infer.exe" "." >nul || exit /b 1
echo Built seg_infer.exe. Run run.bat.
