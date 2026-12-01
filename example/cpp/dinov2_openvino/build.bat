@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist paths.bat (
  echo Copy paths.example.bat to paths.bat and enter your three SDK locations.
  exit /b 1
)
call paths.bat || exit /b 1
if not exist "%OPENVINO_ROOT%\setupvars.bat" (
  echo Check OPENVINO_ROOT in paths.bat. setupvars.bat was not found.
  exit /b 1
)
call "%OPENVINO_ROOT%\setupvars.bat" || exit /b 1
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 "-DOpenVINO_DIR=%OPENVINO_ROOT%\runtime\cmake" "-DONNXRUNTIME_ROOT=%ONNXRUNTIME_ROOT%" "-DOpenCV_DIR=%OpenCV_DIR%" || exit /b 1
cmake --build build --config Release --target dino_seg --parallel || exit /b 1
copy /Y "build\sdk\Release\*.dll" "." >nul || exit /b 1
copy /Y "build\sdk\Release\vision_runtime.lib" "." >nul || exit /b 1
copy /Y "build\sdk\Release\dino_seg.exe" "." >nul || exit /b 1
echo Built dino_seg.exe and vision_runtime.lib beside this file. Run run.bat.
