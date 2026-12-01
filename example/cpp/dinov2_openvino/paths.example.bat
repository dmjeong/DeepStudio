@echo off
rem Copy to paths.bat and edit the three Windows x64 SDK locations.
rem This folder contains setupvars.bat.
set "OPENVINO_ROOT=C:\sdk\openvino"
rem This folder contains include\onnxruntime_cxx_api.h and lib\onnxruntime.lib.
set "ONNXRUNTIME_ROOT=C:\sdk\onnxruntime-win-x64-1.29.0"
rem This folder contains OpenCVConfig.cmake (OpenCV Windows archive).
set "OpenCV_DIR=C:\sdk\opencv\build"
