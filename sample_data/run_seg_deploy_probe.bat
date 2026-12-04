@echo off
setlocal DisableDelayedExpansion

rem Set the paths for your inspection PC. Use the same Python as the Export app.
set "DVS_PROBE_PYTHON=python"
set "DVS_PROBE_PACKAGE=D:\inspection\model.dvsenc"
set "DVS_PROBE_KEY=D:\inspection\model.key"
set "DVS_PROBE_IMAGE=D:\inspection\roi.png"
rem Optional. Set this only to add the prebuilt C++ example to the comparison.
set "DVS_PROBE_CPP="

set "DVS_PROBE_SCRIPT=%~dp0..\tools\seg_deploy_probe.py"
for %%F in ("%DVS_PROBE_SCRIPT%" "%DVS_PROBE_PACKAGE%" "%DVS_PROBE_KEY%" "%DVS_PROBE_IMAGE%") do (
    if not exist "%%~F" (
        echo Missing file "%%~F"
        pause
        exit /b 1
    )
)

if defined DVS_PROBE_CPP (
    if not exist "%DVS_PROBE_CPP%" (
        echo Missing C++ example "%DVS_PROBE_CPP%"
        pause
        exit /b 1
    )
    "%DVS_PROBE_PYTHON%" "%DVS_PROBE_SCRIPT%" ^
        --package "%DVS_PROBE_PACKAGE%" ^
        --key "%DVS_PROBE_KEY%" ^
        --image "%DVS_PROBE_IMAGE%" ^
        --cpp-exe "%DVS_PROBE_CPP%"
) else (
    "%DVS_PROBE_PYTHON%" "%DVS_PROBE_SCRIPT%" ^
        --package "%DVS_PROBE_PACKAGE%" ^
        --key "%DVS_PROBE_KEY%" ^
        --image "%DVS_PROBE_IMAGE%"
)
set "DVS_PROBE_RESULT=%ERRORLEVEL%"
pause
exit /b %DVS_PROBE_RESULT%
