@echo off
setlocal DisableDelayedExpansion

rem Set the paths for your inspection PC. Use the same Python as the Export app.
set "DVS_PROBE_PYTHON=python"
set "DVS_PROBE_PACKAGE=D:\inspection\model.dvsenc"
set "DVS_PROBE_KEY=D:\inspection\model.key"
set "DVS_PROBE_IMAGE=D:\inspection\roi.png"
set "DVS_PROBE_CPP=D:\kit\bin\seg_infer.exe"

set "DVS_PROBE_SCRIPT=%~dp0..\tools\seg_deploy_probe.py"
for %%F in ("%DVS_PROBE_SCRIPT%" "%DVS_PROBE_PACKAGE%" "%DVS_PROBE_KEY%" "%DVS_PROBE_IMAGE%" "%DVS_PROBE_CPP%") do (
    if not exist "%%~F" (
        echo Missing file "%%~F"
        pause
        exit /b 1
    )
)

"%DVS_PROBE_PYTHON%" "%DVS_PROBE_SCRIPT%" ^
    --package "%DVS_PROBE_PACKAGE%" ^
    --key "%DVS_PROBE_KEY%" ^
    --image "%DVS_PROBE_IMAGE%" ^
    --cpp-exe "%DVS_PROBE_CPP%"
set "DVS_PROBE_RESULT=%ERRORLEVEL%"
pause
exit /b %DVS_PROBE_RESULT%
