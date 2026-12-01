@echo off
cd /d "%~dp0.." || exit /b 1
set "PYTHONIOENCODING=utf-8"
set "PYTHON=C:\Users\cao70\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
if not exist "out" mkdir "out"
echo [%date% %time%] monitor start >> "out\monitor.log"
"%PYTHON%" -m scripts.monitor >> "out\monitor.log" 2>> "out\monitor.err"
set "MONITOR_EXIT=%ERRORLEVEL%"
echo [%date% %time%] monitor exit code %MONITOR_EXIT% >> "out\monitor.log"
exit /b %MONITOR_EXIT%
