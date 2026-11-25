@echo off
REM dtbacktest 监控启动器（计划任务调用）
cd /d "D:\交易\doubel-top"
set PYTHONIOENCODING=utf-8
set PYTHONPATH=D:\交易\doubel-top
set PYTHON=C:\Users\cao70\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe

if not exist "out" mkdir "out"
echo [%date% %time%] monitor start >> "out\monitor.log"
"%PYTHON%" scripts\monitor.py >> "out\monitor.log" 2>> "out\monitor.err"
echo [%date% %time%] monitor exit code %ERRORLEVEL% >> "out\monitor.log"
