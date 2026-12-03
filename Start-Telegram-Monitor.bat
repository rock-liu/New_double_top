@echo off
setlocal
powershell.exe -NoProfile -Command ^
  "try { $ErrorActionPreference='Stop'; $name='dtbacktest-monitor'; $task=Get-ScheduledTask -TaskName $name; if ($task.State -eq 'Disabled') { Enable-ScheduledTask -InputObject $task | Out-Null }; if ($task.State -ne 'Running') { Start-ScheduledTask -TaskName $name; Start-Sleep -Seconds 3 }; $state=(Get-ScheduledTask -TaskName $name).State; if ($state -ne 'Running') { throw ('Task state: '+$state) }; Write-Host 'V3.4 monitor is running.' } catch { Write-Host $_.Exception.Message; exit 1 }"
if errorlevel 1 (
  echo The monitor task could not be confirmed. Check Task Scheduler and the logs below.
)
echo Scan log: "%~dp0out\monitor.log"
echo Error log: "%~dp0out\monitor.err"
pause
