# Stops any running lmh-runner (and its llama-server children) and starts the task again.
Stop-ScheduledTask -TaskName lmh-runner -ErrorAction SilentlyContinue
Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -match "lmh-runner" -or ($_.Name -eq "llama-server.exe" -and $_.CommandLine -match "--port 181")
} | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 1
Start-ScheduledTask -TaskName lmh-runner
Write-Host "lmh-runner restarted"
