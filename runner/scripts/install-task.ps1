# Registers a per-user Scheduled Task that starts lmh-runner at logon (hidden)
# and restarts it if it crashes. Re-run to update. Remove with:
#   Unregister-ScheduledTask -TaskName lmh-runner -Confirm:$false
$ErrorActionPreference = "Stop"
$script = Resolve-Path (Join-Path $PSScriptRoot "start-runner.ps1")
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$script`""
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
    -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName "lmh-runner" -Action $action -Trigger $trigger -Settings $settings `
    -Description "Local Model Harness inference runner (llama.cpp manager)" -Force | Out-Null
Write-Host "Registered scheduled task 'lmh-runner'. Start now with: Start-ScheduledTask lmh-runner"
