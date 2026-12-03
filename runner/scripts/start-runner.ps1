# Starts lmh-runner from the repo root using runner.toml next to it.
# Output is appended to logs\runner.log.
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $root
New-Item -ItemType Directory -Force -Path "$root\logs" | Out-Null
$env:PYTHONUNBUFFERED = "1"
# Redirect via cmd.exe: in Windows PowerShell 5.1 with ErrorActionPreference=Stop,
# the first stderr line from a native program (uvicorn logs to stderr) aborts the script.
cmd.exe /d /c "uv run --package lmh-runner lmh-runner --config `"$root\runner.toml`" >> `"$root\logs\runner.log`" 2>&1"
exit $LASTEXITCODE
