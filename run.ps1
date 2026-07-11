$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$module = "src.localsense.web_server"

Get-CimInstance Win32_Process -Filter "name = 'python.exe'" |
    Where-Object {
        $_.CommandLine -like "*$module*" -or
        ($_.CommandLine -like "*web_face.py*" -and $_.CommandLine -like "*$root*")
    } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force }

Push-Location $root
try {
    & (Join-Path $root ".venv\Scripts\python.exe") -m $module
}
finally {
    Pop-Location
}
