$ErrorActionPreference = 'Stop'
$localPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$repoPython = Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'
$appPath = Join-Path $PSScriptRoot 'app.py'

if (Test-Path -LiteralPath $localPython) {
    & $localPython $appPath
} elseif (Test-Path -LiteralPath $repoPython) {
    & $repoPython $appPath
} else {
    & python $appPath
}
