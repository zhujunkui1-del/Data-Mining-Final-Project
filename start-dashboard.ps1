$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Find-Python {
    $ErrorActionPreference = 'Continue'
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    $candidates = @()
    if ($launcher) {
        $candidates += & $launcher.Source -3.12 -c 'import sys; print(sys.executable)' 2>$null
    }
    $candidates += "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
    $candidates += "$env:ProgramFiles\Python312\python.exe"
    $candidates += (Get-Command python.exe -All -ErrorAction SilentlyContinue).Source
    foreach ($candidate in $candidates) {
        if (!$candidate -or $candidate -like '*\Microsoft\WindowsApps\*' -or
            !(Test-Path -LiteralPath $candidate -PathType Leaf)) { continue }
        "import struct,sys,venv; assert sys.version_info[:2] == (3,12) and struct.calcsize('P')==8" |
            & $candidate -I - 2>$null
        if ($LASTEXITCODE -eq 0) { return $candidate }
    }
}

function Test-Dependencies {
    $ErrorActionPreference = 'Continue'
    $probe = @'
from importlib.metadata import version
from pathlib import Path
import struct, sys
from pip._vendor.packaging.requirements import Requirement
import numpy, pandas, sklearn, joblib, matplotlib, seaborn, plotly, streamlit

assert sys.version_info[:2] == (3, 12) and struct.calcsize("P") == 8
for line in Path("requirements.txt").read_text(encoding="utf-8-sig").splitlines():
    line = line.split("#", 1)[0].strip()
    if line:
        req = Requirement(line)
        if req.marker is None or req.marker.evaluate():
            assert req.specifier.contains(version(req.name)), line
assert hasattr(streamlit, "navigation") and hasattr(streamlit, "Page")
'@
    if (!(Test-Path -LiteralPath $venvPython -PathType Leaf)) { return $false }
    $probe | & $venvPython -I - 2>$null | Out-Host
    return ($LASTEXITCODE -eq 0)
}

function Test-VenvPython {
    $ErrorActionPreference = 'Continue'
    if (!(Test-Path -LiteralPath $venvPython -PathType Leaf)) { return $false }
    "import struct,sys,pip; assert sys.version_info[:2] == (3,12) and struct.calcsize('P')==8" |
        & $venvPython -I - 2>$null | Out-Host
    return ($LASTEXITCODE -eq 0)
}

function Install-Dependencies {
    & $venvPython -I -m pip --disable-pip-version-check install --only-binary=:all: -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Check the pip output above and your network connection.' }
}

$server = $null
try {
    foreach ($file in @('src/dashboard/app.py', 'requirements.txt',
            'data/processed/cleaning_report.json', 'data/processed/user_features.csv',
            'models/recommended_user_segmenter.joblib')) {
        if (!(Test-Path -LiteralPath $file -PathType Leaf)) {
            throw "Missing project file: $file. Extract or clone the complete dashboard branch."
        }
    }
    $venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (!(Test-Dependencies)) {
        if (Test-VenvPython) {
            Write-Host 'Checking and filling missing dependencies...'
            Install-Dependencies
        }
        if (!(Test-Dependencies)) {
            $python = Find-Python
            if (!$python) {
                if (!(Get-Command winget.exe -ErrorAction SilentlyContinue)) {
                    throw 'WinGet is unavailable. Install 64-bit Python 3.12 from python.org, then run this launcher again.'
                }
                Write-Host 'Installing Python 3.12 for the current user...'
                winget.exe install --id Python.Python.3.12 --exact --source winget --scope user --architecture x64 --silent --accept-source-agreements --accept-package-agreements
                $python = Find-Python
                if (!$python) { throw 'Python 3.12 installation could not be detected. See the WinGet output above.' }
            }
            if (Test-Path -LiteralPath '.venv') {
                $backup = '.venv.bak-' + [Guid]::NewGuid().ToString('N')
                Rename-Item -LiteralPath '.venv' -NewName $backup
                Write-Host "Previous environment moved to $backup"
            }
            & $python -I -m venv .venv
            if ($LASTEXITCODE -ne 0) { throw 'Could not create .venv.' }
            Install-Dependencies
            if (!(Test-Dependencies)) { throw 'Dependency imports still fail in the new environment.' }
        }
    }

    $listener = New-Object System.Net.Sockets.TcpListener -ArgumentList ([System.Net.IPAddress]::Loopback), 0
    try {
        $listener.Start()
        $port = $listener.LocalEndpoint.Port
    } finally {
        $listener.Stop()
    }
    $url = "http://127.0.0.1:$port"
    $server = Start-Process -FilePath $venvPython -NoNewWindow -PassThru -ArgumentList @(
        '-m', 'streamlit', 'run', 'src/dashboard/app.py', '--server.address=127.0.0.1',
        "--server.port=$port", '--server.headless=true', '--browser.gatherUsageStats=false'
    )
    $deadline = [DateTime]::UtcNow.AddSeconds(60)
    do {
        if ($server.HasExited) { throw 'Streamlit exited. See the console output above.' }
        try {
            $health = Invoke-WebRequest -Uri "$url/_stcore/health" -UseBasicParsing -TimeoutSec 2
        } catch {
            $health = $null
            Start-Sleep -Milliseconds 500
        }
    } until ($health.StatusCode -eq 200 -or [DateTime]::UtcNow -ge $deadline)
    if ($health.StatusCode -ne 200) { throw 'Streamlit did not become ready within 60 seconds.' }
    Write-Host "Dashboard ready at $url. Press Ctrl+C to stop."
    Start-Process -FilePath $url
    while (!$server.WaitForExit(500)) {}
    exit $server.ExitCode
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
} finally {
    if ($server -and !$server.HasExited) { Stop-Process -Id $server.Id }
}
