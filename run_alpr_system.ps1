Set-Location -Path $PSScriptRoot

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "   KHOI DONG HE THONG NHAN DIEN BIEN SO XE (ALPR / ANPR SYSTEM)     " -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host ""

function Test-TcpPort {
    param([string]$HostName = "127.0.0.1", [int]$Port, [int]$TimeoutMs = 500)
    try {
        $client = New-Object System.Net.Sockets.TcpClient
        $iar = $client.BeginConnect($HostName, $Port, $null, $null)
        $connected = $iar.AsyncWaitHandle.WaitOne($TimeoutMs, $false)
        if ($connected -and $client.Connected) {
            $client.EndConnect($iar)
            $client.Close()
            return $true
        }
        $client.Close()
        return $false
    } catch {
        return $false
    }
}

# 1. Xac dinh duong dan Python (venv -> .venv -> python he thong)
$pythonExe = $null
foreach ($candidate in @(
    (Join-Path $PSScriptRoot "venv\Scripts\python.exe"),
    (Join-Path $PSScriptRoot ".venv\Scripts\python.exe")
)) {
    if (Test-Path $candidate) {
        $pythonExe = "`"$candidate`""
        break
    }
}
if (-not $pythonExe) {
    if (Get-Command python -ErrorAction SilentlyContinue) {
        $pythonExe = "python"
    } else {
        Write-Host "[CANH BAO] Khong tim thay môi trường ảo venv hoac python trong PATH!" -ForegroundColor Red
        $pythonExe = "python"
    }
}

# Kiem tra dotnet SDK va npm truoc khi mo cua so
if (-not (Get-Command dotnet -ErrorAction SilentlyContinue)) {
    Write-Host "[LOI] May chua cai .NET 10 SDK (khong tim thay lenh 'dotnet' trong PATH)!" -ForegroundColor Red
    Write-Host "      -> Backend API (cong 5049) se khong the khoi dong cho toi khi cai .NET 10 SDK." -ForegroundColor Yellow
}
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    Write-Host "[LOI] May chua cai Node.js / npm (khong tim thay lenh 'npm' trong PATH)!" -ForegroundColor Red
}

Write-Host "[1/3] Khoi chay Python AI Service (Port 5000)..." -ForegroundColor Yellow
Start-Process cmd -ArgumentList "/k cd /d `"$PSScriptRoot`" && set SMARTPARKING_API_URL=http://127.0.0.1:5049 && $pythonExe app\app.py"

Start-Sleep -Seconds 2

Write-Host "[2/3] Khoi chay .NET Backend API (Port 5049)..." -ForegroundColor Yellow
Start-Process cmd -ArgumentList "/k cd /d `"$PSScriptRoot`" && dotnet run --project Backend\src\Smartparking.Api --launch-profile http"

Write-Host "      Dang cho .NET Backend khoi dong tai 127.0.0.1:5049 (toi da 30 giay)..." -ForegroundColor DarkGray
$backendReady = $false
for ($i = 0; $i -lt 30; $i++) {
    if (Test-TcpPort -HostName "127.0.0.1" -Port 5049) {
        $backendReady = $true
        break
    }
    Start-Sleep -Seconds 1
}

if ($backendReady) {
    Write-Host "      -> .NET Backend da san sang tai http://127.0.0.1:5049!" -ForegroundColor Green
} else {
    Write-Host "      [CANH BAO] Chua thay cong 5049 phan hoi sau 30 giay. Hay kiem tra cua so CMD cua .NET Backend!" -ForegroundColor Yellow
}

Write-Host "[3/3] Khoi chay React Frontend (Port 5173)..." -ForegroundColor Yellow
Start-Process cmd -ArgumentList "/k cd /d `"$PSScriptRoot\frontend`" && set BACKEND_PROXY_TARGET=http://127.0.0.1:5049 && set PYTHON_PROXY_TARGET=http://127.0.0.1:5000 && npm run dev"

Write-Host ""
Write-Host "======================================================================" -ForegroundColor Green
Write-Host " He thong ALPR dang chay:" -ForegroundColor Green
Write-Host " - Giao dien Web:   http://localhost:5173" -ForegroundColor White
Write-Host " - Backend Swagger: http://127.0.0.1:5049/swagger" -ForegroundColor White
Write-Host " - Python AI API:   http://127.0.0.1:5000" -ForegroundColor White
Write-Host "======================================================================" -ForegroundColor Green
