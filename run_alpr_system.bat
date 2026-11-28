@echo off
setlocal
cd /d "%~dp0"

echo ======================================================================
echo    KHOI DONG HE THONG NHAN DIEN BIEN SO XE - ALPR SYSTEM
echo ======================================================================
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_alpr_system.ps1"
pause
