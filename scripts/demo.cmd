@echo off
rem 双击本文件即可运行 scripts\demo.ps1
chcp 65001 >nul
setlocal
set "SCRIPT=%~dp0demo.ps1"
where pwsh >nul 2>nul
if %errorlevel%==0 (
    pwsh -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%" %*
) else (
    powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%" %*
)
endlocal
