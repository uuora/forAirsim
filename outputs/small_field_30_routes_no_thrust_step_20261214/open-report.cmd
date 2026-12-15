@echo off
setlocal
set "TOPPQUAD_REPORT=%~dp0index.html"
if not exist "%TOPPQUAD_REPORT%" (
    echo index.html is missing. Keep this launcher next to the report.
    pause
    exit /b 1
)

set "TOPPQUAD_EDGE=%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
if exist "%TOPPQUAD_EDGE%" (
    start "" "%TOPPQUAD_EDGE%" "%TOPPQUAD_REPORT%"
) else (
    start "" "%TOPPQUAD_REPORT%"
)
