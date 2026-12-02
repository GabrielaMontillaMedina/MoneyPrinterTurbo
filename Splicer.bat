@echo off
rem Abre Splicer en el navegador (usa el lanzador completo webui.bat).
rem Si ya hay un Splicer abierto, abre su pestaña en vez de arrancar una segunda copia.
set "SPLICER_URL="
for /f "usebackq delims=" %%U in (`powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\splicer_abierto.ps1"`) do set "SPLICER_URL=%%U"
if defined SPLICER_URL (
    echo ***** Splicer ya estaba abierto: %SPLICER_URL% *****
    start "" "%SPLICER_URL%"
    ping -n 3 127.0.0.1 >nul
    exit /b 0
)
call "%~dp0webui.bat" %*
