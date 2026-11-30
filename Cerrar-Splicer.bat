@echo off
rem Cierra Splicer (la WebUI que abre Splicer.bat / webui.bat) y lo que tenga en marcha.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\cerrar_splicer.ps1"
rem Pausa de 3 s para leer el mensaje al abrirlo con doble clic (timeout falla en terminales como bash/mintty).
ping -n 4 127.0.0.1 >nul
