# Cierra Splicer (la WebUI de Streamlit que abre webui.bat / Splicer.bat).
# Solo toca los procesos de ESTE proyecto: busca "streamlit run ...webui\Main.py"
# lanzado con el Python del proyecto y cierra su árbol entero (ffmpeg, TTS, etc.).

$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path

$all = Get-CimInstance Win32_Process
$byId = @{}
foreach ($p in $all) { $byId[[int]$p.ProcessId] = $p }

function Test-Proyecto($p) {
    if ($p.ExecutablePath -and $p.ExecutablePath.StartsWith($root, [StringComparison]::OrdinalIgnoreCase)) { return $true }
    if ($p.CommandLine -and $p.CommandLine.IndexOf($root, [StringComparison]::OrdinalIgnoreCase) -ge 0) { return $true }
    # El python.exe de .venv en Windows es un lanzador: el intérprete real es su hijo.
    $padre = $byId[[int]$p.ParentProcessId]
    if ($padre -and $padre.ExecutablePath -and $padre.ExecutablePath.StartsWith($root, [StringComparison]::OrdinalIgnoreCase)) { return $true }
    return $false
}

$objetivos = $all | Where-Object {
    $_.CommandLine -and
    $_.CommandLine -match 'streamlit' -and
    $_.CommandLine -match 'webui[\\/]+Main\.py' -and
    (Test-Proyecto $_)
}

if (-not $objetivos) {
    Write-Host 'Splicer no estaba abierto.'
    exit 0
}

$ids = @($objetivos | ForEach-Object { [int]$_.ProcessId })
# Solo las raíces: los hijos caen con /T al cerrar a su padre.
$raices = $objetivos | Where-Object { $ids -notcontains [int]$_.ParentProcessId }
foreach ($p in $raices) {
    Write-Host ("Cerrando Splicer (PID {0})..." -f $p.ProcessId)
    & taskkill.exe /PID $p.ProcessId /T /F 2>&1 | Out-Null
}

Start-Sleep -Milliseconds 500
$quedan = $objetivos | Where-Object { Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue }
if ($quedan) {
    Write-Host 'No se pudo cerrar todo. Prueba a ejecutar Cerrar-Splicer.bat como administrador.'
    exit 1
}
Write-Host 'Splicer cerrado.'
