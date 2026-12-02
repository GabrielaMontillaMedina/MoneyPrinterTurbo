# Si Splicer de ESTE proyecto ya está abierto, escribe su dirección (http://127.0.0.1:PUERTO).
# Splicer.bat lo usa para abrir la pestaña del que ya funciona en vez de arrancar otra copia
# en el puerto siguiente (dos copias se reparten internet y procesador).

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

$abiertos = $all | Where-Object {
    $_.CommandLine -and
    $_.CommandLine -match 'streamlit' -and
    $_.CommandLine -match 'webui[\\/]+Main\.py' -and
    $_.CommandLine -match '--server\.port=(\d+)' -and
    (Test-Proyecto $_)
}

foreach ($p in $abiertos) {
    if ($p.CommandLine -notmatch '--server\.port=(\d+)') { continue }
    $puerto = [int]$Matches[1]
    # Solo vale si de verdad está escuchando (no un proceso a medio cerrar).
    if (Get-NetTCPConnection -State Listen -LocalPort $puerto -ErrorAction SilentlyContinue) {
        Write-Output ("http://127.0.0.1:{0}" -f $puerto)
        exit 0
    }
}
exit 1
