$ErrorActionPreference = 'Stop'
$psql = 'C:\Program Files\PostgreSQL\15\bin\psql.exe'
$root = Split-Path -Parent $PSScriptRoot
$db = 'wanliu_pm25_v2_test'
if (!(Test-Path $psql)) { throw 'Ajusta la ruta de psql en el script.' }
$line = Get-Content (Join-Path $root '.env') | Where-Object { $_ -match '^BEIJING_DB_NAME=' }
if ($line -ne "BEIJING_DB_NAME=$db") { throw 'El .env no apunta a la base de pruebas V2.' }
if ((Read-Host "Deten la API primero. Para eliminar todos los registros de $db escribe BORRAR") -cne 'BORRAR') { return }
& $psql -U beijing_app -d $db -v ON_ERROR_STOP=1 -f (Join-Path $root 'database\reset_data.sql')
if ($LASTEXITCODE -ne 0) { throw 'No se pudo vaciar la base.' }
& $psql -U beijing_app -d $db -c 'SELECT current_database(), (SELECT count(*) FROM observations) AS observaciones, (SELECT count(*) FROM models) AS modelos;'
