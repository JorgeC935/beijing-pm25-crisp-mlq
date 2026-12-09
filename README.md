# Wanliu Air Forecast V2 — PM2.5 a +6 horas

Prototipo académico de regresión supervisada para la estación Wanliu (Beijing). FastAPI, PostgreSQL, scikit-learn y cliente HTML/CSS/JS. Las mediciones manuales se aceptan como observaciones declaradas por el usuario; el sistema no verifica su origen físico. Los datos ficticios de una demostración no constituyen mediciones auténticas. No se conecta a sensores reales ni constituye un sistema de alertas.

## 1. Instalación (Windows PowerShell)

Requisitos: Python compatible con `requirements_api.txt` (el proyecto anterior usó 3.13), PostgreSQL 15, rol `beijing_app`. Si ya tienes el entorno virtual del proyecto anterior, reutilízalo.

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements_api.txt
python -m pytest -q
```

Si `.venv` ya existe, no necesitas recrearla. Crea una base nueva (solo una vez):

```powershell
$psql = 'C:\Program Files\PostgreSQL\15\bin\psql.exe'
& $psql -U postgres -d postgres -v ON_ERROR_STOP=1 -c "CREATE DATABASE wanliu_pm25_v2_test OWNER beijing_app;"
& $psql -U beijing_app -d wanliu_pm25_v2_test -v ON_ERROR_STOP=1 -f database/schema.sql
& $psql -U beijing_app -d wanliu_pm25_v2_test -c '\dt'
```

Si la base ya existe, omite CREATE DATABASE; el esquema debe ser V2. No uses `migrate_to_6h.sql` (es de la versión anterior). No ejecutes sobre las bases anteriores. Copia `.env.example` a `.env` SOLO si no tienes `.env`; si ya existe edítalo. Configuración:

```dotenv
BEIJING_DB_HOST=127.0.0.1
BEIJING_DB_PORT=5432
BEIJING_DB_NAME=wanliu_pm25_v2_test
BEIJING_DB_USER=beijing_app
BEIJING_DB_PASSWORD=TU_CONTRASEÑA_DEL_ROL
```

No publiques `.env`. Antes de arrancar la API limpia posibles variables antiguas de la terminal:

```powershell
Get-ChildItem Env:BEIJING_DB_* | Remove-Item
python -m uvicorn src.api:app --reload --port 8000 --env-file .env
```

En otra PowerShell, desde la raíz:

```powershell
.\.venv\Scripts\Activate.ps1
python -m http.server 5500 --directory frontend
```

UI: http://127.0.0.1:5500/ · Swagger: http://127.0.0.1:8000/docs · estado: http://127.0.0.1:8000/state.

## 2. Carga y demostración

Los CSV incluidos en el ZIP están en `data/raw/`. Git ignora esta carpeta. Para regenerarlos desde el original UCI:

```powershell
python scripts/split_dataset.py "RUTA_AL_CSV_ORIGINAL"
```

1. Datos > cargar `Wanliu_01_Inicial.csv` (21.038 horas). 3.732 filas contienen faltantes; no son necesariamente inválidas. Elegir revisión automática o manual. Resolver todas las pendientes.
2. Entrenamiento > Entrenar modelo inicial. Revisar Métricas: algoritmo, hiperparámetros, características, imputación, tabla de configuraciones y referencia.
3. Datos > cargar `Wanliu_02_Ampliacion.csv` (10.520 horas). Revisar incidencias y comprobar el total acumulado 31.558.
4. Cargar `Wanliu_04_Prueba_Duplicados_Invalidos.csv` (5 filas: dos duplicadas exactas, dos inválidas de fecha/estación y un conflicto de PM2.5). La resolución automática descarta las inválidas no reparables y conserva la medición existente cuando hay contradicción. Para mostrar la revisión manual, seleccionar el conflicto y conservar el existente. No aceptar el PM2.5 alterado (9999) como dato auténtico. El total no debe aumentar.
5. Reentrenar. Consultar la comparación de candidato, activo y persistencia. La promoción es condicional.
6. Cargar `Wanliu_03_Ampliacion.csv` (3.506 horas), resolver faltantes. Total 35.064. Reentrenar.
7. Pronóstico: registrar siete observaciones manuales consecutivas. La primera genera una predicción para seis horas después; la séptima completa automáticamente su resultado real en Historial. En Detalle se puede confirmar el resultado observado o corregir el PM2.5 de la observación objetivo existente. El pronóstico y su entrada original no cambian. No se crea una segunda copia del valor ni se inventan observaciones futuras. Volver a reentrenar: revisar ejemplos con mediciones manuales y la nueva versión.

## 3. Reglas de importación y revisión

`observations` contiene las mediciones aceptadas. `import_issues` conserva únicamente incidencias con sus datos originales y decisiones. Se validan estación, fecha, valores numéricos finitos, contaminantes no negativos, presión positiva y dirección del viento. Los valores nulos permitidos permanecen nulos. Duplicados exactos se descartan y cuentan. Misma hora con valores distintos es conflicto; se permite conservar el existente o reemplazarlo explícitamente. Autoresolver normaliza formatos, conserva nulos, convierte valores de medición inválidos en nulos si la fila es recuperable (sin inventar mediciones), descarta fechas/estaciones inválidas y conserva valores existentes ante contradicciones. Si los datos solo completan faltantes no contradictorios de un registro no simulado, los puede completar. No se entrenan incidencias pendientes. La revisión se pagina de 10 en 10. Las categorías del resumen describen la detección original; insertadas/actualizadas/descartadas describen su resolución.

## 4. Código y justificación

- `data_import.py`: `read_rows`, `validate_row`, `classify_row`. Normaliza y clasifica cada fila.
- `data_quality.py`: `upload_csv`, `resolve_issue`, `upload_summary`. Inserta o revisa las filas, mantiene conteos y trazabilidad.
- `database.py`: conexión, consultas, artefactos y registro de ejecuciones.
- `preprocessing.py`: `build_features`, `prepare_supervised`, `prediction_features`. Reconstruye el eje horario con huecos como nulos; los rezagos son 1/2/3/6/12/24 horas reales. Rolling de 6/12/24 horas con media y desviación, 8 componentes cíclicos de calendario; 12 mediciones actuales. El objetivo es PM2.5 observado a t+6; los objetivos y PM2.5 de origen desconocidos no se inventan. El eje horario impide tratar seis filas como seis horas si faltan registros.
- `model_selection.py`: rejillas cartesianas explícitas: Ridge 2, Random Forest 8, HistGradientBoosting 16 configuraciones (26 en total), con 32 características y mediana. Para el ganador se comparan grupos acumulativos y los top 12/18/24 según importancia por permutación. El ranking de cada fold se calcula en una partición interna cronológica del ajuste, con separación de etiquetas, tres permutaciones y hasta 1.000 ejemplos de evaluación interna. Se vuelve a calcular con el conjunto de ajuste para determinar las columnas definitivas. Se prueban después media y, para HGB, manejo nativo. No se cruzan exhaustivamente todos los modelos, grupos e imputaciones. Dos bloques temporales; hasta 6.000 ejemplos de ajuste por fold de búsqueda. La referencia histórica no interviene en la selección de columnas. El ranking describe el ganador de la rejilla con 32 características y mediana, no causalidad ni necesariamente el modelo final. Variables correlacionadas pueden repartirse la importancia. Los resultados de V2 anteriores en `docs/resultados_prueba_local.json` no corresponden a esta nueva búsqueda; volver a entrenar para obtener resultados vigentes.
- `train_model.py`: `split_initial`, `split_data`, `train`, `evaluate`. Relee y reprocesa todas las observaciones aceptadas desde PostgreSQL en cada ejecución. Se conserva una referencia inicial congelada, aproximadamente del último 15% del primer histórico (excluye últimas 30 horas), con separación de 24 h alrededor de la referencia para que no entre en las ventanas de ajuste. Se excluyen los objetivos que cruzan límites temporales. Las versiones se comparan sobre la misma referencia y persistencia; candidato se activa solo si mejora MAE frente a ambos y no empeora RMSE frente al activo. La referencia reutilizada NO es una nueva prueba prospectiva independiente. Se registran las configuraciones exploradas, métricas y ejemplos procesados por ejecución.
- `prediction.py`: `forecast`. Utiliza el pipeline y las columnas seleccionadas, pronostica a +6 h. `api.py`: endpoints, coordinación, almacenamiento del modelo y registro de predicciones. `prediction_history` es una vista PostgreSQL que expone IA y PM2.5 real por coincidencia exacta de hora; mientras no exista el dato, es NULL. La confirmación humana marca el historial y una corrección actualiza la observación cruda existente; las métricas de ejecuciones previas conservan su referencia congelada. El entrenamiento usa las mediciones crudas aceptadas; no se copia el pronóstico de IA como etiqueta.

### CRISP-ML(Q)
Comprensión del negocio y datos: pronóstico a +6 h y dataset Wanliu. Ingeniería de datos: validación, importación, nulos, características. Ingeniería del modelo: selección de algoritmos e hiperparámetros. Evaluación: MAE/RMSE/R², persistencia, controles temporales. Despliegue: API/Swagger/UI/PostgreSQL. Monitoreo y mantenimiento: historial, cargas sucesivas y reentrenamiento versionado. Q: asegurar calidad de datos y evaluación en cada fase.

## 5. Vaciar para otra demostración

Detén Uvicorn con Ctrl+C. No borres la base anterior. El script comprueba que `.env` apunte a la base de pruebas y exige escribir BORRAR. No borra los artefactos joblib; sin registros de modelos no se cargan automáticamente. Puedes conservarlos o eliminar manualmente solo `models/wanliu_v2` si no los necesitas.

```powershell
Set-ExecutionPolicy -Scope Process RemoteSigned
.\scripts\reset_demo.ps1
```

## 6. Pruebas y documentación

`python -m pytest -q` ejecuta pruebas unitarias. La prueba PostgreSQL opcional necesita `.env` de V2 y una base vacía; usa una transacción que revierte los cambios al terminar:

```powershell
$env:WANLIU_TEST_DB='1'
python -m pytest -q tests/test_postgres_optional.py
Remove-Item Env:WANLIU_TEST_DB
```

`docs/diagrama_bd.png` muestra nueve tablas y la vista. `docs/resultados_prueba_local.json` contiene resultados de experimentos con las tres cargas en memoria (no prueba PostgreSQL). Los notebooks anteriores se conservan como investigación histórica de V1; el entrenamiento operativo de V2 está en los scripts. Exportar Swagger con la API iniciada:

```powershell
Invoke-WebRequest http://127.0.0.1:8000/openapi.json -OutFile swagger.json
```

Dataset UCI: https://archive.ics.uci.edu/dataset/501/beijingmultisiteairqualitydata (DOI 10.24432/C5RK5G). Los CSV de prueba no son nuevas mediciones reales, sino particiones del histórico y una muestra alterada intencionalmente.


### Procedencia y licencia de los CSV

Chen, S. (2017). *Beijing Multi-Site Air Quality* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5RK5G. Licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). El original corresponde únicamente a Wanliu. Los CSV 01, 02 y 03 son divisiones cronológicas del original; el CSV 04 contiene copias y modificaciones intencionales para probar validaciones y no constituye nuevas mediciones ambientales.

### Monitoreo de pronósticos registrados

`GET /metrics` añade `observed_performance` por versión: cantidad de predicciones, resultados conocidos y confirmados, MAE, RMSE y sesgo medio (IA menos real). Las predicciones sin resultado real no participan en los errores. Se calculan con las observaciones actualmente aceptadas, no reemplazan las métricas históricas ni intervienen automáticamente en el criterio de promoción. Los datos ficticios introducidos como mediciones no constituyen evidencia de desempeño ambiental real.
