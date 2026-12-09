"use strict";

const $ = (id) => document.getElementById(id);
const API = () => `http://127.0.0.1:${$("port").value}`;

const fields = [
  ["pm25", "PM2.5 (µg/m³)", 75],
  ["pm10", "PM10 (µg/m³)", 100],
  ["so2", "SO₂ (µg/m³)", 10],
  ["no2", "NO₂ (µg/m³)", 35],
  ["co", "CO (µg/m³)", 600],
  ["o3", "O₃ (µg/m³)", 45],
  ["temp", "Temperatura (°C)", 8],
  ["pres", "Presión (hPa)", 1015],
  ["dewp", "Punto de rocío (°C)", -5],
  ["rain", "Lluvia (mm)", 0],
  ["wspm", "Viento (m/s)", 2],
  ["wd", "Dirección del viento", "NW"],
];

let state = null;
let busy = false;
let modelList = [];
let metricData = null;
let historyList = [];

const fmt = (value, digits = 2) => {
  if (value === null || value === undefined || value === "") return "—";
  return Number(value).toLocaleString("es-BO", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
};
const count = (value) => value === null || value === undefined
  ? "—"
  : Number(value).toLocaleString("es-BO");
const date = (value) => value
  ? String(value).slice(0, 16).replace("T", " ")
  : "—";

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(API() + path, options);
  } catch {
    throw new Error("No se pudo conectar con la API. Revisa Uvicorn y el puerto seleccionado.");
  }
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = payload.detail;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail ?? payload));
  }
  return payload;
}

let noticeTimer;
function notify(message, type = "") {
  const notice = $("notice");
  clearTimeout(noticeTimer);
  notice.hidden = !message;
  notice.textContent = message;
  notice.className = "notice" + (type ? ` ${type}` : " working");
  if (type === "ok") noticeTimer = setTimeout(() => { notice.hidden = true; }, 4500);
}

function switchTab(id) {
  document.querySelectorAll(".section").forEach((section) => {
    section.hidden = section.id !== id;
    section.classList.toggle("active", section.id === id);
  });
  document.querySelectorAll("[data-tab]").forEach((button) => {
    button.classList.toggle("active", button.dataset.tab === id);
  });
}

function controls() {
  const trained = Boolean(state?.trained);
  const total = Number(state?.observations ?? 0);
  const pending = Number(state?.pending_issues ?? 0);
  $("train-btn").disabled = busy || !state || total < 200 || pending > 0;
  $("obs-fields").disabled = busy || !trained;
  $("port").disabled = busy;
  $("historical-file").disabled = busy;
  $("upload-btn").disabled = busy || !$("historical-file").files.length;
  $("train-title").textContent = trained ? "Actualizar modelo" : "Entrenamiento inicial";
  $("initial-help").textContent = pending ? "Resuelve las incidencias de Datos." : total < 200 ? "Carga suficientes observaciones en Datos (mínimo 200 ejemplos válidos)." : "";
  $("train-btn").textContent = trained ? "Reentrenar modelo" : "Entrenar modelo";
}

function renderTable(bodyId, rows, emptyMessage, columnCount) {
  const body = $(bodyId);
  body.replaceChildren();
  if (!rows.length) {
    const tr = document.createElement("tr");
    const td = element("td", emptyMessage);
    td.colSpan = columnCount;
    tr.append(td);
    body.append(tr);
    return;
  }
  for (const row of rows) {
    const tr = document.createElement("tr");
    for (const value of row) {
      const td = document.createElement("td");
      if (value instanceof Node) td.append(value);
      else td.textContent = value === null || value === undefined ? "—" : String(value);
      tr.append(td);
    }
    body.append(tr);
  }
}

function updateState(nextState) {
  state = nextState;
  $("connection").textContent = "● Conectado · API + PostgreSQL";
  $("connection").classList.add("connected");
  $("historical-count").textContent = count(state.observations);
  $("manual-count").textContent = count(state.manual);
  $("active-version").textContent = state.version ?? "Sin entrenar";
  $("next-date").textContent = date(state.next_expected_observed_at);
  controls();
}

async function refreshState() {
  updateState(await request("/state"));
}

function clearMetrics() {
  metricData = null;
  $("metric-set").replaceChildren();
  $("metric-model").replaceChildren();
  for (const id of ["global-mae", "global-rmse", "global-r2"]) $(id).textContent = "—";
  $("metric-caption").textContent = "Entrena un modelo para consultar sus métricas.";
  $("metric-improvement").textContent = "";
  $("evaluation-details").replaceChildren();
  $("selection-details").replaceChildren();
  renderTable("metric-comparison", [], "Sin métricas disponibles.", 5);
}

async function refreshModels() {
  modelList = await request("/models");
  renderTable(
    "versions",
    modelList.map((model) => [
      model.version,
      model.kind === "initial" ? "Inicial" : "Reentrenamiento",
      model.is_active ? "Activo" : "Inactivo",
      count(model.observation_count),
      model.algorithm ?? "—",
    ]),
    "Sin modelos de seis horas registrados.",
    5,
  );

  const select = $("metric-model");
  const previous = select.value;
  select.replaceChildren();
  for (const model of modelList) {
    const option = element(
      "option",
      `${model.version}${model.is_active ? " · activo" : ""}`,
    );
    option.value = model.id;
    select.append(option);
  }
  const active = modelList.find((model) => model.is_active);
  select.value = active?.id ?? (modelList.some((model) => String(model.id) === previous) ? previous : "");
  if (select.value) await loadMetrics();
  else clearMetrics();
}

async function loadMetrics() {
  const modelId = $("metric-model").value;
  if (!modelId) {
    clearMetrics();
    return;
  }

  metricData = await request(`/metrics?model_id=${encodeURIComponent(modelId)}`);
  const sets = [...new Set(metricData.metrics.map((metric) => metric.evaluation_set))];
  const labels = {
    validation: "Validación histórica",
    test: "Prueba histórica",
    retrain_validation: metricData.split?.protocol === "v2_fixed_reference"
      ? "Referencia histórica común (retrospectiva)" : "Evaluación del reentrenamiento",
  };

  const select = $("metric-set");
  const previous = select.value;
  select.replaceChildren();
  for (const setName of sets) {
    const option = element("option", labels[setName] ?? setName);
    option.value = setName;
    select.append(option);
  }
  select.value = sets.includes(previous)
    ? previous
    : sets.includes("test")
      ? "test"
      : sets[0] ?? "";
  renderMetrics();
}

function imputationLabel(value) { return ({median:"Mediana",mean:"Media",native:"Nativa"})[value] ?? "—"; }

function renderMetrics() {
  if (!metricData) return;
  const evaluationSet = $("metric-set").value;
  const model = metricData.metrics.find(
    (metric) => metric.evaluation_set === evaluationSet && metric.scope === "global",
  );
  const baseline = metricData.baseline_metrics?.[evaluationSet];

  $("global-mae").textContent = fmt(model?.mae);
  $("global-rmse").textContent = fmt(model?.rmse);
  $("global-r2").textContent = fmt(model?.r2, 3);

  const caption = [
    "Evaluación histórica.",
    ...(metricData.split?.protocol === "v2_fixed_reference"
      ? ["Comparación retrospectiva; no es una prueba de rendimiento futuro."] : []),
    `${count(model?.sample_count)} ejemplos evaluados.`,
    `${metricData.feature_count} características.`,
    "Objetivo: PM2.5 a +6 h.",
  ];
  $("metric-caption").textContent = caption.join(" ");

  const rows = [];
  if (model) rows.push(["Modelo IA", fmt(model.mae), fmt(model.rmse), fmt(model.r2, 3), count(model.sample_count)]);
  if (baseline) rows.push(["Persistencia", fmt(baseline.mae), fmt(baseline.rmse), fmt(baseline.r2, 3), count(baseline.sample_count)]);

  const comparison = metricData.comparison;
  if (evaluationSet === "retrain_validation" && comparison?.incumbent) {
    rows.push([
      "Modelo anterior",
      fmt(comparison.incumbent.mae),
      fmt(comparison.incumbent.rmse),
      fmt(comparison.incumbent.r2, 3),
      count(comparison.incumbent.sample_count),
    ]);
  }
  renderTable("metric-comparison", rows, "Sin métricas disponibles.", 5);

  if (model && baseline && baseline.mae > 0) {
    const improvement = ((baseline.mae - model.mae) / baseline.mae) * 100;
    $("metric-improvement").textContent = improvement >= 0
      ? `El modelo reduce el MAE ${fmt(improvement, 2)}% frente a persistencia.`
      : `El MAE del modelo es ${fmt(Math.abs(improvement), 2)}% mayor que el de persistencia.`;
    $("metric-improvement").className = "comparison-note " + (improvement >= 0 ? "positive" : "caution");
  } else {
    $("metric-improvement").textContent = "";
  }

  const split = metricData.split ?? {};
  const detailItems = [
    ["Protocolo", split.protocol ?? "—"],
    ["Algoritmo seleccionado", metricData.model_name],
    ["Imputación numérica", split.imputation ?? "—"],
    ["Particiones de validación cruzada", count(split.cv_folds)],
    ["Máximo de filas de ajuste por fold de búsqueda", count(split.cv_max_fit_rows)],
    ["Ejemplos de CSV", count(split.csv_training_examples)],
    ["Ejemplos con mediciones manuales", count(split.manual_training_examples)],
    ["Inicio referencia", date(split.reference_start)],
    ["Fin referencia", date(split.reference_end)],
    ["Orígenes de entrenamiento", count(split.train_origins)],
    ["Ejemplos nuevos usados en el ajuste", count(split.new_training_examples)],
    ["Ejemplos de referencia común", count(split.test_examples)],

    ["Fin del período usado para ajustar", date(split.training_target_end)],
    ["Horizonte", "6 horas"],
  ];
  const details = $("evaluation-details");
  details.replaceChildren();
  for (const [label, value] of detailItems) {
    const item = element("div");
    item.append(element("small", label), element("strong", value));
    details.append(item);
  }
  const selection = $("selection-details");
  selection.replaceChildren();
  const observed=metricData.observed_performance;
  if(observed){
    const summary=element('div',undefined,'selected-config');
    summary.append(element('h3','Rendimiento de predicciones registradas'),element('p','Resultados observados de esta versión; incluye los aún no confirmados. Separado de la evaluación histórica.','help-text'));
    const grid=element('div',undefined,'detail-grid');
    for(const [label,value] of [['Pronósticos',count(observed.total)],['Con resultado real',count(observed.known)],['Confirmados',count(observed.confirmed)],['MAE (µg/m³)',fmt(observed.mae)],['RMSE (µg/m³)',fmt(observed.rmse)],['Sesgo IA − real (µg/m³)',fmt(observed.bias)]]){
      const item=element('div');item.append(element('small',label),element('strong',value));grid.append(item);
    }
    summary.append(grid);selection.append(summary);
  }
  selection.append(element('h3','Configuración seleccionada'));
  const config = element('div',undefined,'selected-config');
  config.append(element('strong',metricData.model_name),element('p',`${metricData.feature_count} características · ${imputationLabel(split.imputation)}`));
  const parameters = element('div',undefined,'detail-grid');
  for (const [key,value] of Object.entries(split.model_parameters ?? {})) {
    const item=element('div');item.append(element('small',key),element('strong',String(value)));parameters.append(item);
  }
  config.append(parameters);
  if(split.feature_method) config.append(element('p', `Selección: ${split.feature_method==='permutation'?'Importancia por permutación':'Grupos de características'}`,'help-text'));
  const groups=[['Mediciones actuales',/^(?!.*(?:_lag_|_mean_|_std_|_sin$|_cos$))/],['Rezagos',/_lag_/],['Estadísticas móviles',/_(mean|std)_/],['Calendario',/_(sin|cos)$/]];
  for (const [label,pattern] of groups) {
    const features=(metricData.feature_columns??[]).filter(f=>pattern.test(f));
    if(!features.length)continue;
    const section=element('div',undefined,'feature-group');section.append(element('h4',`${label} (${features.length})`));
    for (const name of features) section.append(element('span',name,'feature-chip'));
    config.append(section);
  }
  selection.append(config);
  if(split.feature_importance?.length){
    selection.append(element('h3','Importancia por permutación'),element('p','Incremento medio del MAE al desordenar cada variable (µg/m³). Calculado con el ganador de la rejilla, 32 variables y mediana, en un bloque interno del ajuste. No equivale a causalidad.','help-text'));
    const rank=element('table');const head=element('tr');
    for(const title of ['Variable','Incremento MAE','Desv. estándar','Seleccionada'])head.append(element('th',title));rank.append(head);
    for(const item of split.feature_importance){const tr=element('tr');for(const v of [item.feature,fmt(item.mean,3),fmt(item.std,3),(metricData.feature_columns??[]).includes(item.feature)?'Sí':'No'])tr.append(element('td',v));rank.append(tr);}
    const box=element('div',undefined,'table-scroll selection-table');box.append(rank);selection.append(box);
  }
  selection.append(element('h3','Configuraciones evaluadas'),element('p',`MAE promedio de dos bloques temporales. Menor es mejor. ${split.grid_trials?`${split.grid_trials} combinaciones de rejilla; después selección de variables e imputación.`:'Búsqueda por etapas.'}`,'help-text'));
  const table=element('table');const header=element('tr');
  for(const title of ['Algoritmo','Hiperparámetros','Variables / método','Imputación','Bloque 1','Bloque 2','MAE medio'])header.append(element('th',title));table.append(header);
  const trials=[...(split.selection_trials??[])].sort((a,b)=>a.mae-b.mae);
  trials.forEach((trial,i)=>{
    const tr=element('tr');if(i===0)tr.className='winning-trial';
    const algorithm=trial.algorithm+(i===0?' · seleccionado':'');
    for(const v of [algorithm,Object.entries(trial.parameters).map(([k,v])=>`${k}: ${v}`).join(' · '),`${trial.feature_columns.length}${trial.feature_method==='permutation'?' · Permutación':trial.feature_method==='groups'?' · Grupos':''}`,imputationLabel(trial.imputation),fmt(trial.fold_mae?.[0]),fmt(trial.fold_mae?.[1]),fmt(trial.mae)])tr.append(element('td',v));
    table.append(tr);
  });
  const wrap=element('div',undefined,'table-scroll selection-table');wrap.append(table);selection.append(wrap);
}

function showForecast(run) {
  if (!run) return;
  const prediction = run.prediction;
  $("current-pm").textContent = fmt(run.input?.pm25);
  $("forecast-value").textContent = fmt(prediction?.pm25_predicted, 1);
  $("origin").textContent = `Medición registrada: ${date(run.observed_at)}`;
  $("forecast-target").textContent = `Fecha objetivo: ${date(prediction?.target_at)}`;
  $("forecast-version").textContent = run.model_version ?? "—";

  const current = Number(run.input?.pm25);
  const future = Number(prediction?.pm25_predicted);
  const delta = future - current;
  const change = $("forecast-change");
  if (Number.isFinite(delta)) {
    const prefix = delta > 0 ? "+" : "";
    change.textContent = `Variación estimada: ${prefix}${fmt(delta)} µg/m³`;
    change.className = "change-pill " + (delta > 0 ? "up" : delta < 0 ? "down" : "neutral");
  } else {
    change.textContent = "Variación: —";
    change.className = "change-pill";
  }
}

function showHistoryDetail(run) {
  const detail = $("history-detail");
  detail.hidden = false;
  detail.replaceChildren(
    element("h2", `Pronóstico originado el ${date(run.observed_at)}`),
    element("p", run.model_version, "help-text"),
  );

  const grid = element("div", undefined, "detail-grid");
  for (const [key, label] of fields) {
    const item = element("div");
    item.append(element("small", label), element("strong", String(run.input?.[key] ?? "—")));
    grid.append(item);
  }
  detail.append(grid,element("p",`Fecha objetivo: ${date(run.prediction?.target_at)}`,"help-text"));
  const resultGrid=element('div',undefined,'result-pair');
  const predicted=element('div',undefined,'result-value');predicted.append(element('label','Pronóstico IA (µg/m³)'),element('strong',fmt(run.prediction?.pm25_predicted)),element('small','Valor original · no editable'));
  const actual=element('div',undefined,'result-value actual-value');actual.append(element('label','Resultado observado (µg/m³)'));
  resultGrid.append(predicted,actual);detail.append(resultGrid);
  if(run.observed_pm25!=null){
    const input=element('input');input.type='number';input.min='0';input.step='any';input.value=String(run.observed_pm25);actual.append(input,element('small',run.validated_at?'Confirmado · puedes corregirlo':'Pendiente de confirmación'));
    const confirm=element('button','Confirmar resultado observado','button-primary');
    input.addEventListener('input',()=>{confirm.textContent=Number(input.value)===Number(run.observed_pm25)?'Confirmar resultado observado':'Guardar corrección y confirmar';});
    confirm.addEventListener('click',()=>{
      const value=Number(input.value);
      if(!input.value.trim()||!Number.isFinite(value)||value<0){notify('Introduce un PM2.5 no negativo.','error');return;}
      if(value!==Number(run.observed_pm25)&&!window.confirm('Se corregirá la observación original de la hora objetivo. ¿Continuar?'))return;
      action('Guardando validación…',async()=>{
        await request(`/predictions/${run.id}/confirm`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({pm25:value,expected_pm25:run.observed_pm25})});
        await refreshHistory();const updated=historyList.find(x=>x.id===run.id);if(updated)showHistoryDetail(updated);notify('Resultado confirmado.','ok');
      });
    });
    detail.append(element('p',`Error absoluto: ${fmt(run.absolute_error)} µg/m³`,'help-text'),confirm);
  }else actual.append(element('strong','—'),element('small','Pendiente de medición de la hora objetivo'));

  const button = element("button", "Ver en Pronóstico", "button-secondary");
  button.addEventListener("click", () => {
    showForecast(run);
    switchTab("forecast");
  });
  detail.append(button);
}

async function refreshHistory() {
  historyList = await request("/predictions");
  const rows = historyList.map((run) => {
    const button = element("button", "Detalle", "table-button");
    button.addEventListener("click", () => showHistoryDetail(run));
    return [
      date(run.observed_at),
      fmt(run.input?.pm25),
      fmt(run.prediction?.pm25_predicted),
      date(run.prediction?.target_at),
      run.observed_pm25 === null ? "—" : `${fmt(run.observed_pm25)}${run.validated_at ? " ✓" : ""}`,
      run.absolute_error === null ? "—" : fmt(run.absolute_error),
      button,
    ];
  });
  renderTable("history-list", rows, "Sin predicciones registradas.", 7);
  if (historyList.length) showForecast(historyList[0]);
}

async function refreshAll() {
  await refreshState();
  await refreshModels();
  await refreshHistory();
  await refreshUploads();
  controls();
}

async function action(message, work) {
  if (busy) return;
  busy = true;
  controls();
  notify(message);
  try {
    await work();
  } catch (error) {
    notify(error.message, "error");
  } finally {
    busy = false;
    controls();
  }
}

function renderTraining(result) {
  const card = $("training-result");
  card.hidden = false;
  card.replaceChildren();

  const title = result.status === "trained"
    ? "Entrenamiento inicial completado"
    : result.status === "promoted"
      ? "Nuevo modelo promovido"
      : "Candidato evaluado; se conserva el modelo activo";
  card.append(element("span", result.status === "not_promoted" ? "Evaluación finalizada" : "✓ Modelo disponible", "completion-label"), element("h2", title), element("p", result.note));

  const split = result.split ?? {};
  const items = [
    ["Versión", result.model_version],
    ["Horizonte", "6 horas"],
    ["Observaciones disponibles", count(result.observations)],
    ["Ejemplos de entrenamiento", count(split.train_examples)],
    ["Ejemplos nuevos usados en el ajuste", count(split.new_training_examples)],
    ["Ejemplos de referencia", count(split.test_examples)],
  ];
  const grid = element("div", undefined, "detail-grid");
  for (const [label, value] of items) {
    const item = element("div");
    item.append(element("small", label), element("strong", value ?? "—"));
    grid.append(item);
  }
  card.append(grid);

  if (result.metrics?.length) {
    const list = element("div", undefined, "training-metrics");
    for (const metric of result.metrics) {
      list.append(element(
        "p",
        `${metric.evaluation_set === "retrain_validation" && split.protocol === "v2_fixed_reference" ? "Referencia histórica común" : metric.evaluation_set}: MAE ${fmt(metric.mae)} · RMSE ${fmt(metric.rmse)} · R² ${fmt(metric.r2, 3)} · ${count(metric.sample_count)} ejemplos`,
      ));
    }
    card.append(list);
  }

  if (result.comparison) {
    const comparison = result.comparison;
    card.append(element(
      "p",
      `Comparación del candidato: MAE ${fmt(comparison.candidate?.mae)}; modelo anterior ${fmt(comparison.incumbent?.mae)}; persistencia ${fmt(comparison.persistence?.mae)}.`,
      "comparison-note",
    ));
    if (comparison.promotion_reason) card.append(element("p", comparison.promotion_reason, "help-text"));
  }
}

function buildObservationForm() {
  for (const [key, label, defaultValue] of fields) {
    const wrapper = element("div", undefined, "field");
    const inputLabel = element("label", label);
    const input = element(key === "wd" ? "select" : "input");
    if(key === "wd") for(const direction of "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW Desconocido".split(" ")){const option=element("option",direction);option.value=direction;input.append(option);}
    input.id = `field-${key}`;
    input.name = key;
    inputLabel.htmlFor = input.id;
    if(key !== "wd") input.type = "number";
    if (key !== "wd") input.step = "any";
    if (key === "pm25") {
      input.required = true;
      input.min = "0";
    }
    input.value = defaultValue;
    wrapper.append(inputLabel, input);
    $("fields").append(wrapper);
  }
}

document.querySelectorAll("[data-tab]").forEach((button) => {
  button.addEventListener("click", () => switchTab(button.dataset.tab));
});

$("port").value = ["8000", "8001"].includes(localStorage.getItem("wanliu-6h-port"))
  ? localStorage.getItem("wanliu-6h-port")
  : "8000";
$("port").addEventListener("change", () => {
  localStorage.setItem("wanliu-6h-port", $("port").value);
  state = null;
  controls();
  action("Conectando con el puerto seleccionado…", async () => {
    await refreshAll();
    notify("", "ok");
  });
});

buildObservationForm();
$("historical-file").addEventListener("change", controls);
let activeUpload=null, issueOffset=0;
function showUpload(summary){
  activeUpload=summary;
  const box=$("upload-result");box.hidden=false;box.replaceChildren(element('h2',summary.filename));
  const grid=element('div',undefined,'detail-grid');
  for(const [label,key] of [['Recibidas','received'],['Sin incidencias','valid'],['Con faltantes','missing'],['Inválidas','invalid'],['Duplicadas','duplicate'],['Conflictos','conflict'],['Insertadas','inserted'],['Actualizadas','updated'],['Descartadas','discarded'],['Pendientes','pending']]){
    const item=element('div');item.append(element('small',label),element('strong',count(summary[key])));grid.append(item);
  }
  box.append(grid);
  if(summary.pending){
    const auto=element('button','Revisión automática','button-primary');auto.addEventListener('click',()=>resolveIssues('auto'));
    const manual=element('button','Revisión manual','button-secondary');manual.addEventListener('click',()=>action('Cargando incidencias…',async()=>{issueOffset=0;await renderIssues();notify('Revisión manual habilitada.','ok');}));box.append(auto,manual);
  }else{$('review-panel').hidden=true;box.append(element('p','Carga revisada. Los registros aceptados están disponibles en PostgreSQL.'));}
}
async function refreshUploads(){
  const list=$('uploads-list');list.replaceChildren();
  const uploads=await request('/datasets/uploads');
  for(const summary of uploads){const row=element('div',undefined,'upload-row');row.append(element('p',`${summary.filename} · ${count(summary.inserted)} insertadas · ${count(summary.updated)} actualizadas · ${count(summary.pending)} pendientes`));const b=element('button','Ver carga','button-secondary');b.addEventListener('click',()=>{issueOffset=0;$('review-panel').hidden=true;showUpload(summary);});row.append(b);list.append(row);}
  if(!uploads.length)list.append(element('p','Sin cargas.'));
}
function resolveIssues(actionName,id=null,corrections=null){
  const reviewOpen=!$('review-panel').hidden;
  return action('Resolviendo incidencias…',async()=>{
    const result=await request(`/datasets/${activeUpload.id}/resolve`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:actionName,id,corrections})});
    showUpload(result);await refreshState();await refreshUploads();
    if(result.pending && reviewOpen){issueOffset=Math.min(issueOffset,Math.floor((result.pending-1)/10)*10);await renderIssues();}
    notify('Revisión registrada.','ok');
  });
}
async function renderIssues(){
  $('review-panel').hidden=false;const list=$('issue-list');list.replaceChildren();
  const rows=await request(`/datasets/${activeUpload.id}/issues?offset=${issueOffset}&limit=10`);
  const names={'PM2.5':'pm25','PM10':'pm10','SO2':'so2','NO2':'no2','CO':'co','O3':'o3','TEMP':'temp','PRES':'pres','DEWP':'dewp','RAIN':'rain','WSPM':'wspm','wd':'wd'};
  for(const item of rows){
    const card=element('article',undefined,'issue-card');card.append(element('h3',`Fila ${item.row_number} · ${({missing:'Faltantes',invalid:'Inválida',conflict:'Conflicto',duplicate:'Duplicada'})[item.kind]}`));
    const grid=element('div',undefined,'measurement-grid');const inputs={};
    for(const [key,value] of Object.entries(item.raw)){
      if(key.startsWith('_'))continue;
      const label=element('label',key);const input=element('input');input.value=value??'';
      const invalid=Boolean(item.errors[key]||item.missing.includes(key)||(item.errors.date&&['year','month','day','hour'].includes(key)));
      input.className=invalid?'field-invalid':'field-valid';inputs[key]=input;label.append(input);
      if(invalid)label.append(element('small',item.errors[key]??'Faltante o fecha inválida'));
      if(item.existing && names[key]) label.append(element('small',`Existente: ${item.existing[names[key]]??'NULL'}`));
      grid.append(label);
    }
    card.append(grid);
    const corrections=()=>Object.fromEntries(Object.entries(inputs).map(([key,input])=>[key,input.value]));
    for(const [label,method] of [['Autoresolver','auto'],['Aceptar corrección / conservar existente','accept'],['Reemplazar existente con corrección','replace'],['Descartar','discard']]){
      if(method==='replace'&&item.kind!=='conflict')continue;
      const b=element('button',label,'button-secondary');b.addEventListener('click',()=>resolveIssues(method,item.id,method==='auto'||method==='discard'?null:corrections()));card.append(b);
    }
    list.append(card);
  }
  $('issue-prev').disabled=issueOffset===0;$('issue-next').disabled=issueOffset+10>=activeUpload.pending;
}
$('upload-btn').addEventListener('click',()=>action('Analizando CSV…',async()=>{const body=new FormData();body.append('file',$('historical-file').files[0]);$('review-panel').hidden=true;issueOffset=0;showUpload(await request('/datasets/upload',{method:'POST',body}));$('historical-file').value='';await refreshState();await refreshUploads();notify('Archivo analizado.','ok');}));
$('auto-all').addEventListener('click',()=>resolveIssues('auto'));
$('issue-prev').addEventListener('click',()=>action('Cargando…',async()=>{issueOffset=Math.max(0,issueOffset-10);await renderIssues();}));
$('issue-next').addEventListener('click',()=>action('Cargando…',async()=>{issueOffset+=10;await renderIssues();}));

$("train-btn").addEventListener("click", () => action("", async () => {
  const retraining=Boolean(state?.trained);
  $("train-progress").hidden=false;$("training-result").hidden=true;
  try {
    const result=await request(retraining?"/retrain":"/train-initial",{method:"POST"});
    renderTraining(result);await refreshAll();
    $("metric-model").value=String(result.model_id);await loadMetrics();
    notify(retraining?(result.status==='promoted'?'Nuevo modelo activo.':'Candidato evaluado; modelo activo conservado.'):'Modelo inicial entrenado.','ok');
  }finally{$("train-progress").hidden=true;}
}));

$("observation-form").addEventListener("submit", (event) => {
  event.preventDefault();
  action("Registrando la medición y calculando el pronóstico a seis horas…", async () => {
    const observation = {is_simulated: false};
    for (const [key] of fields) {
      const value = $(`field-${key}`).value.trim();
      observation[key] = key === "wd" ? (value || "Desconocido") : (value === "" ? null : Number(value));
    }
    const result = await request("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(observation),
    });
    showForecast(result);
    await refreshAll();
    switchTab("forecast");
    notify("Medición registrada y pronóstico a +6 horas generado.", "ok");
  });
});

$("metric-model").addEventListener("change", () => action(
  "Cargando métricas…",
  async () => loadMetrics(),
));
$("metric-set").addEventListener("change", renderMetrics);
$("refresh-models").addEventListener("click", () => action(
  "Actualizando versiones…",
  async () => {
    await refreshModels();
    notify("Versiones actualizadas.", "ok");
  },
));
$("refresh-history").addEventListener("click", () => action(
  "Actualizando historial…",
  async () => {
    await refreshHistory();
    notify("Historial actualizado.", "ok");
  },
));

refreshAll()
  .then(() => notify(""))
  .catch((error) => {$("connection").textContent="Sin conexión";$("connection").classList.remove("connected");notify(error.message,"error");});
