/* ============================================================
   LocalSense - Frontend App
   ============================================================ */

// ---- Application State ----
let scoreKeys = [];
let stateColors = {};
let running = false;
let lastHistory = [];
let analysisShown = false;
let chartPoints = [];
let timelinePoints = [];

const detailToggle = document.getElementById('detailToggle');
const chartTooltip = document.getElementById('chartTooltip');

// ---- Page Navigation ----
function showPage(page) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.getElementById(page).classList.add('active');
  document.getElementById('homeTab').classList.toggle('active', page === 'home');
  document.getElementById('focusTab').classList.toggle('active', page === 'focus');
}

// ---- Metric Selection ----
function selectedChartKeys() {
  if (!detailToggle.checked) return scoreKeys.filter(k => k.key === 'attention_score');
  const checked = new Set(
    [...document.querySelectorAll('.metric-check:checked')].map(x => x.value)
  );
  return scoreKeys.filter(k => k.key === 'attention_score' || checked.has(k.key));
}

function toggleDetails() {
  document.getElementById('metricPicker').classList.toggle('show', detailToggle.checked);
  render(window.lastStatus, lastHistory);
}

function elapsedSeconds(sample, history) {
  if (Number.isFinite(sample.elapsed)) return sample.elapsed;
  if (!history.length) return 0;
  return Math.max(0, (sample.time || 0) - (history[0].time || 0));
}

function formatElapsed(seconds) {
  if (seconds >= 60) return `${Math.floor(seconds / 60)}m ${(seconds % 60).toFixed(1)}s`;
  return `${seconds.toFixed(1)}s`;
}

function showTooltip(event, lines) {
  const host = document.querySelector('.chart-card');
  const rect = host.getBoundingClientRect();
  chartTooltip.innerHTML = lines.map(line => `<div>${line}</div>`).join('');
  chartTooltip.style.left = `${event.clientX - rect.left + 12}px`;
  chartTooltip.style.top = `${event.clientY - rect.top + 12}px`;
  chartTooltip.hidden = false;
}

function hideTooltip() {
  chartTooltip.hidden = true;
}

// ---- Chart Drawing ----
function drawChart(history) {
  const keys = selectedChartKeys();
  const canvas = document.getElementById('chart');
  const ctx = canvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth * dpr;
  const h = 300 * dpr;
  canvas.width = w;
  canvas.height = h;
  ctx.scale(dpr, dpr);

  const cw = canvas.clientWidth;
  const ch = 300;
  const pad = 42;
  chartPoints = [];
  const values = history.flatMap(sample =>
    keys.map(item => Number(sample.scores[item.key])).filter(Number.isFinite)
  );
  const below40 = values.filter(value => value < 40);
  const yMin = below40.length ? Math.min(...below40) : 40;
  const yRange = Math.max(1, 100 - yMin);
  const yForScore = score =>
    ch - pad - (ch - pad * 2) * (Math.max(yMin, Math.min(100, score)) - yMin) / yRange;
  const yLabel = value => Number.isInteger(value) ? String(value) : value.toFixed(1);

  ctx.clearRect(0, 0, cw, ch);

  // Grid lines
  ctx.strokeStyle = '#1e2840';
  ctx.fillStyle = '#6b7a94';
  ctx.font = '11px Inter, sans-serif';
  [yMin, (yMin + 100) / 2, 100].forEach(v => {
    const y = yForScore(v);
    ctx.beginPath();
    ctx.moveTo(pad, y);
    ctx.lineTo(cw - pad, y);
    ctx.stroke();
    ctx.fillText(yLabel(v), 10, y + 4);
  });

  if (history.length > 1) {
    keys.forEach(item => {
      ctx.strokeStyle = item.color;
      ctx.lineWidth = item.key === 'attention_score' ? 3 : 1.5;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.beginPath();
      history.forEach((sample, i) => {
        const x = pad + i * (cw - pad * 2) / (history.length - 1);
        const score = sample.scores[item.key] || 0;
        const y = yForScore(score);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    });
  }
  if (history.length) {
    const denom = Math.max(1, history.length - 1);
    chartPoints = history.map((sample, i) => ({
      x: pad + i * (cw - pad * 2) / denom,
      sample,
    }));
  }

  document.getElementById('legend').innerHTML = keys
    .map(k => `<span style="--c:${k.color}">${k.label}</span>`)
    .join('');
}

function drawTimeline(history) {
  const canvas = document.getElementById('timeline');
  const ctx = canvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth * dpr;
  const h = 72 * dpr;
  canvas.width = w;
  canvas.height = h;
  ctx.scale(dpr, dpr);

  const cw = canvas.clientWidth;
  const ch = 72;
  timelinePoints = [];

  ctx.clearRect(0, 0, cw, ch);
  ctx.fillStyle = '#6b7a94';
  ctx.font = '12px Inter, sans-serif';
  ctx.fillText('Status timeline', 10, 16);

  if (!history.length) return;

  const barY = 30;
  const barH = 22;
  history.forEach((sample, i) => {
    ctx.fillStyle = stateColors[sample.state] || '#555';
    const x1 = Math.floor(i * cw / history.length);
    const x2 = Math.ceil((i + 1) * cw / history.length);
    timelinePoints.push({ x1, x2, sample });
    ctx.fillRect(x1, barY, Math.max(1, x2 - x1), barH);
  });

  ctx.fillStyle = '#a5b4cc';
  ctx.fillText(history[history.length - 1].state, 10, ch - 8);
}

function showChartHover(event) {
  if (!chartPoints.length) return hideTooltip();
  const canvas = document.getElementById('chart');
  const rect = canvas.getBoundingClientRect();
  const x = event.clientX - rect.left;
  const point = chartPoints.reduce((best, item) =>
    Math.abs(item.x - x) < Math.abs(best.x - x) ? item : best
  );
  const attention = point.sample.scores.attention_score || 0;
  showTooltip(event, [
    `Time: ${formatElapsed(elapsedSeconds(point.sample, lastHistory))}`,
    `Attention: ${attention.toFixed(1)}`,
  ]);
}

function showTimelineHover(event) {
  if (!timelinePoints.length) return hideTooltip();
  const canvas = document.getElementById('timeline');
  const rect = canvas.getBoundingClientRect();
  const x = event.clientX - rect.left;
  const point = timelinePoints.find(item => x >= item.x1 && x <= item.x2);
  if (!point) return hideTooltip();
  showTooltip(event, [
    `Time: ${formatElapsed(elapsedSeconds(point.sample, lastHistory))}`,
    `State: ${point.sample.state}`,
  ]);
}

// ---- Render ----
function render(status, history) {
  lastHistory = history || [];

  // KPIs
  document.getElementById('fps').textContent = (window.lastFps || 0).toFixed(1);
  document.getElementById('state').textContent = status
    ? status.expression
    : running ? 'No face' : 'Idle';

  const attention = status ? (status.attention_score || 0) : 0;
  document.getElementById('attention').textContent = attention.toFixed(1);

  // Attention ring
  const ring = document.getElementById('attentionRing');
  const circumference = 2 * Math.PI * 34; // r=34
  ring.setAttribute('stroke-dasharray', circumference);
  ring.setAttribute('stroke-dashoffset', circumference * (1 - attention / 100));
  document.getElementById('attentionRingText').textContent = Math.round(attention);

  // Color the ring based on attention level
  if (attention >= 70) {
    ring.setAttribute('stroke', 'var(--accent)');
  } else if (attention >= 40) {
    ring.setAttribute('stroke', 'var(--warm)');
  } else {
    ring.setAttribute('stroke', 'var(--danger)');
  }

  // Scores panel
  const visible = detailToggle.checked
    ? scoreKeys
    : scoreKeys.filter(k => k.key === 'attention_score');

  document.getElementById('scores').innerHTML = visible
    .map(item => {
      const value = status ? (status[item.key] || 0) : 0;
      return `
        <div class="score-item">
          <span class="score-label">${item.label}</span>
          <span class="score-value">${value.toFixed(1)}</span>
          <div class="score-track">
            <div class="score-fill" style="width:${value}%; background:${item.color}"></div>
          </div>
        </div>`;
    })
    .join('');

  drawChart(lastHistory);
  drawTimeline(lastHistory);
}

// ---- Metric Picker ----
function buildMetricPicker() {
  document.getElementById('metricPicker').innerHTML = scoreKeys
    .filter(k => k.key !== 'attention_score')
    .map(
      k => `<label>
        <input class="metric-check" type="checkbox" value="${k.key}"
          onchange="render(window.lastStatus, lastHistory)">
        ${k.label}
      </label>`
    )
    .join('');
}

// ---- Session Controls ----
async function startSession() {
  const mode = document.getElementById('modeSelect').value;
  const res = await fetch('/start', {
    method: 'POST',
    body: JSON.stringify({ mode }),
  });
  const data = await res.json();
  if (data.error) {
    alert(data.error);
    return;
  }
  running = true;
  analysisShown = false;
  lastHistory = [];
  window.lastStatus = null;
  document.getElementById('startBtn').disabled = true;
  document.getElementById('stopBtn').disabled = false;
  document.getElementById('analysis').style.display = 'none';
  document.getElementById('analysis').classList.remove('show');
  document.getElementById('videoContainer').innerHTML =
    `<img id="video" src="/video?${Date.now()}" alt="camera stream">`;
  render(null, []);
}

async function stopSession() {
  const res = await fetch('/stop', { method: 'POST' });
  const data = await res.json();
  running = false;
  document.getElementById('startBtn').disabled = false;
  document.getElementById('stopBtn').disabled = true;
  document.getElementById('videoContainer').innerHTML = `
    <div class="video-placeholder">
      <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" opacity="0.3">
        <path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2"/>
      </svg>
      <span>Camera is off</span>
    </div>`;
  window.lastStatus = null;
  render(null, data.history || lastHistory);
  showAnalysis(data.analysis);
}

function showAnalysis(analysis, scroll = true) {
  const box = document.getElementById('analysis');
  if (!analysis) return;
  analysisShown = true;
  box.style.display = 'block';
  box.classList.add('show');

  const segmentClass = (label) => {
    if (label === 'Focused') return 'focused';
    if (label === 'Slightly unfocused') return 'slightly-unfocused';
    return 'unfocused';
  };

  document.getElementById('analysisContent').innerHTML = `
    <div class="analysis-kpis">
      <div class="kpi">
        <span class="kpi-label">Overall Attention</span>
        <span class="kpi-value" style="color:var(--accent)">${analysis.overallAttention.toFixed(1)}</span>
      </div>
      <div class="kpi">
        <span class="kpi-label">Focused Time</span>
        <span class="kpi-value">${analysis.focusedPercent.toFixed(0)}%</span>
      </div>
      <div class="kpi">
        <span class="kpi-label">Duration</span>
        <span class="kpi-value">${analysis.durationSeconds.toFixed(0)}s</span>
      </div>
    </div>
    ${analysis.segments
      .map(
        s => `
      <div class="segment">
        <span class="segment-time">${s.start}s-${s.end}s</span>
        <span><span class="segment-label ${segmentClass(s.label)}">${s.label}</span> ${s.note}</span>
        <span class="segment-score">${s.averageAttention.toFixed(0)}</span>
      </div>`
      )
      .join('')}
  `;
  if (scroll) {
    box.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

// ---- Polling ----
async function refresh() {
  const res = await fetch('/metrics', { cache: 'no-store' });
  const data = await res.json();
  running = data.running;
  window.lastFps = data.fps || 0;
  window.lastStatus = data.status;
  scoreKeys = data.scoreKeys || [];
  stateColors = data.stateColors || {};

  if (!document.getElementById('metricPicker').children.length) {
    buildMetricPicker();
  }
  if (data.analysis && !analysisShown) {
    showAnalysis(data.analysis, false);
  }
  render(data.status, data.history || []);
}

setInterval(() => refresh().catch(console.error), 250);
document.getElementById('chart').addEventListener('mousemove', showChartHover);
document.getElementById('chart').addEventListener('mouseleave', hideTooltip);
document.getElementById('timeline').addEventListener('mousemove', showTimelineHover);
document.getElementById('timeline').addEventListener('mouseleave', hideTooltip);
refresh().catch(console.error);
