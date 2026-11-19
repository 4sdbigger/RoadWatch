const $ = (selector) => document.querySelector(selector);
const safe = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct = (value) => value == null ? '—' : `${(100 * value).toFixed(1)}%`;
let summary;

function navigate() {
  const name = ['overview','analysis','evaluation'].includes(location.hash.slice(1)) ? location.hash.slice(1) : 'overview';
  document.querySelectorAll('.page').forEach((node) => node.classList.toggle('active', node.id === name));
  document.querySelectorAll('.nav-link').forEach((node) => node.classList.toggle('active', node.dataset.section === name));
  $('#page-name').textContent = ({overview:'Overview',analysis:'New analysis',evaluation:'Model evaluation'})[name];
  window.scrollTo(0, 0);
}

function renderSummary(data) {
  summary = data;
  const evaluation = data.evaluation;
  const models = evaluation?.image_level?.models || [];
  const best = [...models].sort((a,b) => b.binary.f1 - a.binary.f1)[0];
  const cards = [
    ['EVALUATION IMAGES', models[0]?.images || '—', 'RDD2022 sample'],
    ['PRETRAINED MODELS', data.models.length, 'YOLOv8s · YOLO12s · YOLO12m'],
    ['BEST IMAGE F1', best ? pct(best.binary.f1) : '—', best?.model.replace('_seed0_best','').toUpperCase() || 'Saved comparison'],
    ['TARGET CLASSES', 4, 'Cracks and potholes'],
  ];
  $('#overview-stats').innerHTML = cards.map(([label,value,detail],i) => `<div class="stat"><div class="stat-label">${label}</div><div class="stat-value ${i===2?'green':''}">${value}</div><div class="stat-detail">${safe(detail)}</div></div>`).join('');
  $('#model').innerHTML = data.models.map((m) => `<option value="${safe(m.name)}" ${m.available?'':'disabled'}>${safe(m.name.replace('_seed0_best.pt','').toUpperCase())}${m.available?'':' · weight missing'}</option>`).join('');
  const available = data.models.some((m) => m.available);
  $('#run-button').disabled = !available;
  $('#model-hint').textContent = available ? 'The detector runs locally. Video processing may take longer than playback.' : 'No model weights found. Download a .pt weight listed in the README and place it in the project root to enable analysis.';
  $('#eval-date').textContent = evaluation?.run?.evaluation_date ? `Evaluation run · ${evaluation.run.evaluation_date}` : '';
  $('#sample-grid').innerHTML = data.samples.slice(0,4).map((url) => `<div class="sample-card"><img src="${safe(url)}" alt="Repository sample road image" loading="lazy"><span>Sample ${safe(url.split('/').pop())}</span></div>`).join('');
  const boxes = evaluation?.box_level?.models || {};
  const maps = evaluation?.map?.models || {};
  const modelRows = models.map((m) => {
    const box = boxes[m.model]?.overall || {};
    const map = maps[m.model] || {};
    return `<tr><td>${safe(m.model.replace('_seed0_best','').toUpperCase())}</td><td><strong>${pct(m.binary.f1)}</strong></td><td><strong>${pct(box.f1)}</strong></td><td>${pct(map.map50)}</td><td>${box.TP ?? '—'} / ${box.FP ?? '—'} / ${box.FN ?? '—'}</td></tr>`;
  }).join('');
  const baseline = data.baseline;
  const baselineRow = baseline ? `<tr><td>Always-damaged baseline</td><td><strong>${pct(baseline.f1)}</strong></td><td>—</td><td>—</td><td>—</td></tr>` : '';
  $('#evaluation-table').innerHTML = modelRows + baselineRow || '<tr><td colspan="5">No saved evaluation is available.</td></tr>';
}

function renderResult(report) {
  const kind = report.type;
  const totals = Object.entries(report.counts || {}).filter(([,count]) => count).map(([name,count]) => `<span>${safe(name.replaceAll('_',' '))}: <strong>${count}</strong></span>`).join('');
  const info = kind === 'image' ? `${report.processed_images} image${report.processed_images===1?'':'s'} processed` : `${report.processed_frames} frames processed · ${report.confirmed_tracks} confirmed tracks`;
  const items = kind === 'image' ? report.results : report.events;
  $('#result-content').innerHTML = `<h3>Analysis complete</h3><p>${safe(info)}</p><div class="result-summary">${totals || '<span>No detection above the confidence threshold</span>'}</div>${items.map((item) => `<article class="result-card"><img src="${safe(item.preview)}" alt="Annotated road detection result"><div class="result-card-body"><strong>${safe(kind==='image'?item.image:item.category.replaceAll('_',' '))}</strong><small>${kind==='image' ? `${item.detections.length} candidate detection${item.detections.length===1?'':'s'}` : `${item.confirmed?'Confirmed track':'Short unconfirmed track'} · ${Number(item.timestamp_seconds).toFixed(1)}s · ${pct(item.confidence)} confidence`}</small></div></article>`).join('')}<p>Inspect the original media before acting on these candidate detections.</p>`;
  $('#result-content').hidden = false;
}

async function pollJob(id) {
  while (true) {
    const response = await fetch(`/api/jobs/${encodeURIComponent(id)}`);
    if (!response.ok) throw new Error('Could not load the analysis result.');
    const job = await response.json();
    if (job.status === 'completed') { $('#result-status').hidden = true; renderResult(job.report); return; }
    if (job.status === 'failed') throw new Error(job.error || 'Analysis failed');
    $('#result-status').textContent = job.status === 'queued' ? 'Analysis queued…' : 'Running model analysis…';
    await new Promise((resolve) => setTimeout(resolve, 1500));
  }
}

async function submitAnalysis(event) {
  event.preventDefault();
  $('#result-content').hidden = true;
  $('#result-empty').hidden = true;
  $('#result-status').hidden = false;
  $('#result-status').classList.remove('error');
  $('#result-status').textContent = 'Uploading media…';
  $('#run-button').disabled = true;
  try {
    const response = await fetch('/api/jobs', {method:'POST', body:new FormData(event.currentTarget)});
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || 'Upload failed');
    await pollJob(payload.id);
  } catch (error) {
    $('#result-status').classList.add('error');
    $('#result-status').textContent = error.message;
  } finally { $('#run-button').disabled = false; }
}

window.addEventListener('hashchange', navigate);
$('#analysis-form').addEventListener('submit', submitAnalysis);
$('#file').addEventListener('change', (event) => { $('#file-name').textContent = event.target.files[0]?.name || ''; });
const zone = $('#drop-zone');
['dragenter','dragover'].forEach((name) => zone.addEventListener(name, (event) => { event.preventDefault(); zone.classList.add('dragging'); }));
['dragleave','drop'].forEach((name) => zone.addEventListener(name, (event) => { event.preventDefault(); zone.classList.remove('dragging'); }));
zone.addEventListener('drop', (event) => { if (event.dataTransfer.files.length) { $('#file').files = event.dataTransfer.files; $('#file-name').textContent = event.dataTransfer.files[0].name; } });
navigate();
fetch('/api/summary').then((response) => response.json()).then(renderSummary).catch(() => { $('#overview-stats').textContent = 'Saved evaluation is unavailable.'; });
