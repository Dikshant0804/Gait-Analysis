/* Gait analysis page: choose a recording, run the LSTM, show results. */
const state = { file: null, sample: null };
const FEATURE_ORDER = ['cadence_spm', 'stride_time_s', 'stride_time_cv_pct', 'step_time_s', 'stance_pct',
  'swing_pct', 'swing_time_cv_pct', 'swing_asymmetry_pct', 'n_strides', 'duration_s'];

const analyzeBtn = $('#analyzeBtn');

function updateSelection() {
  const label = state.file ? `File: ${state.file.name}` : state.sample ? `Sample: ${state.sample}` : 'Nothing selected';
  $('#selectedLabel').textContent = label;
  analyzeBtn.disabled = !(state.file || state.sample);
  document.querySelectorAll('.chip').forEach((c) => c.classList.toggle('selected', c.dataset.name === state.sample));
  $('#dropzone').classList.toggle('has-file', !!state.file);
  $('#dzText').innerHTML = state.file
    ? `<strong>${state.file.name}</strong><br><span class="muted">${(state.file.size / 1024).toFixed(0)} KB · click to change</span>`
    : '<strong>Drop a .txt / .csv file here</strong><br><span class="muted">or click to browse</span>';
}

// samples
api('/api/samples').then((list) => {
  const box = $('#samples');
  if (!list.length) { box.innerHTML = '<span class="muted small">No samples found. Train the model first.</span>'; return; }
  box.innerHTML = '';
  list.forEach((s) => {
    const b = document.createElement('button');
    b.className = 'chip';
    b.dataset.name = s.name;
    const pd = s.label !== 'Control';
    b.innerHTML = `${s.name.replace('.txt', '')} <span class="tag ${pd ? 'pd' : 'ok'}">${s.label}</span>`;
    b.onclick = () => { state.sample = s.name; state.file = null; updateSelection(); };
    box.appendChild(b);
  });
  // deep link: /detect?sample=<file> selects and analyses a demo recording
  const wanted = new URLSearchParams(location.search).get('sample');
  if (wanted && list.some((s) => s.name === wanted)) { state.sample = wanted; updateSelection(); analyzeBtn.click(); }
}).catch((e) => toast(e.message, true));

// upload
const fileInput = $('#gaitFile');
fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) { state.file = fileInput.files[0]; state.sample = null; updateSelection(); }
});
const dz = $('#dropzone');
['dragenter', 'dragover'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add('drag'); }));
['dragleave', 'drop'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove('drag'); }));
dz.addEventListener('drop', (e) => {
  const f = e.dataTransfer.files[0];
  if (f) { state.file = f; state.sample = null; updateSelection(); }
});

analyzeBtn.addEventListener('click', async () => {
  const fd = new FormData();
  if (state.file) fd.append('file', state.file); else fd.append('sample', state.sample);
  $('#loading').hidden = false; $('#results').hidden = true; analyzeBtn.disabled = true;
  try {
    const res = await api('/api/predict', { method: 'POST', body: fd });
    render(res);
  } catch (e) {
    toast(e.message, true);
  } finally {
    $('#loading').hidden = true; analyzeBtn.disabled = false;
  }
});

function render(res) {
  const p = res.prediction, f = res.features, plan = res.therapy_plan;
  $('#results').hidden = false;

  // verdict
  const isPD = p.label === 1;
  $('#verdictCard').className = `card verdict ${isPD ? 'is-pd' : 'is-ok'}`;
  $('#sourceName').textContent = res.source;
  $('#verdictLabel').textContent = isPD ? "Parkinsonian gait pattern" : 'No Parkinsonian pattern';
  $('#verdictDetail').textContent =
    `Model confidence ${(p.confidence * 100).toFixed(0)} % · ${Math.round(p.window_agreement * p.n_windows)} of ` +
    `${p.n_windows} windows agree. This is a screening estimate, not a diagnosis.`;
  $('#probValue').textContent = `${(p.probability * 100).toFixed(0)}%`;
  const arc = $('#gaugeArc');
  arc.style.stroke = cssVar(isPD ? '--pd' : '--ok');
  arc.style.strokeDashoffset = 314.16;
  requestAnimationFrame(() => { arc.style.strokeDashoffset = 314.16 * (1 - p.probability); });

  // feature table
  const tbody = $('#featTable tbody');
  tbody.innerHTML = '';
  if (!f.valid) {
    tbody.innerHTML = `<tr><td colspan="5" class="muted">${f.message}</td></tr>`;
  } else {
    FEATURE_ORDER.forEach((k) => {
      if (f[k] === undefined || f[k] === null) return;
      const [name, unit] = res.labels[k];
      const ds = res.dataset_summary?.[k];
      const dec = ['stride_time_s', 'step_time_s'].includes(k) ? 3 : k === 'n_strides' ? 0 : 1;
      tbody.insertAdjacentHTML('beforeend', `<tr>
        <td>${name}${unit ? ` <span class="muted small">(${unit})</span>` : ''}</td>
        <td class="num"><strong>${fmt(f[k], dec)}</strong></td>
        <td class="num muted">${res.reference[k] || ''}</td>
        <td class="num muted">${ds ? fmt(ds.control.mean, dec) : ''}</td>
        <td class="num muted">${ds ? fmt(ds.parkinsons.mean, dec) : ''}</td></tr>`);
    });
  }

  // force chart
  const sp = res.signal_preview;
  const forceSeries = [
    { label: 'Left foot', color: '--series-1', data: sp.total_left },
    { label: 'Right foot', color: '--series-2', data: sp.total_right },
  ];
  $('#forceLegend').innerHTML = legendHTML(forceSeries);
  drawChart($('#forceChart'), {
    series: forceSeries, type: 'line', dx: 1 / sp.fs, xUnit: ' s', yMin: 0, directLabels: true,
    yFormat: (v) => `${fmt(v, 0)} N`,
  });

  // window probabilities
  drawChart($('#windowChart'), {
    series: [{ label: "P(Parkinson's)", color: '--series-1', data: p.window_probs }],
    type: 'bar', x0: 0, dx: p.hop_sec, yMin: 0, yMax: 1, xUnit: ' s',
    yFormat: (v) => `${Math.round(v * 100)}%`,
    refLine: { y: 0.5, label: 'decision threshold' },
    tooltipX: (x) => `Window ${fmt(x, 0)}–${fmt(x + p.window_sec, 0)} s`,
  });
  const wt = $('#winTable');
  wt.innerHTML = '<thead><tr><th>Window</th><th class="num">Start (s)</th><th class="num">P(PD)</th></tr></thead><tbody>' +
    p.window_probs.map((v, i) => `<tr><td>${i + 1}</td><td class="num">${fmt(i * p.hop_sec, 0)}</td><td class="num">${fmt(v * 100, 1)}%</td></tr>`).join('') +
    '</tbody>';

  // attention example: two aligned panels sharing the time axis (no dual axis)
  const a = p.attention_example;
  drawChart($('#attnForceChart'), {
    series: [
      { label: 'Left foot', color: '--series-1', data: a.total_left },
      { label: 'Right foot', color: '--series-2', data: a.total_right },
    ],
    type: 'line', x0: a.start_s, dx: 1 / a.fs, xUnit: ' s', yMin: 0, directLabels: true,
    yFormat: (v) => `${fmt(v, 2)}`, tooltipX: (x) => `t = ${fmt(x, 2)} s (force in × body weight)`,
  });
  drawChart($('#attnChart'), {
    series: [{ label: 'Attention', color: '--text-secondary', data: a.attention.map((w) => w * a.attention.length) }],
    type: 'area', x0: a.start_s, dx: 1 / a.fs, xUnit: ' s', yMin: 0, directLabels: true, yTickCount: 2,
    yFormat: (v) => `${fmt(v, 1)}×`, tooltipX: (x) => `t = ${fmt(x, 2)} s (1× = uniform attention)`,
  });

  // therapy teaser
  $('#planTeaser').innerHTML = `
    <div><p class="eyebrow">Personalised sound therapy</p>
      <h3>Walking tempo: ${plan.baseline_bpm} → ${plan.target_bpm} steps/min</h3>
      <p class="muted">${plan.reasons.join(' ')}</p></div>
    <a class="btn primary big" href="/therapy">Choose music & generate →</a>`;

  sessionStorage.setItem('gaitbeat-analysis', JSON.stringify({
    source: res.source, probability: p.probability, label: p.label,
    cadence: f.valid ? f.cadence_spm : null, stride_cv: f.valid ? f.stride_time_cv_pct : null,
  }));
  $('#results').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

$('#toggleWinTable').addEventListener('click', () => { const w = $('#winTableWrap'); w.hidden = !w.hidden; });
