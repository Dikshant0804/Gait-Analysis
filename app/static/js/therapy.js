/* Sound-therapy page: tempo plan, music choice, generation, beat-synced player, live metronome. */
const T = {
  plan: null,
  analysis: JSON.parse(sessionStorage.getItem('gaitbeat-analysis') || 'null'),
  style: 'drums',
  songs: [],          // {id, name, bpm, duration_s, error}
  songId: null,
  session: null,      // last generated session
};

// ------------------------------------------------------------------ plan
async function loadPlan() {
  const body = {
    cadence: Number($('#cadence').value) || null,
    minutes: Number($('#minutes').value) || 10,
    increase_pct: $('#increase').value === '' ? null : Number($('#increase').value),
    probability: T.analysis ? T.analysis.probability : null,
    stride_cv: T.analysis ? T.analysis.stride_cv : null,
  };
  try {
    T.plan = await api('/api/plan', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    renderPlan();
    refreshSongFit();
  } catch (e) { toast(e.message, true); }
}

function phaseBarHTML(phases) {
  const peak = Math.max(...phases.map((p) => p.bpm));
  return phases.map((p) => `<div class="ph ${p.bpm === peak && phases.length > 1 ? 'peak' : ''}" style="flex:${p.seconds}"
      title="${p.name}: ${Math.round(p.bpm)} steps/min for ${fmt(p.seconds / 60, 1)} min">
      <strong>${Math.round(p.bpm)}</strong><span>${p.name} · ${fmt(p.seconds / 60, 1)} min</span></div>`).join('');
}

function renderPlan() {
  $('#phaseBar').innerHTML = phaseBarHTML(T.plan.phases);
  $('#reasons').innerHTML = T.plan.reasons.map((r) => `<li>${r}</li>`).join('');
  if ($('#increase').value === '') $('#increase').placeholder = `auto (${T.plan.increase_pct} %)`;
  $('#metroBpm').value = T.plan.target_bpm;
  setMetroBpm(T.plan.target_bpm);
}

if (T.analysis) {
  const b = $('#fromAnalysis');
  b.hidden = false;
  b.innerHTML = `Using your gait analysis of <strong>${T.analysis.source}</strong>: ` +
    `${T.analysis.label ? "Parkinsonian pattern" : 'no Parkinsonian pattern'} ` +
    `(P = ${(T.analysis.probability * 100).toFixed(0)} %)` +
    (T.analysis.cadence ? `, cadence <strong>${fmt(T.analysis.cadence, 0)}</strong> steps/min.` : '.');
  if (T.analysis.cadence) $('#cadence').value = Math.round(T.analysis.cadence);
}
$('#planBtn').addEventListener('click', loadPlan);
['cadence', 'increase', 'minutes'].forEach((id) => $('#' + id).addEventListener('change', loadPlan));
loadPlan();

// ------------------------------------------------------------------ tap tempo
const taps = [];
function tap() {
  const now = performance.now();
  if (taps.length && now - taps[taps.length - 1] > 2500) taps.length = 0;
  taps.push(now);
  if (taps.length > 12) taps.shift();
  const btn = $('#tapBtn');
  btn.classList.add('primary'); setTimeout(() => btn.classList.remove('primary'), 90);
  if (taps.length < 4) { $('#tapResult').textContent = `${taps.length} taps - keep going…`; return; }
  const ints = taps.slice(1).map((t, i) => t - taps[i]).sort((a, b) => a - b);
  const spm = 60000 / ints[Math.floor(ints.length / 2)];
  $('#tapResult').innerHTML = `<strong>${spm.toFixed(0)}</strong> steps/min (${taps.length} taps)`;
  if (taps.length >= 6) { $('#cadence').value = Math.round(spm); clearTimeout(tap._t); tap._t = setTimeout(loadPlan, 1200); }
}
$('#tapBtn').addEventListener('click', tap);
document.addEventListener('keydown', (e) => {
  if (e.code === 'Space' && !['INPUT', 'SELECT', 'TEXTAREA', 'BUTTON', 'AUDIO'].includes(document.activeElement.tagName)) {
    e.preventDefault(); tap();
  }
});

// ------------------------------------------------------------------ music choice
document.querySelectorAll('.style-card').forEach((card) => {
  card.addEventListener('click', (e) => {
    T.style = card.dataset.style;
    document.querySelectorAll('.style-card').forEach((c) => c.classList.toggle('selected', c === card));
    $('#userMusic').hidden = T.style !== 'user';
    if (e.target.dataset.preview) preview(e.target.dataset.preview, e.target);
  });
});

let previewAudio = null;
async function preview(style, link) {
  if (previewAudio && !previewAudio.paused) { previewAudio.pause(); link.textContent = '▶ preview'; return; }
  const bpm = T.plan ? T.plan.target_bpm : 100;
  link.textContent = '… preparing';
  try {
    const res = await api('/api/therapy/generate', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ phases: [{ name: 'Preview', bpm, seconds: 15 }], style,
        cue_level: Number($('#cueLevel').value) / 100, cue_sound: $('#cueSound').value }),
    });
    previewAudio = new Audio(res.audio_url);
    previewAudio.play();
    link.textContent = '■ stop';
    previewAudio.onended = () => { link.textContent = '▶ preview'; };
  } catch (e) { toast(e.message, true); link.textContent = '▶ preview'; }
}

// tempo match identical to the server: half / normal / double-time feel, least stretch
function stretchPct(src, target) {
  if (!src) return null;
  const feel = [0.5, 1, 2].reduce((best, f) =>
    Math.abs(Math.log(target / (src * f))) < Math.abs(Math.log(target / (src * best))) ? f : best, 1);
  return (target / (src * feel) - 1) * 100;
}

function fitTag(s) {
  if (s === null) return '<span class="tag warn">No steady beat - cue only</span>';
  const a = Math.abs(s);
  if (a <= 10) return '<span class="tag ok">Great fit</span>';
  if (a <= 25) return '<span class="tag warn">OK</span>';
  return '<span class="tag pd">Big tempo change</span>';
}

function refreshSongFit() {
  const target = T.plan ? T.plan.target_bpm : 100;
  const tbody = $('#songTable tbody');
  tbody.innerHTML = '';
  const ok = T.songs.filter((s) => !s.error);
  if (!T.songId && ok.length) {
    T.songId = ok.slice().sort((a, b) => Math.abs(stretchPct(a.bpm, target) ?? 99) - Math.abs(stretchPct(b.bpm, target) ?? 99))[0].id;
  }
  T.songs.forEach((s) => {
    if (s.error) {
      tbody.insertAdjacentHTML('beforeend', `<tr><td></td><td>${s.name}</td><td colspan="3" class="muted">${s.error}</td></tr>`);
      return;
    }
    const pct = stretchPct(s.bpm, target);
    tbody.insertAdjacentHTML('beforeend', `<tr>
      <td><input type="radio" name="song" value="${s.id}" ${s.id === T.songId ? 'checked' : ''} aria-label="Use ${s.name}"></td>
      <td>${s.name} <span class="muted small">${fmt(s.duration_s / 60, 1)} min</span></td>
      <td class="num">${s.bpm ? fmt(s.bpm, 0) + ' BPM' : '–'}</td>
      <td class="num">${pct === null ? '–' : (pct > 0 ? '+' : '') + fmt(pct, 0) + ' %'}</td>
      <td>${fitTag(pct)}</td></tr>`);
  });
  $('#songTable').hidden = T.songs.length === 0;
  tbody.querySelectorAll('input[name=song]').forEach((r) => r.addEventListener('change', () => { T.songId = r.value; }));
}

async function uploadSongs(files) {
  if (!files.length) return;
  const fd = new FormData();
  [...files].forEach((f) => fd.append('files', f));
  fd.append('target_bpm', T.plan ? T.plan.target_bpm : 100);
  $('#musicLoading').hidden = false;
  try {
    const res = await api('/api/music/analyze', { method: 'POST', body: fd });
    T.songs.push(...res);
    refreshSongFit();
  } catch (e) { toast(e.message, true); } finally { $('#musicLoading').hidden = true; }
}
$('#musicFiles').addEventListener('change', (e) => { uploadSongs(e.target.files); e.target.value = ''; });
const mdz = $('#musicDrop');
['dragenter', 'dragover'].forEach((ev) => mdz.addEventListener(ev, (e) => { e.preventDefault(); mdz.classList.add('drag'); }));
['dragleave', 'drop'].forEach((ev) => mdz.addEventListener(ev, (e) => { e.preventDefault(); mdz.classList.remove('drag'); }));
mdz.addEventListener('drop', (e) => uploadSongs(e.dataTransfer.files));

$('#cueLevel').addEventListener('input', (e) => { $('#cueVal').textContent = `${e.target.value} %`; });

// ------------------------------------------------------------------ generate
$('#generateBtn').addEventListener('click', async () => {
  if (!T.plan) return toast('Set up the tempo plan first.', true);
  const body = {
    phases: T.plan.phases,
    cue_level: Number($('#cueLevel').value) / 100,
    cue_sound: $('#cueSound').value,
  };
  if (T.style === 'user') {
    if (!T.songId) return toast('Upload a song and select it first.', true);
    body.music_id = T.songId;
    $('#genMsg').textContent = 'Time-stretching your song to the step tempo… (about 10–30 s)';
  } else {
    body.style = T.style;
    $('#genMsg').textContent = 'Composing your session…';
  }
  $('#genLoading').hidden = false; $('#generateBtn').disabled = true;
  try {
    T.session = await api('/api/therapy/generate', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
    showPlayer();
  } catch (e) { toast(e.message, true); } finally {
    $('#genLoading').hidden = true; $('#generateBtn').disabled = false;
  }
});

function showPlayer() {
  const s = T.session;
  $('#player').hidden = false;
  const audio = $('#audio');
  audio.src = s.audio_url;
  $('#downloadBtn').href = s.audio_url;
  $('#playerPhases').innerHTML = phaseBarHTML(s.phases) + '<div class="playhead" id="playhead"></div>';
  let info = `${fmt(s.duration_s / 60, 1)} min · ${s.beats.length} step cues`;
  if (s.info.source_bpm) info += ` · song tempo ${fmt(s.info.source_bpm, 0)} BPM`;
  if (s.info.style === 'user_music' && !s.info.beat_detected) info += ' · no steady beat found, cue only';
  $('#trackInfo').textContent = info;
  $('#nowBpm').textContent = Math.round(s.phases[0].bpm);
  $('#nowPhase').textContent = 'Press play and walk to the beat';
  $('#player').scrollIntoView({ behavior: 'smooth', block: 'center' });
  audio.play().catch(() => {});
}

// beat-synchronous footstep animation
function findBeat(beats, t) {
  let lo = 0, hi = beats.length - 1, ans = -1;
  while (lo <= hi) { const m = (lo + hi) >> 1; if (beats[m] <= t) { ans = m; lo = m + 1; } else hi = m - 1; }
  return ans;
}
(function animate() {
  const s = T.session, audio = $('#audio');
  if (s && !audio.paused) {
    const t = audio.currentTime;
    const i = findBeat(s.beats, t);
    const on = i >= 0 && t - s.beats[i] < 0.16;
    $('#footL').classList.toggle('on', on && i % 2 === 0);
    $('#footR').classList.toggle('on', on && i % 2 === 1);
    if (i >= 0) $('#nowBpm').textContent = Math.round(s.beat_bpm[i]);
    let acc = 0;
    for (const p of s.phases) {
      acc += p.seconds;
      if (t < acc || p === s.phases[s.phases.length - 1]) { $('#nowPhase').textContent = `${p.name} phase`; break; }
    }
    const ph = $('#playhead');
    if (ph) ph.style.left = `${Math.min(100, (t / s.duration_s) * 100)}%`;
  }
  requestAnimationFrame(animate);
})();

// ------------------------------------------------------------------ live metronome (Web Audio)
const M = { ctx: null, running: false, bpm: 100, next: 0, beat: 0, timer: null };
function setMetroBpm(v) { M.bpm = Number(v); $('#metroBpmVal').textContent = M.bpm; }
$('#metroBpm').addEventListener('input', (e) => setMetroBpm(e.target.value));

function scheduleClick(time, left) {
  const osc = M.ctx.createOscillator(), gain = M.ctx.createGain();
  osc.frequency.value = left ? 1700 : 1250;
  gain.gain.setValueAtTime(0.0001, time);
  gain.gain.exponentialRampToValueAtTime(0.9, time + 0.002);
  gain.gain.exponentialRampToValueAtTime(0.0001, time + 0.05);
  osc.connect(gain).connect(M.ctx.destination);
  osc.start(time); osc.stop(time + 0.06);
  const delay = Math.max(0, (time - M.ctx.currentTime) * 1000);
  setTimeout(() => {
    const dot = left ? $('#dotL') : $('#dotR');
    dot.classList.add('on'); setTimeout(() => dot.classList.remove('on'), 120);
  }, delay);
}
function scheduler() {
  while (M.next < M.ctx.currentTime + 0.12) {
    scheduleClick(M.next, M.beat % 2 === 0);
    M.next += 60 / M.bpm; M.beat++;
  }
}
$('#metroBtn').addEventListener('click', () => {
  if (!M.ctx) M.ctx = new (window.AudioContext || window.webkitAudioContext)();
  if (M.running) {
    clearInterval(M.timer); M.running = false; $('#metroBtn').textContent = '▶ Start';
  } else {
    M.ctx.resume(); M.next = M.ctx.currentTime + 0.05; M.beat = 0;
    M.timer = setInterval(scheduler, 25); M.running = true; $('#metroBtn').textContent = '■ Stop';
  }
});
