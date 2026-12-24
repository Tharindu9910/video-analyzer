/* Video Analyzer frontend. Vanilla ES2020, no build step, no dependencies.
 *
 * Flow: POST /analyze -> 202 {job_id} -> poll GET /jobs/{id} every second ->
 * on a terminal status, GET /jobs/{id}/result.
 *
 * Two things here are deliberate and easy to "fix" wrongly:
 *
 *  1. The bar is INDETERMINATE while a stage is running. The API does report a
 *     numeric `progress`, but during `generating` it is generation_tokens/max_tokens
 *     — which sits at 0 for the first ~20 s (prefill, no hook to observe it) and
 *     then stops early at whatever fraction the model happened to finish on. A bar
 *     that crawls to 30% and jumps to done is worse than one that admits it does not
 *     know. What IS honest is which of the five stages we are in, so that is the
 *     stepper. PLAN.md M7: "Do not fake a percentage."
 *  2. A result that did not validate is rendered, not swallowed. See renderPartial.
 */

'use strict';

const POLL_MS = 1000;
// Mirrors backend.engine.STAGES. `expressions` is the whole second pass — its own
// sampling, encoding and generation — reported as one step.
const STAGES = ['sampling', 'encoding', 'generating', 'parsing', 'expressions'];

const $ = (id) => document.getElementById(id);

const el = {
  drop: $('drop'), file: $('file'), browse: $('browse'),
  dropLimits: $('drop-limits'), dropError: $('drop-error'),
  paneDrop: $('pane-drop'), paneWork: $('pane-work'),
  allFrames: $('all-frames'), allFramesNote: $('all-frames-note'),
  unrestricted: $('unrestricted'), unrestrictedNote: $('unrestricted-note'),
  cost: $('cost'), costLine: $('cost-line'), costSub: $('cost-sub'),
  costGo: $('cost-go'), costCancel: $('cost-cancel'),
  preview: $('preview'), filename: $('filename'), plan: $('plan'),
  stages: $('stages'), barTrack: $('bar-track'),
  statusText: $('status-text'), elapsed: $('elapsed'), hint: $('hint'),
  again: $('again'), jobError: $('job-error'), partial: $('partial'),
  resultCard: $('result-card'), metric: $('metric'),
  summary: $('r-summary'), stats: $('r-stats'), facts: $('r-facts'),
  actions: $('r-actions'), people: $('r-people'), peopleCount: $('r-people-count'),
  objects: $('r-objects'), ocr: $('r-ocr'),
  bActions: $('b-actions'), bPeople: $('b-people'), bObjects: $('b-objects'), bOcr: $('b-ocr'),
  exprCard: $('expr-card'), exprStatus: $('expr-status'), exprFaces: $('expr-faces'),
  exprTimeline: $('expr-timeline'), exprOverall: $('expr-overall'),
  rawCard: $('raw-card'), rawLabel: $('raw-label'), raw: $('raw'), copy: $('copy'),
  run: $('r-run'),
  healthDot: $('health-dot'), healthText: $('health-text'),
};

// Expression -> valence tier, for the badge/timeline swatch. A fixed, small
// mapping rather than one hue per expression: the text label is always what
// identifies the expression (dataviz: "identity is never color-alone"), so the
// swatch only needs to carry how much attention it deserves, in four steps that
// double as the status palette already used for job state elsewhere on the page.
const EXPRESSION_TIER = {
  happy: 'good', focused: 'good',
  surprised: 'warning', confused: 'warning',
  sad: 'serious', disgusted: 'serious', pained: 'serious',
  angry: 'critical', fearful: 'critical',
  neutral: 'muted', unknown: 'muted',
};
function tierFor(expr) { return EXPRESSION_TIER[expr] || 'muted'; }

let limits = { max_upload_mb: 200, max_duration_s: 60 };
let sampling = { target_fps: 1, max_frames: 24, all_frames: false, max_edge: 560 };
// The M10 cap set, replaced from /health. `hard_max_vision_tokens` is the wall the
// switch does NOT move — kept here so the note can say so with the real number.
let unrestricted = {
  default: false, max_upload_mb: 4000, max_duration_s: 600, max_edge: 1288,
  max_vision_tokens: 119808, hard_max_vision_tokens: 119808,
  decoder_max_frames: 768, confirm_above_vision_tokens: 16384,
};
let poller = null;
let previewUrl = null;
let currentPlan = null;
// The file waiting behind the confirm panel, if any.
let pending = null;

// --- health -----------------------------------------------------------------

async function checkHealth() {
  try {
    const r = await fetch('/health');
    const h = await r.json();
    if (h.limits) limits = h.limits;
    if (h.unrestricted) {
      unrestricted = h.unrestricted;
      // Same reasoning as the frame switch below: follow the server default rather
      // than starting off and silently contradicting VA_UNRESTRICTED.
      el.unrestricted.checked = !!unrestricted.default;
    }
    if (h.sampling) {
      sampling = h.sampling;
      // The switch follows the server default, so VA_ALL_FRAMES is not silently
      // contradicted by a checkbox that always starts off.
      el.allFrames.checked = !!sampling.all_frames;
    }
    describeFrames();
    const ready = h.model_loaded && h.ffmpeg;
    el.healthDot.className = 'dot ' + (ready ? 'ok' : 'bad');
    el.healthText.textContent = !h.ffmpeg ? 'ffmpeg missing'
      : h.model_loaded ? 'model ready' : 'model loading…';
    if (!h.model_loaded) setTimeout(checkHealth, 2000);
  } catch {
    el.healthDot.className = 'dot bad';
    el.healthText.textContent = 'server unreachable';
  }
}

// --- the two switches -------------------------------------------------------

// Whichever cap set the current switch positions select. Both the prechecks and
// the copy read from this, so the UI can never quote a limit the server is not
// actually applying to this request.
function caps() {
  return el.unrestricted.checked
    ? { max_upload_mb: unrestricted.max_upload_mb,
        max_duration_s: unrestricted.max_duration_s,
        max_edge: unrestricted.max_edge }
    : { max_upload_mb: limits.max_upload_mb,
        max_duration_s: limits.max_duration_s,
        max_edge: sampling.max_edge };
}

// Says what each switch does in the terms that matter — how many frames, how big
// they are, and how long the wait becomes — instead of "enable full frame mode".
function describeFrames() {
  const c = caps();
  el.dropLimits.textContent =
    `MP4, MOV, WebM and friends · up to ${fmtMb(c.max_upload_mb)} and ` +
    `${Math.round(c.max_duration_s)} seconds`;

  el.allFramesNote.textContent = el.allFrames.checked
    ? 'Every frame goes to the model. Far more detail on fast movement and short ' +
      'actions, and much slower — minutes, not seconds. Clips over ' +
      `${unrestricted.decoder_max_frames} frames are rejected, because past that ` +
      'the decoder quietly samples instead — which is what this switch turns off.'
    : `Sampled at ${sampling.target_fps} frame per second, up to ${sampling.max_frames} ` +
      'frames spread across the whole clip. Fast enough for most videos.';

  // Deliberately states what it does NOT lift. "Skip all limits" that still
  // rejects things is only confusing if the copy pretended otherwise.
  el.unrestrictedNote.textContent = el.unrestricted.checked
    ? `Caps lifted: frames up to ${c.max_edge} px instead of ${sampling.max_edge} ` +
      `(better with small on-screen text), clips up to ${Math.round(c.max_duration_s)} s, ` +
      'and no budget below what the model can actually read. Expect minutes and a ' +
      'hot machine. Still enforced: the model reads ' +
      `${fmtInt(unrestricted.hard_max_vision_tokens)} tokens at most, and resolution ` +
      'and frame count share that — both maxed at once is refused.'
    : `Standard caps: ${sampling.max_edge} px frames, ` +
      `${Math.round(limits.max_duration_s)} s clips, ` +
      `${fmtInt(sampling.max_vision_tokens)} tokens. Tuned to finish in under a minute.`;

  el.unrestricted.closest('.option').classList.toggle('hot', el.unrestricted.checked);
}

el.allFrames.addEventListener('change', describeFrames);
el.unrestricted.addEventListener('change', describeFrames);

// --- picking a file ---------------------------------------------------------

el.browse.addEventListener('click', (e) => { e.stopPropagation(); el.file.click(); });
el.drop.addEventListener('click', () => el.file.click());
el.drop.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); el.file.click(); }
});
el.file.addEventListener('change', () => {
  if (el.file.files.length) submit(el.file.files[0]);
});

['dragenter', 'dragover'].forEach((t) =>
  el.drop.addEventListener(t, (e) => { e.preventDefault(); el.drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((t) =>
  el.drop.addEventListener(t, (e) => { e.preventDefault(); el.drop.classList.remove('over'); }));

el.drop.addEventListener('drop', (e) => {
  const f = e.dataTransfer.files[0];
  if (f) submit(f);
});

// The browser is allowed to say nothing at all about type — several containers come
// through with an empty `type`, and so does anything dropped from an odd source. Only
// a positive claim of something-that-is-not-video is rejected here. The server does
// not trust this check either: ffprobe is the authority, on both sides.
function precheck(file) {
  if (file.type && !file.type.startsWith('video/')) {
    return `That looks like a ${file.type} file, not a video.`;
  }
  const mb = file.size / (1024 * 1024);
  const c = caps();
  if (mb > c.max_upload_mb) {
    const hint = el.unrestricted.checked ? '' :
      ` Turning on "Unrestricted" raises it to ${fmtMb(unrestricted.max_upload_mb)}.`;
    return `That file is ${fmtMb(mb)}. The limit is ${fmtMb(c.max_upload_mb)}.${hint}`;
  }
  if (file.size === 0) return 'That file is empty.';
  return null;
}

// --- the cost confirmation --------------------------------------------------

// A dry run: the server saves, probes and plans the real file, then throws it away
// and reports what it would have cost. Not an estimate of the plan — it IS the
// plan, so the numbers shown here cannot disagree with the run they start.
async function dryRun(file) {
  const body = formFor(file);
  body.append('dry_run', 'true');
  const res = await fetch('/analyze', { method: 'POST', body });
  return { res, data: await res.json() };
}

function formFor(file) {
  const body = new FormData();
  body.append('file', file, file.name);
  body.append('all_frames', el.allFrames.checked ? 'true' : 'false');
  body.append('unrestricted', el.unrestricted.checked ? 'true' : 'false');
  return body;
}

function showCost(file, data) {
  pending = file;
  const p = data.sampling;
  el.costLine.textContent =
    `${fmtInt(p.n_frames)} frames at ${p.width}×${p.height} · ` +
    `${fmtInt(p.vision_tokens)} vision tokens · roughly ${fmtDuration(data.estimated_s)}`;
  el.costSub.textContent =
    'That is a sustained load on a fanless machine: it will get hot, slow down part ' +
    'way through, and make everything else sluggish while it runs. Nothing is ' +
    'damaged by it.';
  el.cost.hidden = false;
  el.costGo.focus();
}

function hideCost() {
  pending = null;
  el.cost.hidden = true;
  // Cleared so that picking the SAME file again still fires a change event. Without
  // this, cancelling and re-choosing the file looks like the page has frozen.
  el.file.value = '';
}

el.costCancel.addEventListener('click', hideCost);
el.costGo.addEventListener('click', () => {
  const file = pending;
  hideCost();
  if (file) start(file);
});

// --- submit + poll ----------------------------------------------------------

async function submit(file) {
  hide(el.dropError);
  hideCost();
  const bad = precheck(file);
  if (bad) return showError(el.dropError, 'This file was not sent', bad);

  // The sampled default is seconds and needs no ceremony — it goes straight to the
  // run. Anything that could be a long, hot job is priced first. The server decides
  // which is which (`confirm`), so the threshold lives in one place.
  if (!el.allFrames.checked && !el.unrestricted.checked) return start(file);

  let probe;
  try {
    probe = await dryRun(file);
  } catch (err) {
    return showError(el.dropError, 'Could not reach the server', String(err));
  }
  if (!probe.res.ok) {
    // A rejection found before any waiting — show it on the drop pane, where the
    // switches that would fix it are still on screen.
    const e = probe.data.error || {};
    return showError(el.dropError, rejectionTitle(e.code), e.message || 'No detail given.');
  }
  if (!probe.data.confirm) return start(file);
  showCost(file, probe.data);
}

async function start(file) {
  hide(el.dropError);
  showPreview(file);
  reset();
  el.paneDrop.hidden = true;
  el.paneWork.hidden = false;
  setStatus('uploading', null);

  let res, data;
  try {
    res = await fetch('/analyze', { method: 'POST', body: formFor(file) });
    data = await res.json();
  } catch (err) {
    return failWith('Could not reach the server', String(err));
  }

  if (!res.ok) {
    const e = data.error || {};
    // The server rejected it. Its message is written to be read, so show it as is.
    return failWith(rejectionTitle(e.code), e.message || 'No detail given.', e.code);
  }

  showPlan(data.sampling);
  setStatus('queued', data.queue_position);
  poller = setInterval(() => poll(data.job_id), POLL_MS);
  poll(data.job_id);
}

async function poll(jobId) {
  let job;
  try {
    const r = await fetch(`/jobs/${jobId}`);
    job = await r.json();
    if (!r.ok) throw new Error((job.error && job.error.message) || r.statusText);
  } catch (err) {
    stopPolling();
    return failWith('Lost track of the job', String(err));
  }

  setStatus(job.status, job.queue_position, job.elapsed_s);

  if (job.status === 'failed') {
    stopPolling();
    const e = job.error || {};
    return failWith('Analysis failed', e.message || 'No detail given.', e.code);
  }
  if (job.status === 'done') {
    stopPolling();
    loadResult(jobId);
  }
}

function stopPolling() {
  if (poller) { clearInterval(poller); poller = null; }
  el.again.hidden = false;
}

async function loadResult(jobId) {
  let res, body;
  try {
    res = await fetch(`/jobs/${jobId}/result`);
    body = await res.json();
  } catch (err) {
    return failWith('Could not read the result', String(err));
  }

  // 422 with a payload is the "generated, but did not validate" case — the payload
  // is still a full result record, raw text and all. 422 with only an `error` block
  // is a genuine failure.
  if (!res.ok && !body.raw_text) {
    const e = body.error || {};
    return failWith('Could not read the result', e.message || res.statusText, e.code);
  }

  renderRaw(body);
  // Independent of whether the main analysis validated: the face pass is a
  // separate generation over its own frames and CLAUDE.md requires it be shown
  // whenever it produced something, not folded into the main pass's fate.
  renderExpressions(body);
  if (body.status === 'ok' && body.analysis) {
    renderAnalysis(body);
  } else {
    renderPartial(body);
  }
}

// --- rendering --------------------------------------------------------------

function renderAnalysis(body) {
  const a = body.analysis;
  const c = a.confidence || {};

  el.summary.textContent = a.summary;

  renderStats(a, body);

  el.facts.replaceChildren();
  fact('Location', a.location);
  fact('Setting', a.location_type);
  fact('Environment', a.environment);
  factChips('Mood', a.mood, c.mood);
  fact('Weather', prettyEnum(a.weather), c.weather);
  fact('Camera', prettyEnum(a.camera_movement), c.camera_movement);

  fill(el.actions, el.bActions, a.actions, (t) => text('li', t));
  fill(el.objects, el.bObjects, a.objects, (o) => {
    const li = text('li', o.label);
    if (o.count != null) li.appendChild(text('span', `×${o.count}`, 'n'));
    return li;
  });
  fill(el.ocr, el.bOcr, a.ocr, (t) => text('li', t));

  el.peopleCount.textContent = `(${a.people_count})`;
  fill(el.people, el.bPeople, a.people, (p) => {
    const li = document.createElement('li');
    li.appendChild(text('div', p.description, 'who'));
    li.appendChild(text('div', p.activity, 'what'));
    if (p.clothing && p.clothing.length) {
      li.appendChild(text('div', 'wearing ' + p.clothing.join(', '), 'wear'));
    }
    return li;
  });

  renderMetric(body.engine);
  el.resultCard.hidden = false;
}

// A grammar-constrained model cannot emit free-form garbage, but it can be cut off
// mid-object when it hits the token limit — a valid JSON *prefix* that Pydantic
// rejects. That is what this renders. Never a blank screen: the raw text below is
// usually perfectly readable and often answers the question anyway.
function renderPartial(body) {
  const truncated = body.engine && body.engine.finish_reason === 'length';
  el.partial.replaceChildren(
    text('strong', truncated
      ? 'The model ran out of room before finishing'
      : 'The model’s output did not match the schema'),
    text('span', truncated
      ? `Generation hit the token limit after ${body.engine.generation_tokens} tokens, so ` +
        'the JSON is cut off mid-object and could not be validated. What it did produce ' +
        'is below. Raising VA_MAX_TOKENS and re-running usually fixes it.'
      : 'Decoding is schema-constrained, so this should not happen — it is worth ' +
        'investigating rather than retrying. The full text is below.'),
  );
  if (body.parse_error) {
    el.partial.appendChild(document.createElement('br'));
    el.partial.appendChild(text('code', body.parse_error));
  }
  el.partial.hidden = false;
  el.rawCard.open = true;
  // The job itself finished, so the bar stays green — but "done" on its own next to
  // a warning card reads as if everything worked.
  el.statusText.textContent = 'done — output did not validate';
}

// --- faces & expressions (M9) ------------------------------------------------
//
// Independent of the main analysis's fate (see loadResult) -- shown whenever the
// face pass produced something, and told honestly when it did not:
// `faces_visible: false` is a correct answer, not a failure, and gets its own
// message rather than reading as an empty section.

function renderExpressions(body) {
  const x = body.expressions;
  el.exprStatus.replaceChildren();
  el.exprFaces.replaceChildren();
  el.exprTimeline.replaceChildren();
  el.exprOverall.hidden = true;
  el.exprOverall.textContent = '';

  if (!x) { el.exprCard.hidden = true; return; }
  el.exprCard.hidden = false;

  if (x.status !== 'ok') {
    const label = {
      failed: 'The expression pass failed.',
      invalid: 'The expression pass produced output that did not match the schema.',
      skipped: 'The expression pass was skipped for this run (VA_FACE_PASS is off).',
    }[x.status] || `Expression pass status: ${x.status}`;
    el.exprStatus.appendChild(text('p', label, 'expr-note'));
    if (x.error) el.exprStatus.appendChild(text('p', x.error, 'expr-note'));
    return;
  }

  const a = x.analysis;
  if (!a || !a.faces_visible || !a.faces.length) {
    el.exprStatus.appendChild(text('p', 'No legible face was found in this clip.', 'expr-empty'));
    if (a && a.overall) showOverall(a.overall);
    return;
  }

  a.faces.forEach((f) => el.exprFaces.appendChild(faceCard(f)));
  renderTimeline(a.timeline, x.sampling || {});
  if (a.overall) showOverall(a.overall);
}

function showOverall(t) {
  el.exprOverall.textContent = t;
  el.exprOverall.hidden = false;
}

function faceCard(f) {
  const card = document.createElement('div');
  card.className = 'expr-face';

  const head = document.createElement('div');
  head.className = 'expr-face-head';
  head.appendChild(text('span', `Face ${f.face_id}`, 'expr-face-id'));
  head.appendChild(text('span', f.position, 'expr-face-pos'));
  card.appendChild(head);

  const badges = document.createElement('div');
  badges.className = 'expr-badges';
  badges.appendChild(expressionBadge(f.dominant_expression));
  if (f.secondary_expression && f.secondary_expression !== f.dominant_expression) {
    badges.appendChild(text('span', 'then', 'badge-then'));
    badges.appendChild(expressionBadge(f.secondary_expression, true));
  }
  card.appendChild(badges);

  card.appendChild(meterRow('Intensity', f.intensity));
  card.appendChild(meterRow('Confidence', f.confidence));

  if (f.description) card.appendChild(text('p', f.description, 'expr-desc'));

  const tags = document.createElement('div');
  tags.className = 'expr-tags';
  tags.appendChild(tagPair('Pose', prettyEnum(f.head_pose)));
  tags.appendChild(tagPair('Gaze', prettyEnum(f.gaze)));
  card.appendChild(tags);

  if (f.cues && f.cues.length) {
    const cues = document.createElement('ul');
    cues.className = 'expr-cues';
    f.cues.forEach((cue) => {
      const li = document.createElement('li');
      li.appendChild(text('b', `${cue.region}: `));
      li.appendChild(document.createTextNode(cue.observation));
      cues.appendChild(li);
    });
    card.appendChild(cues);
  }

  if (f.notes) card.appendChild(text('p', f.notes, 'expr-notes'));
  return card;
}

function expressionBadge(expr, secondary) {
  const b = document.createElement('span');
  b.className = 'badge' + (secondary ? ' secondary' : '');
  const dot = document.createElement('span');
  dot.className = `dot tier-${tierFor(expr)}`;
  b.appendChild(dot);
  b.appendChild(document.createTextNode(prettyEnum(expr)));
  return b;
}

function meterRow(label, value) {
  const row = document.createElement('div');
  row.className = 'meter-row';
  row.appendChild(text('span', label, 'meter-label'));
  const meter = document.createElement('span');
  meter.className = 'meter';
  meter.appendChild(meterFill(value));
  row.appendChild(meter);
  row.appendChild(text('span', `${Math.round((value || 0) * 100)}%`, 'meter-pct'));
  return row;
}

function tagPair(label, value) {
  const span = document.createElement('span');
  span.appendChild(document.createTextNode(`${label}: `));
  span.appendChild(text('b', value));
  return span;
}

// One track per face id present in the timeline, markers placed by frame ordinal
// (CLAUDE.md: `frame` is an ordinal, not seconds -- divide by `effective_fps` to
// place it in time). No connecting line between markers: expression is
// categorical, not a magnitude that interpolates between two frames.
function renderTimeline(timeline, sampling) {
  if (!timeline || !timeline.length) return;
  const fps = sampling.effective_fps || 0;
  const lastFrame = Math.max(
    (sampling.n_frames || 1) - 1,
    ...timeline.map((m) => m.frame),
    1,
  );

  const byFace = new Map();
  timeline.forEach((m) => {
    if (!byFace.has(m.face_id)) byFace.set(m.face_id, []);
    byFace.get(m.face_id).push(m);
  });
  const faceIds = [...byFace.keys()].sort((a, b) => a - b);

  faceIds.forEach((faceId) => {
    const moments = byFace.get(faceId).slice().sort((a, b) => a.frame - b.frame);

    const row = document.createElement('div');
    row.className = 'expr-track-row';
    row.appendChild(text(
      'div',
      faceIds.length > 1 ? `Face ${faceId} — expression over time` : 'Expression over time',
      'expr-track-label',
    ));

    const track = document.createElement('div');
    track.className = 'expr-track';
    moments.forEach((m) => {
      const pct = lastFrame > 0 ? (m.frame / lastFrame) * 100 : 0;
      track.appendChild(timelineMarker(m, pct, fps));
    });
    row.appendChild(track);

    const ends = document.createElement('div');
    ends.className = 'expr-track-ends';
    ends.appendChild(text('span', fmtClock(0)));
    ends.appendChild(text('span', fps ? fmtClock(lastFrame / fps) : `frame ${lastFrame}`));
    row.appendChild(ends);

    el.exprTimeline.appendChild(row);
  });
}

function timelineMarker(m, pct, fps) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'expr-marker';
  btn.style.left = `${pct}%`;

  const dot = document.createElement('span');
  dot.className = `dot tier-${tierFor(m.expression)}`;
  btn.appendChild(dot);

  const when = fps ? fmtClock(m.frame / fps) : `frame ${m.frame}`;
  // Reachable without hover too: the full sentence lives in the accessible name,
  // not just the hover tooltip (dataviz: "tooltips enhance, they never gate").
  btn.setAttribute('aria-label', `${when} — ${prettyEnum(m.expression)}: ${m.change}`);
  btn.addEventListener('pointerenter', () => showTip(btn, when, `${prettyEnum(m.expression)} — ${m.change}`));
  btn.addEventListener('focus', () => showTip(btn, when, `${prettyEnum(m.expression)} — ${m.change}`));
  btn.addEventListener('pointerleave', hideTip);
  btn.addEventListener('blur', hideTip);
  return btn;
}

let tipEl = null;
function showTip(target, value, sub) {
  hideTip();
  tipEl = document.createElement('div');
  tipEl.className = 'expr-tooltip';
  tipEl.appendChild(text('div', value, 'tt-value'));
  tipEl.appendChild(text('div', sub, 'tt-sub'));
  document.body.appendChild(tipEl);
  const target_ = target.getBoundingClientRect();
  const tip = tipEl.getBoundingClientRect();
  let left = target_.left + target_.width / 2 - tip.width / 2;
  left = Math.max(8, Math.min(left, window.innerWidth - tip.width - 8));
  tipEl.style.left = `${left}px`;
  tipEl.style.top = `${Math.max(8, target_.top - tip.height - 8)}px`;
}
function hideTip() {
  if (tipEl) { tipEl.remove(); tipEl = null; }
}

function fmtClock(s) {
  s = Math.max(0, s || 0);
  const m = Math.floor(s / 60);
  const sec = Math.floor(s % 60);
  return `${m}:${String(sec).padStart(2, '0')}`;
}

function renderMetric(engine) {
  if (!engine || engine.scored_fields == null) { el.metric.textContent = ''; return; }
  const total = engine.scored_fields;
  const missing = (engine.unknown_fields || []).length;
  const answered = total - missing;
  el.metric.textContent = `${answered} of ${total} fields answered`;
  el.metric.classList.toggle('low', answered < total * 0.75);
  el.metric.title = missing
    ? `Came back "unknown" or empty: ${engine.unknown_fields.join(', ')}`
    : 'Every scored field came back with a real answer.';
}

function renderRaw(body) {
  let pretty = body.analysis
    ? JSON.stringify(body.analysis, null, 2)
    : (body.raw_text || '(nothing)');

  // The second pass's output belongs here too — and on the `invalid` path this is
  // the only place its raw text is visible at all, which is the whole point of
  // keeping it (CLAUDE.md hard rule 6).
  const x = body.expressions;
  if (x && x.status === 'ok' && x.analysis) {
    pretty += '\n\n// advanced expression analysis\n' +
      JSON.stringify(x.analysis, null, 2);
  } else if (x && x.status === 'invalid') {
    pretty += '\n\n// advanced expression analysis — did not validate\n' +
      (x.raw_text || '(nothing)');
  }

  el.raw.textContent = pretty;
  el.rawLabel.textContent = body.analysis ? 'Raw JSON' : 'Raw model output (unvalidated)';

  const e = body.engine || {};
  el.run.replaceChildren();
  runFact('Analyzed in', `${(body.duration_s || 0).toFixed(1)} s`);
  if (e.n_frames) {
    const how = e.all_frames ? 'every frame'
      : e.effective_fps ? `${(+e.effective_fps).toFixed(2)} fps` : null;
    runFact('Frames',
      `${e.n_frames} at ${(e.frame_size || []).join('×')}` + (how ? ` · ${how}` : ''));
  }
  if (e.vision_tokens) runFact('Vision tokens', e.vision_tokens.toLocaleString());
  if (e.generation_tokens) {
    runFact('Generated', `${e.generation_tokens} tokens (${e.finish_reason})`);
  }
  if (e.peak_memory_gb) runFact('Peak memory', `${e.peak_memory_gb} GB`);

  if (x) {
    const xs = x.sampling || {}, xe = x.engine || {};
    runFact('Expressions', x.status === 'ok'
      ? `${xe.face_count} face${xe.face_count === 1 ? '' : 's'} · ` +
        `${xs.n_frames} frames at ${(xs.frame_size || []).join('×')} · ` +
        `${xe.generation_tokens} tokens`
      : x.status);
    if (x.prompt_version) runFact('Expression prompt', x.prompt_version);
    // Recorded rather than corrected, so a timeline the model got slightly wrong is
    // visible as such instead of silently trimmed.
    if (xe.timeline_out_of_range) {
      runFact('Timeline out of range', `${xe.timeline_out_of_range} entries`);
    }
    if (xe.unknown_face_ids && xe.unknown_face_ids.length) {
      runFact('Unlisted face ids', xe.unknown_face_ids.join(', '));
    }
    if (xe.face_count_mismatch) {
      runFact('Face count mismatch', `reported ${xe.face_count}, listed differently`);
    }
    if (xe.duplicate_face_ids && xe.duplicate_face_ids.length) {
      runFact('Duplicate face ids', xe.duplicate_face_ids.join(', '));
    }
  }

  runFact('Prompt', body.prompt_version || '?');
  runFact('Schema', `v${body.schema_version}`);

  el.rawCard.hidden = false;
}

el.copy.addEventListener('click', async (e) => {
  e.preventDefault();
  e.stopPropagation();          // or the <summary> toggles the panel shut
  try {
    await navigator.clipboard.writeText(el.raw.textContent);
    el.copy.textContent = 'Copied';
  } catch {
    el.copy.textContent = 'Copy failed';
  }
  setTimeout(() => { el.copy.textContent = 'Copy'; }, 1400);
});

// --- status line ------------------------------------------------------------

function setStatus(status, queuePosition, elapsedS) {
  const idx = STAGES.indexOf(status);
  const finished = status === 'done' || status === 'failed';

  el.stages.replaceChildren(...STAGES.map((name, i) => {
    const d = text('div', name, 'stage');
    if (status === 'done' || (idx >= 0 && i < idx)) d.classList.add('done');
    else if (i === idx) d.classList.add('now');
    return d;
  }));

  el.barTrack.className = 'bar-track'
    + (status === 'failed' ? ' failed' : status === 'done' ? ' settled' : ' indeterminate');

  el.statusText.textContent =
    status === 'uploading' ? 'uploading…' :
    status === 'queued' ? (queuePosition ? `queued — ${queuePosition} ahead` : 'queued') :
    status === 'done' ? 'done' :
    status === 'failed' ? 'failed' :
    status + '…';

  el.elapsed.textContent = elapsedS != null && elapsedS > 0 ? `${elapsedS.toFixed(1)}s` : '';
  el.hint.textContent = finished ? '' : hintFor(status);
}

// The `generating` hint exists to explain a bar that sits still while the model
// reads the frames. With every frame sent that pause is minutes rather than
// seconds, and the number is the reassurance — "20 s" would read as a stall.
function hintFor(status) {
  if (status === 'generating' && currentPlan && currentPlan.all_frames) {
    return `Reading all ${currentPlan.n_frames} frames before any text appears. ` +
      'This is the slow part and it can take several minutes.';
  }
  return HINTS[status] || '';
}

const HINTS = {
  queued: 'One analysis runs at a time.',
  sampling: 'Decoding and rescaling frames with ffmpeg.',
  encoding: 'Building the video tensor.',
  // Says out loud what the bar cannot show. See NOTES.md "For M7".
  generating: 'The first ~20 s is the model reading the frames, before any text appears.',
  parsing: 'Validating the JSON against the schema.',
  // Says why the wait roughly doubled. Without this the last stage looks like a hang.
  expressions: 'A second pass over the faces, at a higher resolution. Same length ' +
    'again as everything before it.',
};

// --- helpers ----------------------------------------------------------------

function showPreview(file) {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  el.preview.hidden = false;
  el.preview.src = previewUrl;
  el.filename.textContent = `${file.name} · ${fmtMb(file.size / (1024 * 1024))}`;
}

// What the server decided to send the model, shown while it is happening rather than
// only in the run facts afterwards — the frame count is the whole reason the wait is
// what it is.
function showPlan(p) {
  currentPlan = p || null;
  if (!p) { el.plan.textContent = ''; el.plan.className = 'plan'; return; }
  el.plan.textContent =
    `${p.n_frames} frames at ${p.width}×${p.height} · ` +
    `${p.vision_tokens.toLocaleString()} vision tokens` +
    (p.all_frames ? ' · every frame' : '');
  el.plan.className = 'plan' + (p.all_frames ? ' heavy' : '');
}

// Something that got past the client-side check but is not a video the browser can
// play — the same file the server is about to reject. A black rectangle beside the
// rejection message helps nobody; the filename stays.
el.preview.addEventListener('error', () => { el.preview.hidden = true; });

function reset() {
  hide(el.jobError); hide(el.partial);
  showPlan(null);
  el.resultCard.hidden = true;
  el.exprCard.hidden = true;
  hideTip();
  el.rawCard.hidden = true;
  el.rawCard.open = false;
  el.again.hidden = true;
}

// Everything that goes wrong after the file was accepted — a server rejection, a
// failed analysis, an unreachable server — lands here, beside the preview of the clip
// it happened to, with the "analyze another" button enabled by stopPolling().
// Client-side pre-check failures never reach this: they go to the drop zone instead,
// because there is no job to speak of yet.
function failWith(title, message, code) {
  stopPolling();
  el.barTrack.className = 'bar-track failed';
  el.statusText.textContent = 'failed';
  el.hint.textContent = '';
  showError(el.jobError, title, message, code);
}

function rejectionTitle(code) {
  return {
    too_large: 'That file is too big',
    too_long: 'That video is too long',
    too_short: 'That video is too short',
    too_many_frames: 'That is too many frames to send at once',
    // Two distinct walls, deliberately worded so it is clear which one can be
    // moved by a switch and which one cannot.
    over_budget: 'That is over the standard limit',
    over_context: 'That is more than the model can read at once',
    wrong_type: 'That is not a video',
    unreadable: 'That file could not be read as a video',
    no_video_stream: 'That file has no video in it',
    empty_file: 'That file is empty',
    model_not_loaded: 'The model is still loading',
    ffmpeg_missing: 'ffmpeg is not installed',
  }[code] || 'Upload rejected';
}

function showError(node, title, message, code) {
  node.replaceChildren(text('strong', title), text('span', message));
  if (code) { node.appendChild(document.createElement('br')); node.appendChild(text('code', code)); }
  node.hidden = false;
}

function hide(node) { node.hidden = true; node.replaceChildren(); }

function fact(label, value, confidence) {
  if (value == null || value === '') return;
  el.facts.appendChild(text('dt', label));
  const dd = document.createElement('dd');
  dd.appendChild(document.createTextNode(String(value)));
  if (typeof confidence === 'number') dd.appendChild(confidenceBadge(confidence));
  el.facts.appendChild(dd);
}

// `mood` is free text, not a list (schema.py: ShortText) -- the model tends to
// answer it as a comma-separated run ("angry, serious, surprised"). Splitting it
// into chips is presentation only; a single value with no comma still renders
// fine as one chip.
function factChips(label, value, confidence) {
  if (value == null || value === '') return;
  el.facts.appendChild(text('dt', label));
  const dd = document.createElement('dd');
  const parts = String(value).split(',').map((s) => s.trim()).filter(Boolean);
  const wrap = document.createElement('span');
  wrap.className = 'chip-row';
  (parts.length ? parts : [value]).forEach((p) => wrap.appendChild(text('span', p, 'chip')));
  dd.appendChild(wrap);
  if (typeof confidence === 'number') dd.appendChild(confidenceBadge(confidence));
  el.facts.appendChild(dd);
}

function confidenceBadge(confidence) {
  const pct = Math.round(confidence * 100);
  const c = document.createElement('span');
  c.className = 'conf' + (confidence < 0.5 ? ' lo' : '');
  c.title = 'Model self-reported confidence. Advisory only.';
  c.appendChild(document.createTextNode(`${pct}%`));
  const meter = document.createElement('span');
  meter.className = 'meter';
  meter.appendChild(meterFill(confidence));
  c.appendChild(meter);
  return c;
}

function meterFill(fraction) {
  const fill = document.createElement('span');
  fill.className = 'meter-fill';
  fill.style.width = `${Math.round(Math.max(0, Math.min(1, fraction || 0)) * 100)}%`;
  return fill;
}

// The at-a-glance row above the fact list -- how many of each kind of thing the
// model reported, so the reader knows what's below before reading it. Face count
// only appears once the expression pass has actually produced faces.
function renderStats(a, body) {
  const tiles = [
    ['People', a.people_count],
    ['Actions', (a.actions || []).length],
    ['Objects', (a.objects || []).length],
    ['On-screen text', (a.ocr || []).length],
  ];
  const x = body.expressions;
  if (x && x.status === 'ok' && x.analysis && x.analysis.faces_visible) {
    tiles.push(['Faces', x.analysis.face_count]);
  }
  el.stats.replaceChildren();
  tiles.forEach(([label, value]) => {
    const tile = document.createElement('div');
    tile.className = 'stat';
    tile.appendChild(text('div', String(value), 'stat-value'));
    tile.appendChild(text('div', label, 'stat-label'));
    el.stats.appendChild(tile);
  });
}

function runFact(label, value) {
  el.run.appendChild(text('dt', label));
  el.run.appendChild(text('dd', String(value)));
}

function fill(list, block, items, make) {
  list.replaceChildren();
  block.querySelectorAll('.empty').forEach((n) => n.remove());  // from a previous run
  if (!items || !items.length) {
    block.appendChild(text('p', 'none reported', 'empty'));
    return;
  }
  items.forEach((item) => list.appendChild(make(item)));
}

// textContent, never innerHTML: model output is untrusted text and goes straight
// into the page.
function text(tag, content, cls) {
  const n = document.createElement(tag);
  n.textContent = content;
  if (cls) n.className = cls;
  return n;
}

function prettyEnum(v) { return String(v).replace(/_/g, ' '); }
function fmtMb(mb) {
  if (mb >= 1000) return `${(mb / 1000).toFixed(1)} GB`;
  return mb >= 100 ? `${Math.round(mb)} MB` : `${mb.toFixed(1)} MB`;
}

function fmtInt(n) { return Number(n || 0).toLocaleString(); }

// Rounded hard on purpose: this is a linear fit off one machine, and "about 7
// minutes" is the decision the user needs. A false 6:47 would claim precision the
// number does not have.
function fmtDuration(s) {
  if (!s || s < 90) return `${Math.max(1, Math.round(s || 0))} seconds`;
  const mins = Math.round(s / 60);
  return `${mins} minute${mins === 1 ? '' : 's'}`;
}

el.again.addEventListener('click', () => {
  el.file.value = '';
  el.paneWork.hidden = true;
  el.paneDrop.hidden = false;
  hide(el.dropError);
  hideCost();
});

// Before /health answers, so the switch is never captionless — and it still reads
// correctly if the server is unreachable and the defaults are all we have.
describeFrames();
checkHealth();