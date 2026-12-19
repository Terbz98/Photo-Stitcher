// Seamline front end: screens, tray (drop / browse / camera), stitch job, result and download.
// API contract: P1/GUI_SPEC.md. Pure helpers live in logic.js (unit-tested with node).
import {
  isAccepted, isHeic, naturalSort, move, formatBytes, explainError, canStitch, stitchLabel, countLabel,
  downloadName, blendHelp, dropIndex, restoreCleared, roughNotice, MAX_PHOTOS,
} from './logic.js';
import { web } from './webapi.js';       // web version (GitHub Pages): answers /api/... in the page

const $ = (s) => document.querySelector(s);
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
const touch = matchMedia('(hover: none) and (pointer: coarse)');   // a phone or tablet
const EASE_OUT = 'cubic-bezier(0.23, 1, 0.32, 1)';
const POLL_MS = 400;
const MAX_UPLOADS = 3;                  // concurrent photo uploads
const DRAG_SLOP = 6;                    // px of movement before a press becomes a drag
const HOLD_MS = 250;                    // touch: hold this long to pick a photo up; a swipe scrolls the strip
const DEFAULT_FOV = 65;

const state = {
  items: [],                            // {key, name, size, blob, url, state, id, error, camera, fov}
  fovEdited: false,                     // the user typed a field of view: no longer filled in from the photos
  job: null,                            // {id, n, blend, started, timer, poll}
  pano: null,                           // {jobId, url, blob, info}
  cam: { stream: null, shots: 0, taken: 0, seq: 0 },   // taken: names camera_NN uniquely; seq: latest stream request
  starting: false,                      // a POST /api/jobs is in flight
  saving: false,                        // a save dialog or download is in progress
  cleared: null,                        // {items, timer}: the last Clear all, undoable for a few seconds
};
let nextKey = 1;
let dragging = false;

// ---------------------------------------------------------------- screens
const screens = ['home', 'camera', 'stitching', 'result', 'saved', 'failed'];
let current = 'home';

function show(name) {
  for (const s of screens) $('#screen-' + s).toggleAttribute('data-active', s === name);
  current = name;
  window.scrollTo(0, 0);
  const h = $('#screen-' + name).querySelector('h1, h2');
  if (h && name !== 'home') { h.tabIndex = -1; h.focus({ preventScroll: true }); }
}

// ---------------------------------------------------------------- toast
let toastTimer = 0;
function toast(text, action) {
  const t = $('#toast');
  clearTimeout(toastTimer);
  t.replaceChildren(document.createTextNode(text));
  if (action) {
    const b = document.createElement('button');
    b.className = 'link toast-action';
    b.textContent = action.label;
    b.addEventListener('click', () => { hideToast(); action.run(); });
    t.append(b);
  }
  if (t.hidden) {                       // enter from above; if already visible, just swap the text
    t.classList.add('out');
    t.hidden = false;
    requestAnimationFrame(() => requestAnimationFrame(() => t.classList.remove('out')));
  } else t.classList.remove('out');
  toastTimer = setTimeout(hideToast, action ? 6000 : 4500);
}
function hideToast() {
  const t = $('#toast');
  t.classList.add('out');
  toastTimer = setTimeout(() => { t.hidden = true; }, 200);
}

// ---------------------------------------------------------------- adding photos
function addFiles(files, { camera = false } = {}) {
  const heic = files.filter((f) => isHeic(f.name)).length;
  const other = files.filter((f) => !isAccepted(f.name) && !isHeic(f.name) && !f.name.startsWith('.')).length;
  const seen = new Set(state.items.map((i) => `${i.name}|${i.size}|${i.modified}`));
  let ok = files.filter((f) => isAccepted(f.name) && !seen.has(`${f.name}|${f.size}|${f.lastModified}`));
  const dupes = files.filter((f) => isAccepted(f.name)).length - ok.length;
  if (!camera) ok = naturalSort(ok);
  const over = Math.max(0, ok.length - (MAX_PHOTOS - state.items.length));
  if (over) ok = ok.slice(0, ok.length - over);
  const added = ok.map((f) => ({
    key: nextKey++, name: f.name, size: f.size, modified: f.lastModified, blob: f,
    url: URL.createObjectURL(f), state: 'uploading', id: null, error: '', camera,
  }));
  flip(() => { state.items.push(...added); renderHome(); }, added.map((i) => i.key));
  added.forEach(queueUpload);
  if (over) toast(`At most ${MAX_PHOTOS} photos at once: ${countLabel(over)} not added.`);
  else if (heic) toast(`${countLabel(heic)} in HEIC format skipped. On iPhone, set Camera › Formats › Most Compatible, or export as JPEG.`);
  else if (other) toast(`${countLabel(other)} skipped: only JPG, PNG, BMP, TIFF and WebP are supported.`);
  else if (dupes) toast(`${countLabel(dupes)} already added.`);
  else if (added.length && web.on && web.status === 'loading') {
    toast('Loading the stitcher. The first visit downloads about 30 MB.');
  }
  return added;
}

const uploadQueue = [];
let uploading = 0;
function queueUpload(item) { uploadQueue.push(item); pumpUploads(); }
function pumpUploads() {
  while (uploading < MAX_UPLOADS && uploadQueue.length) {
    const item = uploadQueue.shift();
    if (!state.items.includes(item)) continue;      // removed or cleared; an Undo queues it again
    uploading++;
    item.inFlight = true;
    upload(item).finally(() => { item.inFlight = false; uploading--; pumpUploads(); });
  }
}

async function upload(item) {
  try {
    const r = await fetch('/api/photos', {
      method: 'POST', body: item.blob,
      headers: { 'Content-Type': 'application/octet-stream', 'X-Filename': encodeURIComponent(item.name) },
    });
    const body = await r.json().catch(() => ({}));
    if (r.ok) Object.assign(item, { state: 'ready', id: body.id, width: body.width, height: body.height, fov: body.fov ?? null });
    else Object.assign(item, { state: 'error', error: body.error || `Upload failed (${r.status})`, short: 'Could not be read' });
  } catch {
    Object.assign(item, { state: 'error', error: 'Lost connection to Seamline (is app.py still running?)', short: 'Upload failed' });
  }
  if (state.items.includes(item)) renderHome();
}

function removeItem(item, { animate = true } = {}) {
  const li = thumbs.get(item.key);
  if (li?.contains(document.activeElement)) {      // keep focus in the tray, not on a removed element
    const i = state.items.indexOf(item);
    const next = state.items[i + 1] || state.items[i - 1];
    (next ? thumbFor(next) : $('#btn-browse')).focus();
  }
  const done = () => flip(() => {
    state.items = state.items.filter((i) => i !== item);
    URL.revokeObjectURL(item.url);
    renderHome();
    renderShots();
  });
  if (animate && li && !reduceMotion.matches) {
    li.animate([{ opacity: 1, transform: 'none' }, { opacity: 0, transform: 'scale(0.96)' }],
      { duration: 150, easing: EASE_OUT, fill: 'forwards' }).finished.then(done);
  } else done();
}

function forgetCleared() {
  const c = state.cleared;
  if (!c) return;
  clearTimeout(c.timer);
  for (const i of c.items) if (!state.items.includes(i)) URL.revokeObjectURL(i.url);
  state.cleared = null;
}

function clearAll() {
  forgetCleared();                      // only the latest Clear all can be undone
  const gone = state.items;
  state.items = [];
  const fov = state.fovEdited ? $('#fov').value : null;
  state.cleared = { items: gone, timer: setTimeout(forgetCleared, 7000) };
  renderHome();
  $('#btn-browse').focus();
  toast(`Removed ${countLabel(gone.length)}.`, {
    label: 'Undo',
    run: () => {
      if (!state.cleared || state.cleared.items !== gone) return;
      state.items = restoreCleared(state.items, gone);
      for (const i of state.items) if (i.state === 'uploading' && !i.inFlight && !uploadQueue.includes(i)) queueUpload(i);
      forgetCleared();
      if (fov !== null && !state.fovEdited) { $('#fov').value = fov; state.fovEdited = true; }
      renderHome();
    },
  });
}

// folders: walk dropped directory entries (one level of readEntries returns at most 100 at a time)
async function filesFromDrop(dt) {
  const entries = [...dt.items].map((i) => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
  if (!entries.length) return [...dt.files];
  const out = [];
  let failed = 0;
  const walk = async (entry) => {
    if (entry.name.startsWith('.')) return;
    try {
      if (entry.isFile) out.push(await new Promise((res, rej) => entry.file(res, rej)));
      else if (entry.isDirectory) {
        const reader = entry.createReader();
        for (;;) {
          const batch = await new Promise((res, rej) => reader.readEntries(res, rej));
          if (!batch.length) break;
          for (const e of batch) await walk(e);
        }
      }
    } catch {
      failed++;
    }
  };
  for (const e of entries) await walk(e);
  if (failed) toast(`${failed} dropped item${failed === 1 ? '' : 's'} could not be read.`);
  return out;
}

// ---------------------------------------------------------------- tray rendering
const thumbs = new Map();               // key -> <li>

function thumbFor(item) {
  let li = thumbs.get(item.key);
  if (li) return li;
  li = document.createElement('li');
  li.className = 'thumb';
  li.tabIndex = 0;
  li.innerHTML = `<div class="thumb-img"><img alt=""><span class="idx"></span>
    <button class="rm" type="button"><svg class="ic"><use href="#i-x"/></svg></button></div>
    <p class="thumb-name"></p><p class="thumb-meta"></p>`;
  const img = li.querySelector('img');
  img.src = item.url;
  img.addEventListener('error', () => {   // e.g. TIFF: the browser cannot preview it, the server can read it
    const ph = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    ph.setAttribute('class', 'ic ic-lg');
    ph.innerHTML = '<use href="#i-image"/>';
    img.replaceWith(ph);
  }, { once: true });
  li.querySelector('.thumb-name').textContent = item.name;
  li.querySelector('.thumb-name').title = item.name;
  li.querySelector('.rm').addEventListener('click', (e) => { e.stopPropagation(); removeItem(item); });
  li.addEventListener('keydown', (e) => onThumbKey(e, item));
  li.addEventListener('pointerdown', (e) => onThumbDown(e, item, li));
  li.addEventListener('touchmove', (e) => { if (dragging) e.preventDefault(); }, { passive: false });   // no scroll while held
  li.addEventListener('contextmenu', (e) => { if (touch.matches) e.preventDefault(); });                // long-press menu
  thumbs.set(item.key, li);
  return li;
}

function renderHome() {
  const { items } = state;
  const strip = $('#strip');
  const keep = new Set(items.map((i) => i.key));
  for (const [k, li] of thumbs) if (!keep.has(k)) { li.remove(); thumbs.delete(k); }
  items.forEach((item, n) => {
    const li = thumbFor(item);
    if (strip.children[n] !== li) strip.insertBefore(li, strip.children[n] || null);
    li.dataset.state = item.state;
    li.querySelector('.idx').textContent = n + 1;
    li.querySelector('.rm').setAttribute('aria-label', `Remove ${item.name}`);
    li.setAttribute('aria-label', `Photo ${n + 1} of ${items.length}, ${item.name}`
      + (item.state === 'error' ? `, could not be read: ${item.error}` : '')
      + '. Left and right arrow keys move it, Delete removes it.');
    let spin = li.querySelector('.spin');
    if (item.state === 'uploading' && !spin) {
      spin = document.createElement('span');
      spin.className = 'spin';
      li.querySelector('.thumb-img').append(spin);
    } else if (item.state !== 'uploading' && spin) spin.remove();
    const meta = li.querySelector('.thumb-meta');
    meta.textContent = item.state === 'error' ? item.short
      : item.width ? `${item.width} × ${item.height}` : formatBytes(item.size);
    meta.title = item.error || '';
  });

  const has = items.length > 0;
  $('#tray').hidden = !has;
  $('#options').hidden = !has;
  $('#home-actions').hidden = !has;
  $('#dropzone').classList.toggle('compact', has);
  $('#add').classList.toggle('compact', has);
  $('#drop-title').textContent = touch.matches ? (has ? 'Add more photos' : 'Add photos')
    : has ? 'Drop more photos here' : 'Drag and drop photos here';
  $('#camera-title').textContent = has ? 'Camera' : 'Take photos with camera';
  $('#tray-count').textContent = `${countLabel(items.length)} · left to right`;
  fillFov(items);
  const fovBad = $('#wide').checked && !fovValue();
  const c = canStitch(items);
  $('#btn-stitch').textContent = stitchLabel(items.length);
  $('#btn-stitch').disabled = !c.ok || fovBad;
  const err = items.find((i) => i.state === 'error');
  $('#stitch-note').textContent = fovBad ? 'Field of view must be 20–120°'
    : err ? `${err.name}: ${err.error}` : c.reason;
}

// FLIP: animate tray items from where they were to where fn() puts them (enter: fade up)
function flip(fn, entering = []) {
  const before = new Map();
  for (const [k, li] of thumbs) if (li.isConnected) before.set(k, li.getBoundingClientRect());
  fn();
  if (reduceMotion.matches || current !== 'home') return;
  for (const [k, li] of thumbs) {
    const a = before.get(k);
    if (entering.includes(k)) {
      li.animate([{ opacity: 0, transform: 'translateY(6px) scale(0.97)' }, { opacity: 1, transform: 'none' }],
        { duration: 240, easing: EASE_OUT, delay: Math.min(entering.indexOf(k), 8) * 40, fill: 'backwards' });
      continue;
    }
    if (!a) continue;
    const b = li.getBoundingClientRect();
    const dx = a.left - b.left, dy = a.top - b.top;
    if (dx || dy) li.animate([{ transform: `translate(${dx}px, ${dy}px)` }, { transform: 'none' }],
      { duration: 240, easing: EASE_OUT });
  }
}

// keyboard reorder: instant, no animation (keyboard actions never animate)
function onThumbKey(e, item) {
  const i = state.items.indexOf(item);
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    e.preventDefault();
    const j = i + (e.key === 'ArrowLeft' ? -1 : 1);
    if (j < 0 || j >= state.items.length) return;
    state.items = move(state.items, i, j);
    renderHome();
    thumbs.get(item.key).focus();
  } else if (e.key === 'Delete' || e.key === 'Backspace') {
    e.preventDefault();
    const next = state.items[i + 1] || state.items[i - 1];
    removeItem(item, { animate: false });
    if (next) thumbs.get(next.key)?.focus(); else $('#dropzone').focus();
  }
}

// pointer reorder: 1:1 tracking from the grab point, neighbours slide aside, settle with FLIP.
// A mouse picks the photo up by moving it; a finger holds it first, so that a swipe still scrolls the strip
function onThumbDown(e, item, li) {
  if (e.button !== 0 || e.target.closest('.rm') || dragging) return;
  const strip = $('#strip');
  const from = state.items.indexOf(item);
  const lis = state.items.map((i) => thumbs.get(i.key));
  const lefts = lis.map((l) => l.offsetLeft);
  const step = lis.length > 1 ? lefts[1] - lefts[0] : li.offsetWidth + 12;
  const toContent = (x) => x - strip.getBoundingClientRect().left + strip.scrollLeft;
  const grab = toContent(e.clientX) - lefts[from];
  const x0 = e.clientX, y0 = e.clientY;
  const byTouch = e.pointerType === 'touch';
  let moved = false, target = from;

  const pickUp = () => {
    if (dragging || !li.isConnected) return;            // a second finger, or the photo was removed meanwhile
    dragging = moved = true;
    li.setPointerCapture(e.pointerId);
    li.classList.add('dragging');
    for (const l of lis) if (l !== li) l.style.transition = `transform 200ms ${EASE_OUT}`;
  };
  const hold = byTouch ? setTimeout(pickUp, HOLD_MS) : 0;
  const onMove = (ev) => {
    if (ev.pointerId !== e.pointerId) return;
    if (!moved) {
      if (Math.hypot(ev.clientX - x0, ev.clientY - y0) < DRAG_SLOP) return;
      if (byTouch) { clearTimeout(hold); return; }      // a swipe
      pickUp();
    }
    const r = strip.getBoundingClientRect();
    if (ev.clientX < r.left + 40) strip.scrollLeft -= 10;
    else if (ev.clientX > r.right - 40) strip.scrollLeft += 10;
    const x = toContent(ev.clientX) - grab;
    li.style.transform = `translateX(${x - lefts[from]}px)`;
    target = dropIndex(x, lefts[0], step, lis.length);
    lis.forEach((l, k) => {
      if (l === li) return;
      const shift = from < target && k > from && k <= target ? -step : from > target && k < from && k >= target ? step : 0;
      l.style.transform = shift ? `translateX(${shift}px)` : '';
    });
  };
  const onUp = (ev) => {
    if (ev.pointerId !== e.pointerId) return;
    clearTimeout(hold);
    li.removeEventListener('pointermove', onMove);
    li.removeEventListener('pointerup', onUp);
    li.removeEventListener('pointercancel', onUp);
    window.removeEventListener('pointermove', onMove);
    window.removeEventListener('pointerup', onUp);
    if (!moved) return;
    dragging = false;
    flip(() => {
      for (const l of lis) { l.style.transition = 'none'; }
      li.classList.remove('dragging');
      if (ev.type !== 'pointercancel') state.items = move(state.items, from, target);
      renderHome();
      for (const l of lis) { l.style.transform = ''; }
      void strip.offsetWidth;
      for (const l of lis) { l.style.transition = ''; }
    });
  };
  window.addEventListener('pointermove', onMove);
  window.addEventListener('pointerup', onUp);
  li.addEventListener('pointercancel', onUp);
}

// ---------------------------------------------------------------- options
// the field of view from the first photo whose EXIF has one (server: photos.exif_fov), until the user types one;
// an empty tray starts over
function fillFov(items) {
  if (!items.length) state.fovEdited = false;
  const fov = items.find((i) => i.fov >= 20 && i.fov <= 120)?.fov;
  if (!state.fovEdited) $('#fov').value = fov ?? DEFAULT_FOV;
  $('#fov-src').textContent = state.fovEdited ? 'Set by you' : fov != null ? 'From the photo info' : 'Typical phone camera';
}
function fovValue() {
  const v = Number($('#fov').value);
  return Number.isFinite(v) && v >= 20 && v <= 120 ? v : null;
}
function blendValue() { return document.querySelector('input[name="blend"]:checked').value; }

// ---------------------------------------------------------------- stitching
async function startStitch() {
  if (state.starting || state.job) return;          // double click
  state.starting = true;
  $('#btn-stitch').disabled = true;
  try { await postJob(); } finally { state.starting = false; renderHome(); }
}

async function postJob() {
  const ids = state.items.map((i) => i.id);
  const names = state.items.map((i) => i.name);
  const blend = blendValue();
  const fov = $('#wide').checked ? fovValue() : null;
  let r, body;
  try {
    r = await fetch('/api/jobs', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ photos: ids, blend, fov }) });
    body = await r.json().catch(() => ({}));
  } catch {
    toast('Lost connection to Seamline (is app.py still running?)');
    return;
  }
  if (!r.ok) { toast(body.error || `Could not start (${r.status})`); return; }
  const job = { id: body.id, n: ids.length, names, blend, started: performance.now() };
  state.job = job;
  $('#stitch-title').textContent = `Stitching ${countLabel(job.n)}`;
  $('#elapsed').textContent = '0 s';
  hideToast();                          // a message about the tray does not belong on the next screens
  show('stitching');
  job.timer = setInterval(() => {
    $('#elapsed').textContent = `${Math.floor((performance.now() - job.started) / 1000)} s`;
  }, 1000);
  poll(job);
}

async function poll(job) {
  if (state.job !== job) return;
  let s;
  try {
    const r = await fetch(`/api/jobs/${job.id}`);
    s = await r.json();
    if (!r.ok) s = { state: 'failed', error: s.error || `status ${r.status}` };
  } catch {
    endJob(job);
    failed('Lost connection to Seamline (is app.py still running?)');
    return;
  }
  if (state.job !== job) return;
  if (s.state === 'running') { job.poll = setTimeout(() => poll(job), POLL_MS); return; }
  endJob(job);
  if (s.state === 'done') await showResult(job, s);
  else failed(s.error || `stitch ${s.state || 'lost'} (was app.py restarted?)`);
}

function endJob(job) {
  clearInterval(job.timer);
  clearTimeout(job.poll);
  if (state.job === job) state.job = null;
}

async function cancelStitch() {
  const job = state.job;
  if (!job) return;
  endJob(job);
  show('home');
  fetch(`/api/jobs/${job.id}`, { method: 'DELETE' }).catch(() => {});
}

async function showResult(job, s) {
  const r = await fetch(`/api/jobs/${job.id}/pano.jpg`);
  if (!r.ok) { failed(`could not load the panorama (${r.status})`); return; }
  const blob = await r.blob();
  if (state.pano) URL.revokeObjectURL(state.pano.url);
  state.pano = { jobId: job.id, blob, url: URL.createObjectURL(blob), info: s.info };
  const img = $('#pano');
  img.removeAttribute('data-loaded');
  img.onload = () => img.setAttribute('data-loaded', '');
  img.src = state.pano.url;
  const i = s.info || {};
  $('#facts').textContent = [countLabel(i.photos ?? job.n), i.width ? `${i.width} × ${i.height} px` : '',
    `${i.blend ?? job.blend} blend`, i.fov ? `cylinder ${i.fov}°` : '', `${Math.round(s.elapsed_s ?? 0)} s`]
    .filter(Boolean).join(' · ');
  const rough = roughNotice(i.approximate, job.names);
  $('#result-title').textContent = rough ? 'Rough panorama' : 'Your panorama';
  $('#rough-title').textContent = rough?.title ?? '';
  $('#rough-text').textContent = rough?.text ?? '';
  $('#rough').hidden = !rough;
  show('result');
}

function failed(raw) {
  const e = explainError(raw);
  $('#fail-title').textContent = e.title;
  $('#fail-text').textContent = e.hint;
  $('#fail-raw').textContent = raw;
  show('failed');
}

// ---------------------------------------------------------------- download
async function download() {
  if (!state.pano || state.saving) return;          // double click: one dialog
  state.saving = true;
  try { await save(); } finally { state.saving = false; }
}

// desktop app (desktop.py): the system web view has no save picker, so Python shows the native one
const native = () => window.pywebview?.api;

async function save() {
  const name = downloadName(new Date());
  if (native()?.save_pano) {
    const r = await native().save_pano(state.pano.jobId, name);
    if (!r) return;                                 // dialog closed: stay here
    if (r.error) { toast(`Could not save: ${r.error}`); return; }
    $('#saved-text').textContent = `Saved as ${r.name}.`;
  } else if (window.showSaveFilePicker) {
    let handle;
    try {
      handle = await window.showSaveFilePicker({ suggestedName: name,
        types: [{ description: 'JPEG image', accept: { 'image/jpeg': ['.jpg', '.jpeg'] } }] });
    } catch (e) {
      if (e.name === 'AbortError') return;          // the person closed the dialog: stay here
      return legacyDownload(name);                  // dialog not allowed here: plain download
    }
    try {
      const w = await handle.createWritable();
      await w.write(state.pano.blob);
      await w.close();
    } catch (e) {
      toast(`Could not save: ${e.message}`);
      return;
    }
    $('#saved-text').textContent = `Saved as ${handle.name}.`;
  } else {
    legacyDownload(name);
    return;
  }
  show('saved');
}

function legacyDownload(name) {
  const a = Object.assign(document.createElement('a'), { href: state.pano.url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  $('#saved-text').textContent = `${name} is in your Downloads folder.`;
  show('saved');
}

function backToMenu() {
  forgetCleared();
  for (const i of state.items) URL.revokeObjectURL(i.url);
  state.items = [];
  if (state.pano) URL.revokeObjectURL(state.pano.url);
  state.pano = null;
  renderHome();
  show('home');
}

// desktop app: WebKit's file picker cannot choose folders; Python lists the folder and serves its photos
async function pickFolderNative() {
  try {
    const list = await native().pick_folder();
    // read at most MAX_PHOTOS photos, the ones addFiles keeps first; the rest only count for its messages
    const read = new Set(naturalSort(list.filter((f) => f.url)).slice(0, MAX_PHOTOS));
    const files = await Promise.all(list.map(async (f) => {
      if (!read.has(f)) return new File([], f.name, { lastModified: f.modified });   // never uploaded
      const r = await fetch(f.url);
      if (!r.ok) throw new Error(`${f.name} could not be read`);
      return new File([await r.blob()], f.name, { lastModified: f.modified });
    }));
    if (files.length) addFiles(files);
  } catch (e) {
    toast(`Could not open the folder: ${e.message}`);
  }
}

// ---------------------------------------------------------------- camera
async function openCamera() {
  state.cam.shots = 0;
  renderShots();
  updateCamHint();
  $('#ghost').hidden = true;
  $('#guide').hidden = true;
  show('camera');
  await startStream();
}

async function startStream(deviceId) {
  stopStream();
  const seq = state.cam.seq;
  $('#cam-msg').hidden = true;
  $('#shutter').disabled = true;
  const video = { width: { ideal: 1920 }, height: { ideal: 1080 } };
  if (deviceId) video.deviceId = { exact: deviceId };
  else video.facingMode = { ideal: 'environment' };     // phones: the rear camera; laptops ignore it
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
    if (seq !== state.cam.seq || current !== 'camera') { stream.getTracks().forEach((t) => t.stop()); return; }
    state.cam.stream = stream;
    const v = $('#video');
    v.srcObject = stream;
    await v.play();
    const viewer = $('#viewer');
    viewer.style.aspectRatio = `${v.videoWidth} / ${v.videoHeight}`;
    viewer.style.maxWidth = `calc(62vh * ${v.videoWidth / v.videoHeight})`;   // portrait cameras stay on screen
    const g = $('#ghost');
    if (!g.hidden && Math.abs((3 * g.width) / g.height - v.videoWidth / v.videoHeight) > 0.02) drawGhost(null);
    $('#shutter').disabled = false;
    stream.getVideoTracks()[0].addEventListener('ended', () => { if (state.cam.stream === stream) camError({ name: 'Ended' }); });
  } catch (e) {
    if (seq === state.cam.seq) camError(e);
    return;
  }
  listCameras(state.cam.stream.getVideoTracks()[0].getSettings().deviceId).catch(() => {});
}

function camError(e) {
  const msgs = {
    NotAllowedError: ['Camera access is off', native()
      ? "Turn on Seamline in the computer's privacy settings for the camera, then try again."
      : "Allow the camera for this page in the browser, and for the browser in the device's privacy settings, then try again."],
    NotFoundError: ['No camera found', 'Connect a camera, or bring an iPhone close to use it as a Continuity Camera, then try again.'],
    NotReadableError: ['The camera is busy', 'Another app is using it. Close that app, then try again.'],
    OverconstrainedError: ['That camera is not available', 'Pick another camera from the list, or try again.'],
    Ended: ['The camera stopped', 'It was disconnected or taken by another app.'],
  };
  const [title, text] = msgs[e.name] || ['Could not start the camera', e.message || String(e)];
  $('#cam-msg-title').textContent = title;
  $('#cam-msg-text').textContent = text;
  $('#cam-msg').hidden = false;
  $('#shutter').disabled = true;
}

async function listCameras(activeId) {
  const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
  const sel = $('#cam-select');
  sel.replaceChildren(...cams.map((d, i) => new Option(d.label || `Camera ${i + 1}`, d.deviceId, false, d.deviceId === activeId)));
  sel.hidden = cams.length < 2;
}

function stopStream() {
  state.cam.seq++;                      // a getUserMedia still pending is stopped when it resolves
  if (state.cam.stream) state.cam.stream.getTracks().forEach((t) => t.stop());
  state.cam.stream = null;
  $('#video').srcObject = null;
}

function closeCamera() {
  stopStream();
  show('home');
}

function capture(fromPointer) {
  const v = $('#video');
  if (!state.cam.stream || !v.videoWidth || $('#shutter').disabled) return;
  const c = document.createElement('canvas');
  c.width = v.videoWidth;
  c.height = v.videoHeight;
  c.getContext('2d').drawImage(v, 0, 0);
  if (fromPointer && !reduceMotion.matches) {
    const f = $('#flash');
    f.classList.remove('go');
    void f.offsetWidth;
    f.classList.add('go');
  }
  drawGhost(c);
  c.toBlob((blob) => {
    if (!blob) { toast('Could not capture the frame.'); return; }
    if (state.items.length >= MAX_PHOTOS) { toast(`At most ${MAX_PHOTOS} photos at once.`); return; }
    state.cam.shots++;
    const n = ++state.cam.taken;
    const file = new File([blob], `camera_${String(n).padStart(2, '0')}.jpg`, { type: 'image/jpeg', lastModified: Date.now() });
    const [item] = addFiles([file], { camera: true });
    if (item) item.instant = !fromPointer;
    renderShots();
    updateCamHint();
  }, 'image/jpeg', 0.92);
}

function drawGhost(src) {
  const g = $('#ghost');
  if (!src) { g.hidden = true; $('#guide').hidden = true; return; }
  const w = Math.round(src.width / 3);
  g.width = w;
  g.height = src.height;
  g.style.width = `${(100 * w) / src.width}%`;
  g.getContext('2d').drawImage(src, src.width - w, 0, w, src.height, 0, 0, w, src.height);
  g.hidden = false;
  const guide = $('#guide');
  guide.style.left = `${(100 * w) / src.width}%`;
  guide.hidden = false;
}

async function undoShot() {
  const shots = sessionShots();
  const last = shots[shots.length - 1];
  if (!last) return;
  state.cam.shots--;
  removeItem(last, { animate: false });
  const prev = shots[shots.length - 2];
  const bmp = prev ? await createImageBitmap(prev.blob) : null;
  drawGhost(bmp);
  bmp?.close();
  updateCamHint();
}

const sessionShots = () => state.items.filter((i) => i.camera).slice(-Math.max(0, state.cam.shots));

function renderShots() {
  const list = $('#shots');
  const shots = sessionShots();
  const have = new Map([...list.children].map((li) => [Number(li.dataset.key), li]));
  for (const [k, li] of have) if (!shots.some((s) => s.key === k)) li.remove();
  for (const s of shots) {
    if (have.has(s.key)) continue;
    const li = document.createElement('li');
    li.dataset.key = s.key;
    li.classList.toggle('instant', !!s.instant);     // Space captures appear without motion
    li.innerHTML = '<img alt="">';
    li.firstChild.src = s.url;
    li.firstChild.alt = s.name;
    list.append(li);
  }
  $('#cam-undo').disabled = shots.length === 0;
  $('#cam-done').textContent = shots.length ? `Done · ${shots.length}` : 'Done';
}

function updateCamHint() {
  const n = state.cam.shots;
  $('#cam-hint').textContent = n === 0 ? 'Start at the left end of the view'
    : `${countLabel(n)} · turn right until the faint strip lines up`;
}

// ---------------------------------------------------------------- wiring
function wire() {
  addEventListener('seamline-web', (e) => {
    if (e.detail === 'failed') toast('Could not load the stitcher. Check the internet connection, then add the photos again.');
  });
  const fileInput = $('#file-input');
  const folderInput = $('#folder-input');
  const take = (input) => { addFiles([...input.files]); input.value = ''; };
  fileInput.addEventListener('change', () => take(fileInput));
  folderInput.addEventListener('change', () => take(folderInput));
  $('#btn-browse').addEventListener('click', (e) => { e.stopPropagation(); fileInput.click(); });
  $('#btn-folder').addEventListener('click', (e) => {
    e.stopPropagation();
    if (native()?.pick_folder) pickFolderNative();
    else folderInput.click();
  });
  if (touch.matches) {
    $('#btn-browse').textContent = 'Choose photos';
    $('#camera-sub').textContent = 'Uses the rear camera';
  }
  const dz = $('#dropzone');
  dz.addEventListener('click', () => fileInput.click());   // mouse convenience; keyboard uses the two buttons

  // files dragged anywhere over the window light up the drop zone
  let depth = 0;
  const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes('Files');
  window.addEventListener('dragenter', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    if (++depth === 1 && current === 'home') dz.setAttribute('data-over', '');
  });
  window.addEventListener('dragleave', (e) => {
    if (!hasFiles(e)) return;
    if (--depth <= 0) { depth = 0; dz.removeAttribute('data-over'); }
  });
  window.addEventListener('dragover', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = current === 'home' ? 'copy' : 'none';
  });
  window.addEventListener('drop', async (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth = 0;
    dz.removeAttribute('data-over');
    if (current !== 'home') { toast('Go back to the photos to add more.'); return; }
    addFiles(await filesFromDrop(e.dataTransfer));
  });

  $('#btn-sort').addEventListener('click', () => flip(() => { state.items = naturalSort(state.items); renderHome(); }));
  $('#btn-clear').addEventListener('click', clearAll);
  $('#btn-camera').addEventListener('click', openCamera);
  $('#btn-stitch').addEventListener('click', startStitch);

  const help = () => { $('#blend-help').textContent = blendHelp(blendValue()); };
  $('#seg-blend').addEventListener('change', help);
  help();
  $('#wide').addEventListener('change', () => { $('#fov-wrap').hidden = !$('#wide').checked; renderHome(); });
  $('#fov').addEventListener('input', () => { state.fovEdited = true; renderHome(); });

  $('#btn-cancel').addEventListener('click', cancelStitch);
  $('#btn-back-photos').addEventListener('click', () => show('home'));
  $('#btn-download').addEventListener('click', download);
  $('#btn-saved-photos').addEventListener('click', () => show('home'));
  $('#btn-menu').addEventListener('click', backToMenu);
  $('#btn-fail-back').addEventListener('click', () => show('home'));

  $('#cam-back').addEventListener('click', closeCamera);
  $('#cam-done').addEventListener('click', closeCamera);
  $('#cam-undo').addEventListener('click', undoShot);
  $('#cam-retry').addEventListener('click', () => startStream($('#cam-select').value || undefined));
  $('#cam-select').addEventListener('change', () => startStream($('#cam-select').value));
  $('#shutter').addEventListener('click', (e) => capture(e.detail > 0));
  document.addEventListener('keydown', (e) => {
    if (current === 'camera') {
      const control = e.target.closest?.('button, select, input, a, summary');
      if (e.code === 'Space' && !e.repeat && (!control || control === $('#shutter'))) { e.preventDefault(); capture(false); }
      else if (e.key === 'Escape') closeCamera();
    } else if (current === 'stitching' && e.key === 'Escape') cancelStitch();
  });
  window.addEventListener('pagehide', stopStream);

  renderHome();
}

wire();
