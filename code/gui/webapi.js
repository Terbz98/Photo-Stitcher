// Web version (GitHub Pages, no server): answers the page's /api/... requests inside the page with the same
// JSON as app.py (GUI_SPEC.md), stitching in a Web Worker that runs our Python pipeline in Pyodide (worker.js,
// webstitch.py). It wraps window.fetch, so app.js is the same for every version. Off on 127.0.0.1 / localhost
// (app.py, desktop.py) unless the address has ?web.
const LOCAL = /^(127\.0\.0\.1|localhost|\[::1\])$/.test(location.hostname);
export const web = { on: new URLSearchParams(location.search).has('web') || !LOCAL, status: 'idle' };

const MAX_UPLOAD_BYTES = 64 * 1024 * 1024;
const JOB_TIMEOUT_S = 300;
// memory bound of a stitch (stitch.py --budget, megapixels of photos x panorama): a phone or tablet tab is killed
// far sooner than a computer's, so touch devices get a smaller bound (computers: photos.APP_BUDGET_MP); 4 keeps 4
// overlapping photos at full scale, as on a computer, and scales down only larger sets
const TOUCH_BUDGET_MP = 4;
const budgetMp = () => (globalThis.navigator?.maxTouchPoints > 1 ? TOUCH_BUDGET_MP : null);
const MIN_PHOTOS = 2, MAX_PHOTOS = 30;
const BLENDS = ['feather', 'overwrite', 'pyramid', 'seam'];

let worker = null;
let seq = 0;
const waiting = new Map();              // message number -> {res, rej}
const photos = new Map();               // id -> {name, blob}: kept so a restarted worker can be given them again
let loaded = new Set();                 // ids the current worker holds
const jobs = new Map();                 // id -> {state, t0, t1, error, info, pano, timer}
let current = null;                     // the job that may still be running

const hex = () => [...crypto.getRandomValues(new Uint8Array(16))].map((b) => b.toString(16).padStart(2, '0')).join('');
const json = (status, obj) => new Response(JSON.stringify(obj),
  { status, headers: { 'Content-Type': 'application/json; charset=utf-8' } });
const setStatus = (s) => { web.status = s; dispatchEvent(new CustomEvent('seamline-web', { detail: s })); };

function boot() {
  worker = new Worker(new URL('./worker.js', import.meta.url));
  loaded = new Set();
  setStatus('loading');
  worker.onmessage = ({ data }) => {
    if ('ready' in data) {
      setStatus(data.ready ? 'ready' : 'failed');
      if (!data.ready) stopWorker(data.error);      // the next photo tries again
      return;
    }
    const w = waiting.get(data.n);
    if (!w) return;
    waiting.delete(data.n);
    if (data.error) w.rej(new Error(data.error));
    else w.res(data);
  };
  worker.onerror = (e) => {
    e.preventDefault();
    const why = e.message || 'unknown error';
    if (web.status === 'ready') {         // crashed while working (e.g. out of memory): not a download problem
      stopWorker(`the stitcher stopped (${why}) -- try fewer or smaller photos`);
      setStatus('idle');
    } else {
      stopWorker(why);
      setStatus('failed');
    }
  };
}

function failAll(why) {
  for (const w of waiting.values()) w.rej(new Error(why));
  waiting.clear();
}

function stopWorker(why) {             // cancel / timeout: the only way to stop Python mid-stitch
  worker?.terminate();
  worker = null;
  loaded = new Set();                   // the next worker holds no photos
  failAll(why);
}

function call(msg, transfer = []) {
  if (!worker) boot();
  const n = ++seq;
  return new Promise((res, rej) => {
    waiting.set(n, { res, rej });
    worker.postMessage({ ...msg, n }, transfer);
  });
}

async function sendPhoto(pid, name, blob) {
  const bytes = await blob.arrayBuffer();
  const { result } = await call({ op: 'photo', pid, name, bytes }, [bytes]);
  if (!result.error) loaded.add(pid);
  return result;
}

async function postPhoto(opts) {
  const name = decodeURIComponent(new Headers(opts.headers).get('X-Filename') || 'photo');
  const blob = opts.body instanceof Blob ? opts.body : new Blob([opts.body ?? '']);
  if (blob.size > MAX_UPLOAD_BYTES) return json(413, { error: `${name}: larger than 64 MB` });
  const pid = hex();
  try {
    const result = await sendPhoto(pid, name, blob);
    if (result.error) return json(400, { error: result.error });
    photos.set(pid, { name, blob });
    return json(201, result);
  } catch (e) {
    return json(503, { error: `${name}: the stitcher could not start (${e.message}). Check the connection and reload.` });
  }
}

function parseJob(req) {                // same rules and messages as photos.parse_job
  const ids = req?.photos, blend = req?.blend, fov = req?.fov;
  if (!Array.isArray(ids) || ids.length < MIN_PHOTOS || ids.length > MAX_PHOTOS) {
    throw new Error(`photos must be a list of ${MIN_PHOTOS} to ${MAX_PHOTOS} ids`);
  }
  if (!ids.every((i) => typeof i === 'string' && photos.has(i))) throw new Error('unknown photo id');
  if (new Set(ids).size !== ids.length) throw new Error('duplicate photo id');
  if (!BLENDS.includes(blend)) throw new Error(`blend must be one of ${BLENDS.join(', ')}`);
  if (fov != null && !(typeof fov === 'number' && Number.isFinite(fov) && fov > 0 && fov < 180)) {
    throw new Error('fov must be null or a number of degrees, 0 < fov < 180');
  }
  return { ids, blend, fov: fov ?? null };
}

function finish(job, fields) {
  if (job.state !== 'running') return;
  clearTimeout(job.timer);
  Object.assign(job, fields, { t1: performance.now() });
}

function cancel(job) {
  if (job.state !== 'running') return;
  finish(job, { state: 'cancelled' });
  stopWorker('cancelled');
}

async function postJob(opts) {
  let req;
  try {
    req = parseJob(JSON.parse(opts.body));
  } catch (e) {
    return json(400, { error: e.message });
  }
  if (current) cancel(current);
  const id = hex();
  const job = { state: 'running', t0: performance.now(), t1: null, error: null, info: null, pano: null };
  jobs.set(id, current = job);
  job.timer = setTimeout(() => {
    if (job.state !== 'running') return;
    finish(job, { state: 'failed', error: `stitch took over ${JOB_TIMEOUT_S} s -- try fewer or smaller photos` });
    stopWorker('timeout');
  }, JOB_TIMEOUT_S * 1000);
  (async () => {
    try {
      for (const pid of req.ids) {
        if (!loaded.has(pid)) await sendPhoto(pid, photos.get(pid).name, photos.get(pid).blob);
        if (job.state !== 'running') return;          // cancelled or timed out meanwhile: start nothing new
      }
      const r = await call({ op: 'stitch', job: { id, photos: req.ids, blend: req.blend, fov: req.fov, budget: budgetMp() } });
      if (r.result.state === 'done') {
        finish(job, { state: 'done', info: r.result.info, pano: new Blob([r.pano], { type: 'image/jpeg' }) });
      } else finish(job, { state: 'failed', error: r.result.error });
    } catch (e) {
      finish(job, { state: 'failed', error: e.message });
    }
  })();
  return json(202, { id });
}

function getJob(id, method) {
  const job = jobs.get(id);
  if (!job) return json(404, { error: 'unknown job' });
  if (method === 'DELETE') {
    cancel(job);
    return json(200, { state: job.state });
  }
  const body = { state: job.state, elapsed_s: Math.round(((job.t1 ?? performance.now()) - job.t0) / 10) / 100 };
  if (job.error) body.error = job.error;
  if (job.info) body.info = job.info;
  return json(200, body);
}

function getPano(id) {
  const job = jobs.get(id);
  if (!job) return json(404, { error: 'unknown job' });
  if (job.state !== 'done') return json(404, { error: 'no panorama for this job' });
  return new Response(job.pano, { status: 200, headers: { 'Content-Type': 'image/jpeg' } });
}

async function handle(path, opts) {
  const method = (opts.method || 'GET').toUpperCase();
  let m;
  if (path === '/api/photos' && method === 'POST') return postPhoto(opts);
  if (path === '/api/jobs' && method === 'POST') return postJob(opts);
  if ((m = path.match(/^\/api\/jobs\/([0-9a-f]{32})$/)) && (method === 'GET' || method === 'DELETE')) {
    return getJob(m[1], method);
  }
  if ((m = path.match(/^\/api\/jobs\/([0-9a-f]{32})\/pano\.jpg$/)) && method === 'GET') return getPano(m[1]);
  return json(404, { error: 'not found' });
}

if (web.on) {
  const realFetch = window.fetch.bind(window);
  window.fetch = (input, opts = {}) => {
    const url = typeof input === 'string' ? input : input.url;
    return url.startsWith('/api/') ? handle(url, opts) : realFetch(input, opts);
  };
  boot();                               // start loading now; the first photo waits for it
}
