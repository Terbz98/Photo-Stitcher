// Web version API (code/gui/webapi.js) against a mock Worker: restarts after cancel / crash.
// Run: node --test tests/gui/   (also run by tests/test_gui.py). The real worker: test_gui_e2e.py [web].
import test from 'node:test';
import assert from 'node:assert/strict';

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let workers = [];
const events = [];

class MockWorker {          // holds the photos it was sent; 'stitch' fails on photos it does not hold
  constructor() {
    this.held = new Set(); this.dead = false; this.stitches = 0; workers.push(this);
    setTimeout(() => this.emit({ ready: true }), 2);
  }
  emit(data) { setTimeout(() => { if (!this.dead) this.onmessage?.({ data }); }, 1); }
  terminate() { this.dead = true; }
  postMessage(m) {
    setTimeout(() => {
      if (this.dead) return;
      if (m.op === 'photo') {
        this.held.add(m.pid);
        this.emit({ n: m.n, result: { id: m.pid, name: m.name, width: 1, height: 1 } });
        return;
      }
      this.stitches++;
      if (this.hang) return;
      if (this.crash) { this.onerror?.({ message: 'RangeError: out of memory', preventDefault() {} }); return; }
      if (m.job.photos.some((p) => !this.held.has(p))) {
        this.emit({ n: m.n, result: { state: 'failed', error: 'unknown photo id' } });
      } else this.emit({ n: m.n, result: { state: 'done', info: { photos: m.job.photos.length } }, pano: new Uint8Array([255, 216, 255]) });
    }, 3);
  }
}

class SlowBlob extends Blob {                       // reading takes a while, like a large photo
  async arrayBuffer() { await sleep(30); return super.arrayBuffer(); }
}

globalThis.Worker = MockWorker;
globalThis.window = globalThis;
globalThis.location = { hostname: 'someone.github.io', search: '' };
globalThis.addEventListener = () => {};
globalThis.dispatchEvent = (e) => events.push(e.detail);
globalThis.fetch = () => { throw new Error('real fetch called'); };

let fresh = 0;
async function load() {     // a new module instance (fresh state) that wraps a fresh fetch
  workers = []; events.length = 0;
  globalThis.fetch = () => { throw new Error('real fetch called'); };
  await import(`../../code/gui/webapi.js?i=${++fresh}`);
  const api = async (path, opts) => { const r = await fetch(path, opts); return [r.status, await r.json()]; };
  const photo = async (name, body = new Blob(['x'])) =>
    (await api('/api/photos', { method: 'POST', body, headers: { 'X-Filename': name } }))[1].id;
  const job = async (ids) => (await api('/api/jobs', { method: 'POST', body: JSON.stringify({ photos: ids, blend: 'seam', fov: null }) }))[1].id;
  const until = async (jid, ms = 2000) => {
    const t = Date.now();
    let s;
    while (Date.now() - t < ms) { [, s] = await api(`/api/jobs/${jid}`); if (s.state !== 'running') return s; await sleep(5); }
    return s;
  };
  return { api, photo, job, until };
}

test('a cancelled stitch does not break the next one (the new worker gets the photos again)', async () => {
  const { api, photo, job, until } = await load();
  const ids = [await photo('a.jpg'), await photo('b.jpg')];
  workers[0].hang = true;
  const j1 = await job(ids);
  await sleep(20);
  assert.equal((await api(`/api/jobs/${j1}`, { method: 'DELETE' }))[1].state, 'cancelled');
  const s = await until(await job(ids));
  assert.equal(s.state, 'done', s.error);
});

test('a job cancelled while it re-sends photos never stitches', async () => {
  const { api, photo, job, until } = await load();
  const ids = [await photo('a.jpg', new SlowBlob(['x'])), await photo('b.jpg', new SlowBlob(['x']))];
  workers[0].hang = true;
  const j1 = await job(ids);
  await sleep(20);
  await api(`/api/jobs/${j1}`, { method: 'DELETE' });
  const j2 = await job(ids);                      // re-sends a and b to a new worker: cancel lands while reading a
  await api(`/api/jobs/${j2}`, { method: 'DELETE' });
  const s = await until(await job(ids));
  assert.equal(s.state, 'done', s.error);
  await sleep(30);
  assert.equal(workers.reduce((n, w) => n + w.stitches, 0), 2, 'only job 1 and job 3 reach the stitcher');
});

test('a crash mid-stitch fails the job but is not reported as a failed download', async () => {
  const { photo, job, until } = await load();
  const ids = [await photo('a.jpg'), await photo('b.jpg')];
  workers[0].crash = true;
  const s = await until(await job(ids));
  assert.equal(s.state, 'failed');
  assert.match(s.error, /out of memory/);
  assert.match(s.error, /fewer or smaller photos/);
  assert.ok(!events.includes('failed'), events.join(','));
  workers.at(-1).crash = false;
  const s2 = await until(await job(ids));          // and the next stitch still works
  assert.equal(s2.state, 'done', s2.error);
});
