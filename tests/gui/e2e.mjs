// End-to-end GUI test in headless Chrome over the DevTools protocol (no npm packages).
// node e2e.mjs URL IMG_DIR   (run by P1/tests/test_gui_e2e.py with SEAMLINE_E2E=1)
// IMG_DIR holds IMG_2.jpg IMG_7.jpg IMG_12.jpg (overlapping views), wall_0.png wall_1.png (plain: placed roughly),
// exif_1.jpg exif_2.jpg (overlapping, 26 mm in the EXIF), notes.gif, and copy_1.jpg .. copy_6.jpg. Uses Chrome's fake camera. Exit 0 = all checks passed.
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const [URL_, IMG] = process.argv.slice(2);
const CHROME = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const SLOW = Number(process.env.E2E_SLOW || 1);   // wait multiplier (web version: Pyodide / WebAssembly)
const PORT = 9300 + Math.floor(Math.random() * 500);
const profile = mkdtempSync(join(tmpdir(), 'seamline-e2e-'));
const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
  '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', '--no-first-run', 'about:blank'], { stdio: 'ignore' });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let ws, id = 0, failures = 0;
const pending = new Map();
const pageErrors = [];

const check = (name, ok, detail = '') => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${ok ? '' : ' :: ' + detail}`);
  if (!ok) failures++;
};
const send = (method, params = {}) => new Promise((res, rej) => {
  const i = ++id;
  pending.set(i, { res, rej });
  ws.send(JSON.stringify({ id: i, method, params }));
});
const ev = async (expr) => {
  const r = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error('eval failed: ' + expr.slice(0, 80) + ' :: ' + (r.exceptionDetails.exception?.description || '').slice(0, 300));
  return r.result.value;
};
const until = async (expr, ms = 20000) => {
  ms *= SLOW;
  const t = Date.now();
  while (Date.now() - t < ms) { if (await ev(expr)) return true; await sleep(100); }
  return false;
};
const active = (s) => `!!document.querySelector('#screen-${s}[data-active]')`;
const names = () => ev(`[...document.querySelectorAll('#strip .thumb-name')].map(e => e.textContent).join(',')`);
const setFiles = async (files) => {
  const doc = await send('DOM.getDocument');
  const q = await send('DOM.querySelector', { nodeId: doc.root.nodeId, selector: '#file-input' });
  await send('DOM.setFileInputFiles', { nodeId: q.nodeId, files: files.map((f) => join(IMG, f)) });
};
const key = async (k, code, vk) => {
  await send('Input.dispatchKeyEvent', { type: 'keyDown', key: k, code, windowsVirtualKeyCode: vk });
  await send('Input.dispatchKeyEvent', { type: 'keyUp', key: k, code, windowsVirtualKeyCode: vk });
};
const reset = async () => {
  await send('Page.navigate', { url: URL_ });
  await until(`document.readyState === 'complete' && ${active('home')}`);
  // count API calls and optionally slow uploads down
  await ev(`(() => { window.__calls = []; window.__slowUploads = 0; const f = window.fetch;
    window.fetch = async (u, o = {}) => { window.__calls.push((o.method || 'GET') + ' ' + u);
      if (String(u) === '/api/photos' && window.__slowUploads) await new Promise(r => setTimeout(r, window.__slowUploads));
      return f(u, o); }; return true; })()`);
};
const ready3 = `document.querySelectorAll('#strip .thumb[data-state="ready"]').length === 3`;

async function main() {
  for (let i = 0; i < 60 && !ws; i++) {
    try {
      const page = (await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json()).find((t) => t.type === 'page');
      if (page) { ws = new WebSocket(page.webSocketDebuggerUrl); break; }
    } catch {}
    await sleep(200);
  }
  if (!ws) throw new Error('could not reach headless Chrome');
  await new Promise((r) => ws.addEventListener('open', r));
  ws.addEventListener('message', (m) => {
    const d = JSON.parse(m.data);
    if (d.id && pending.has(d.id)) { const p = pending.get(d.id); pending.delete(d.id); d.error ? p.rej(new Error(d.error.message)) : p.res(d.result); }
    if (d.method === 'Runtime.exceptionThrown') pageErrors.push(d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text);
    if (d.method === 'Log.entryAdded' && d.params.entry.level === 'error') pageErrors.push(d.params.entry.text);
  });
  for (const m of ['Page.enable', 'Runtime.enable', 'Log.enable', 'DOM.enable']) await send(m);
  await send('Emulation.setDeviceMetricsOverride', { width: 1000, height: 820, deviceScaleFactor: 1, mobile: false });

  // 1. browse: natural order, gif skipped, stitch, download, main menu
  await reset();
  await setFiles(['IMG_12.jpg', 'IMG_2.jpg', 'IMG_7.jpg', 'notes.gif']);
  check('photos load', await until(ready3));
  check('natural order', (await names()) === 'IMG_2.jpg,IMG_7.jpg,IMG_12.jpg', await names());
  check('gif skipped with a message', /skipped/.test(await ev(`document.querySelector('#toast').textContent`)));
  await ev(`document.querySelector('#btn-stitch').click(); document.querySelector('#btn-stitch').click(); true`);   // double click
  check('stitch reaches the result', await until(`${active('result')} && document.querySelector('#pano').hasAttribute('data-loaded')`, 60000));
  check('a double click starts one job', (await ev(`__calls.filter(c => c === 'POST /api/jobs').length`)) === 1,
    await ev(`JSON.stringify(__calls)`));
  check('a matched panorama has no notice', await ev(`document.querySelector('#rough').hidden && document.querySelector('#result-title').textContent === 'Your panorama'`));
  const e1 = await ev(`document.querySelector('#elapsed').textContent`);
  await sleep(1300);
  check('the elapsed timer stops with the job', (await ev(`document.querySelector('#elapsed').textContent`)) === e1);
  await ev(`(() => { window.__picks = 0; window.showSaveFilePicker = async (o) => { __picks++; await new Promise(r => setTimeout(r, 300));
    return { name: o.suggestedName, createWritable: async () => ({ write: async () => {}, close: async () => {} }) }; }; return true; })()`);
  await ev(`document.querySelector('#btn-download').click(); document.querySelector('#btn-download').click(); true`);
  check('download reaches Saved', await until(active('saved'), 5000));
  check('a double click opens one save dialog', (await ev('__picks')) === 1, String(await ev('__picks')));
  check('saved text names the file', /Saved as panorama_\d{8}_\d{4}\.jpg/.test(await ev(`document.querySelector('#saved-text').textContent`)));
  await ev(`document.querySelector('#btn-menu').click(); true`);
  check('main menu clears the tray', await until(`${active('home')} && document.querySelector('#tray').hidden`, 3000));

  // 2. plain images that cannot be matched: best effort still gives a result, and it says so
  await setFiles(['wall_0.png', 'wall_1.png']);
  await until(`!document.querySelector('#btn-stitch').disabled`);
  await ev(`document.querySelector('#btn-clear').click(); document.querySelector('#toast button').click(); document.querySelector('#btn-clear').click(); true`);
  await setFiles(['wall_0.png', 'wall_1.png']);
  await until(`!document.querySelector('#btn-stitch').disabled`);
  await ev(`document.querySelector('#btn-stitch').click(); true`);
  await until(`!${active('home')}`);
  await sleep(300);
  check('an old message does not cover the next screen', await ev(`document.querySelector('#toast').hidden`));
  check('unmatched photos still give a result', await until(active('result'), 60000));
  const notice = await ev(`document.querySelector('#rough').checkVisibility() ? document.querySelector('#rough').textContent : ''`);
  check('the result names the photos that do not line up', /wall_0\.png and wall_1\.png don't line up/.test(notice), notice);
  check('the heading does not claim a finished panorama', (await ev(`document.querySelector('#result-title').textContent`)) === 'Rough panorama');

  // 2b. Wide turn: the field of view comes from the EXIF; typing does not move the field; a new set starts over
  await reset();
  await setFiles(['exif_1.jpg', 'exif_2.jpg']);
  await until(`!document.querySelector('#btn-stitch').disabled`);
  await ev(`document.querySelector('#wide').click(); true`);
  const fov = () => ev(`document.querySelector('#fov').value`);
  const fovX = () => ev(`document.querySelector('#fov').getBoundingClientRect().left`);
  const auto = await fov();
  check('field of view filled in from the photo', Number(auto) > 65 && Number(auto) < 70 && await ev(`document.querySelector('#fov-src').textContent`) === 'From the photo info', auto);
  const x1 = await fovX();
  await ev(`(() => { const f = document.querySelector('#fov'); f.value = '50'; f.dispatchEvent(new Event('input', { bubbles: true })); return true; })()`);
  check('the field stays in place while typing', Math.abs((await fovX()) - x1) < 1, `${x1} -> ${await fovX()}`);
  await ev(`document.querySelector('#btn-clear').click(); true`);
  await ev(`document.querySelector('#toast button').click(); true`);
  check('undo of clear keeps a typed field of view', (await fov()) === '50', await fov());
  await ev(`document.querySelector('#btn-clear').click(); true`);
  await setFiles(['exif_1.jpg', 'exif_2.jpg']);
  await until(`!document.querySelector('#btn-stitch').disabled`);
  check('a new set reads the EXIF again', (await fov()) === auto, await fov());
  await ev(`document.querySelector('#btn-clear').click(); true`);
  await setFiles(['IMG_2.jpg', 'IMG_7.jpg']);
  await until(`!document.querySelector('#btn-stitch').disabled`);
  check('photos without EXIF go back to the default', (await fov()) === '65', await fov());

  // 3. Clear all while uploads are queued, then Undo: every photo still finishes loading
  await reset();
  await ev(`__slowUploads = 400; true`);
  await setFiles(['copy_1.jpg', 'copy_2.jpg', 'copy_3.jpg', 'copy_4.jpg', 'copy_5.jpg', 'copy_6.jpg']);
  await until(`document.querySelectorAll('#strip .thumb').length === 6`, 3000);
  await ev(`document.querySelector('#btn-clear').click(); true`);
  await sleep(700);                       // in-flight uploads finish while cleared, the queue is pumped
  await ev(`document.querySelector('#toast button').click(); true`);
  check('undo of clear: queued uploads still finish',
    await until(`document.querySelectorAll('#strip .thumb[data-state="ready"]').length === 6`, 15000),
    await ev(`[...document.querySelectorAll('#strip .thumb')].map(t => t.dataset.state).join(',')`));

  // 4. Undo after the same photos were added again: no duplicates
  await reset();
  await setFiles(['IMG_2.jpg', 'IMG_7.jpg', 'IMG_12.jpg']);
  await until(ready3);
  await ev(`document.querySelector('#btn-clear').click(); true`);
  await setFiles(['IMG_2.jpg', 'IMG_7.jpg', 'IMG_12.jpg']);
  await until(ready3);
  await ev(`document.querySelector('#toast button')?.click(); true`);
  await sleep(300);
  check('undo does not duplicate photos added again', (await names()) === 'IMG_2.jpg,IMG_7.jpg,IMG_12.jpg', await names());

  // 5. pointer drag reorders; pointercancel reverts
  const at = await ev(`(() => { const r = document.querySelectorAll('#strip .thumb')[0].getBoundingClientRect(); return [r.left + r.width / 2, r.top + 40]; })()`);
  const drag = async (dx, finish) => {
    await send('Input.dispatchMouseEvent', { type: 'mousePressed', x: at[0], y: at[1], button: 'left', buttons: 1, clickCount: 1 });
    for (let k = 1; k <= 10; k++) await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: at[0] + (dx * k) / 10, y: at[1], button: 'left', buttons: 1 });
    await finish();
    await sleep(350);
  };
  await drag(160, () => send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: at[0] + 160, y: at[1], button: 'left', buttons: 0, clickCount: 1 }));
  check('drag moves the first photo one place right', (await names()) === 'IMG_7.jpg,IMG_2.jpg,IMG_12.jpg', await names());
  await ev(`document.querySelector('#btn-sort').click(); true`);
  await sleep(350);
  check('sort restores the order', (await names()) === 'IMG_2.jpg,IMG_7.jpg,IMG_12.jpg', await names());
  await ev(`window.addEventListener('pointerdown', (e) => { window.__pid = e.pointerId; }, { capture: true }); true`);
  await drag(160, async () => {
    await ev(`document.querySelectorAll('#strip .thumb')[0].dispatchEvent(new PointerEvent('pointercancel', { pointerId: __pid, bubbles: true })); true`);
    await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: at[0] + 160, y: at[1], button: 'left', buttons: 0, clickCount: 1 });
  });
  check('pointercancel puts the photo back', (await names()) === 'IMG_2.jpg,IMG_7.jpg,IMG_12.jpg', await names());
  check('no transforms left behind', (await ev(`[...document.querySelectorAll('#strip .thumb')].every(t => !t.style.transform)`)) === true);

  // 6. camera: shutter and Space capture; Space on a focused button presses that button
  await reset();
  await ev(`document.querySelector('#btn-camera').click(); true`);
  check('camera starts', await until(`${active('camera')} && !document.querySelector('#shutter').disabled`, 10000));
  await ev(`document.querySelector('#shutter').click(); true`);
  await sleep(400);
  await ev(`document.activeElement.blur(); true`);
  await key(' ', 'Space', 32);
  check('two shots', await until(`document.querySelectorAll('#shots li').length === 2`, 3000));
  await ev(`document.querySelector('#cam-undo').focus(); true`);
  await key(' ', 'Space', 32);
  await sleep(400);
  check('Space on the focused Undo button undoes, not shoots', (await ev(`document.querySelectorAll('#shots li').length`)) === 1,
    String(await ev(`document.querySelectorAll('#shots li').length`)));
  await ev(`document.querySelector('#cam-back').focus(); true`);
  await key(' ', 'Space', 32);
  check('Space on the focused Back button leaves the camera', await until(active('home'), 3000));
  check('camera stopped on leaving', (await ev(`!document.querySelector('#video').srcObject`)) === true);
  check('the shot is in the tray', /camera_01\.jpg/.test(await names()), await names());

  // 7. desktop "Choose a folder" (pywebview bridge faked): a big folder reads only the photos that fit
  await reset();
  await ev(`(() => { window.pywebview = { api: { pick_folder: async () => [
    ...Array.from({ length: 40 }, (_, k) => ({ name: 'IMG_' + (k + 1) + '.jpg', size: 1, modified: k, url: '/gui/icon-192.png?' + k })),
    { name: 'notes.txt', size: 1, modified: 0, url: null }] } }; return true; })()`);
  await ev(`document.querySelector('#btn-folder').click(); true`);
  check('a big folder adds the first 30 photos', await until(`document.querySelectorAll('#strip .thumb').length === 30`, 10000),
    String(await ev(`document.querySelectorAll('#strip .thumb').length`)));
  check('a big folder reads only those 30', (await ev(`__calls.filter(c => c.startsWith('GET /gui/icon-192.png')).length`)) === 30,
    String(await ev(`__calls.filter(c => c.startsWith('GET /gui/icon-192.png')).length`)));
  check('the rest are named in a message', /At most 30 photos at once: 10 photos not added/.test(
    await ev(`document.querySelector('#toast').textContent`)), await ev(`document.querySelector('#toast').textContent`));
  check('folder photos in natural order', (await names()).startsWith('IMG_1.jpg,IMG_2.jpg,IMG_3.jpg'), await names());
  check('folder photos load', await until(`document.querySelectorAll('#strip .thumb[data-state="ready"]').length === 30`, 30000));

  // 8. phone: swiping the strip scrolls it, holding a photo moves it; layout and wording fit a touch screen
  await send('Emulation.setDeviceMetricsOverride', { width: 375, height: 760, deviceScaleFactor: 2, mobile: true });
  await send('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 5 });
  await reset();
  check('phone wording', (await ev(`document.querySelector('#drop-title').textContent`)) === 'Add photos'
    && !(await ev(`document.querySelector('#btn-folder').checkVisibility()`)));
  await setFiles(['copy_1.jpg', 'copy_2.jpg', 'copy_3.jpg', 'copy_4.jpg']);
  await until(`document.querySelectorAll('#strip .thumb[data-state="ready"]').length === 4`);
  await sleep(500);
  const touch = async (type, x, y) => send('Input.dispatchTouchEvent', { type, touchPoints: type === 'touchEnd' ? [] : [{ x, y }] });
  const mid = async (k) => JSON.parse(await ev(`(() => { const r = document.querySelectorAll('#strip .thumb')[${k}].getBoundingClientRect(); return JSON.stringify([r.left + 60, r.top + 50]); })()`));
  const swipe = async (x, y, dx, hold) => {
    await touch('touchStart', x, y);
    await sleep(hold);
    for (let k = 1; k <= 12; k++) { await touch('touchMove', x + (dx * k) / 12, y); await sleep(16); }
    await touch('touchEnd');
    await sleep(500);
  };
  const four = 'copy_1.jpg,copy_2.jpg,copy_3.jpg,copy_4.jpg';
  await ev(`document.querySelector('#strip').scrollIntoView({ block: 'center' }); true`);
  await sleep(200);
  let m = await mid(1);
  await swipe(m[0], m[1], -150, 0);
  check('a swipe scrolls the photos', (await ev(`document.querySelector('#strip').scrollLeft`)) > 60, String(await ev(`document.querySelector('#strip').scrollLeft`)));
  check('a swipe keeps the order', (await names()) === four, await names());
  await ev(`document.querySelector('#strip').scrollLeft = 0; true`);
  await sleep(300);
  m = await mid(0);
  await swipe(m[0], m[1], 150, 450);
  check('holding a photo, then dragging, moves it', (await names()) === 'copy_2.jpg,copy_1.jpg,copy_3.jpg,copy_4.jpg', await names());
  const edge = JSON.parse(await ev(`JSON.stringify([document.querySelector('#btn-stitch').getBoundingClientRect().left, document.querySelector('#tray').getBoundingClientRect().left])`));
  check('the Stitch button lines up with the tray', Math.abs(edge[0] - edge[1]) < 1, edge.join(' vs '));
  check('inputs do not make iOS zoom in (16 px)', (await ev(`parseFloat(getComputedStyle(document.querySelector('#fov')).fontSize)`)) >= 16);
  check('no sideways page scroll', (await ev(`document.documentElement.scrollWidth`)) <= 375);
  await ev(`(() => { const md = navigator.mediaDevices, g = md.getUserMedia.bind(md); md.getUserMedia = (c) => { window.__cam = c; return g(c); };
    document.querySelector('#btn-camera').click(); return true; })()`);
  await until(`${active('camera')} && !document.querySelector('#shutter').disabled`, 10000);
  check('a phone opens its rear camera', (await ev(`window.__cam?.video?.facingMode?.ideal`)) === 'environment');
  await ev(`document.querySelector('#shutter').click(); true`);
  await until(`document.querySelectorAll('#shots li').length === 1`, 3000);
  const pill = JSON.parse(await ev(`(() => { const a = document.querySelector('#cam-hint').getBoundingClientRect(), b = document.querySelector('#viewer').getBoundingClientRect(); return JSON.stringify([a.left - b.left, b.right - a.right]); })()`));
  check('the camera hint fits in the viewer', Math.min(...pill) >= 0, pill.join(', '));

  check('no page errors', pageErrors.length === 0, pageErrors.join(' | '));
}

try {
  await main();
} catch (e) {
  console.log('FAIL exception ::', e.message);
  failures++;
} finally {
  ws?.close();
  chrome.kill();
  await sleep(300);
  rmSync(profile, { recursive: true, force: true });
}
console.log(failures ? `${failures} failed` : 'all passed');
process.exit(failures ? 1 : 0);
