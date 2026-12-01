// Web version: runs the Python pipeline (webstitch.py) in Pyodide, off the page's main thread.
// Messages: {n, op: 'photo', pid, name, bytes} -> {n, result}; {n, op: 'stitch', job} -> {n, result, pano?}.
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.29.0/full/';
const MODULES = ['webstitch', 'photos', 'stitch', 'blend', 'features', 'harris', 'homography', 'imfilter', 'cylinder', 'seam', 'warp'];

importScripts(PYODIDE + 'pyodide.js');

const ready = (async () => {
  const py = await loadPyodide({ indexURL: PYODIDE });
  await py.loadPackage(['numpy', 'opencv-python']);
  py.FS.mkdirTree('/seamline/code');
  py.FS.mkdirTree('/seamline/in');
  await Promise.all(MODULES.map(async (m) => {
    const r = await fetch(new URL(`../py/${m}.py`, self.location));
    if (!r.ok) throw new Error(`${m}.py: ${r.status}`);
    py.FS.writeFile(`/seamline/code/${m}.py`, await r.text());
  }));
  py.runPython("import sys; sys.path.insert(0, '/seamline/code'); import webstitch");
  return { py, ws: py.pyimport('webstitch') };
})();
ready.then(() => postMessage({ ready: true }), (e) => postMessage({ ready: false, error: String(e.message || e) }));

onmessage = async ({ data }) => {
  const { n } = data;
  try {
    const { py, ws } = await ready;
    if (data.op === 'photo') {
      const path = `/seamline/in/${data.pid}`;
      py.FS.writeFile(path, new Uint8Array(data.bytes));
      postMessage({ n, result: JSON.parse(ws.add_photo(data.pid, data.name, path)) });
    } else if (data.op === 'stitch') {
      const result = JSON.parse(ws.run_job(JSON.stringify(data.job)));
      if (result.state !== 'done') { postMessage({ n, result }); return; }
      const pano = py.FS.readFile(result.pano_path);
      postMessage({ n, result, pano }, [pano.buffer]);
    }
  } catch (e) {
    postMessage({ n, error: String(e.message || e) });
  }
};
