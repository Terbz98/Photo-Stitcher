"""GUI end to end in headless Chrome (tests/gui/e2e.mjs). Opt-in: SEAMLINE_E2E=1 (needs Chrome and node,
and a Chrome that can reach 127.0.0.1, i.e. not inside a network sandbox)."""
import os
import shutil
import subprocess
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

import app
from stitch import load
from synth import make_chain

HERE = Path(__file__).resolve().parent
CHROME = os.environ.get('CHROME', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')

pytestmark = pytest.mark.skipif(
    os.environ.get('SEAMLINE_E2E') != '1' or shutil.which('node') is None or not Path(CHROME).exists(),
    reason='set SEAMLINE_E2E=1 (needs node and Chrome)')


def write(path, rgb):
    cv2.imwrite(str(path), (np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)[:, :, ::-1])


def site_server(tmp_path):
    """The web version (packaging/build_site.py) on a plain static file server, like GitHub Pages."""
    import functools
    import http.server
    import importlib.util
    spec = importlib.util.spec_from_file_location('build_site', HERE.parent / 'packaging' / 'build_site.py')
    bs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bs)
    site = bs.build(tmp_path / 'site')
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass
    class Backlog(http.server.ThreadingHTTPServer):
        request_queue_size = 128            # the worker fetches its modules at once; the default 5 drops some
    handler = functools.partial(Quiet, directory=str(site))
    return Backlog(('127.0.0.1', 0), handler)


@pytest.mark.parametrize('version', ['server', 'web'])
def test_gui_end_to_end(tmp_path, version):
    imgs, _ = make_chain(load(HERE.parent / 'data' / 'base' / 'sea.jpg', width=0), 3, size=(400, 520),
                         overlap=0.4, seed=1)
    for k, im in zip((2, 7, 12), imgs):
        write(tmp_path / ('IMG_%d.jpg' % k), im)
    for k in range(2):
        write(tmp_path / ('wall_%d.png' % k), np.full((400, 600, 3), 0.5 + 0.004 * k))
    from test_robust import exif_jpeg
    for k, im in enumerate(imgs[:2]):
        (tmp_path / ('exif_%d.jpg' % (k + 1))).write_bytes(exif_jpeg(26, img=(np.clip(im, 0, 1) * 255).round().astype(np.uint8)))
    (tmp_path / 'notes.gif').write_bytes(b'GIF89a')
    for k in range(1, 7):
        shutil.copy(tmp_path / 'IMG_2.jpg', tmp_path / ('copy_%d.jpg' % k))
    server = app.make_server(0) if version == 'server' else site_server(tmp_path)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        url = 'http://127.0.0.1:%d/%s' % (server.server_address[1], '?web' if version == 'web' else '')
        env = dict(os.environ, E2E_SLOW='6' if version == 'web' else '1')
        r = subprocess.run(['node', str(HERE / 'gui' / 'e2e.mjs'), url, str(tmp_path)],
                           capture_output=True, text=True, timeout=240 if version == 'server' else 900, env=env)
    finally:
        server.shutdown()
        server.server_close()
    print(r.stdout)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]
