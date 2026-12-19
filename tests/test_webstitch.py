"""Web version: webstitch.py is what gui/worker.js calls inside Pyodide; here it runs in CPython. The page side
(gui/webapi.js) is checked by the browser test against the built site (test_gui_e2e.py, SEAMLINE_E2E=1)."""
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

import stitch
import webstitch
from test_app import chain_jpgs, encode_rgb  # noqa: F401  (fixture)

HERE = Path(__file__).resolve().parent
GUI = HERE.parent / 'code' / 'gui'


@pytest.fixture
def ws(tmp_path):
    webstitch.reset(tmp_path)
    yield webstitch
    webstitch.reset(tmp_path)


def add(ws, tmp_path, pid, name, data):
    p = tmp_path / ('in_' + pid)
    p.write_bytes(data)
    return json.loads(ws.add_photo(pid, name, str(p)))


def png(h, w, value=128):
    ok, buf = cv2.imencode('.png', np.full((h, w, 3), value, np.uint8))
    return buf.tobytes()


def test_add_photo_reports_size_and_keeps_name(ws, tmp_path):
    assert add(ws, tmp_path, 'a' * 32, 'IMG_1.png', png(60, 90)) == {'id': 'a' * 32, 'name': 'IMG_1.png',
                                                                       'width': 90, 'height': 60, 'fov': None}


@pytest.mark.parametrize('name,data,msg', [
    ('x.heic', b'1234ftypheic', 'HEIC is not supported'),
    ('x.gif', b'GIF89a', 'unsupported type'),
    ('x.jpg', b'not an image', 'not a readable image'),
    ('x.jpg', b'', 'empty upload')])
def test_add_photo_rejects_like_the_server(ws, tmp_path, name, data, msg):
    r = add(ws, tmp_path, 'b' * 32, name, data)
    assert msg in r['error'] and r['error'].startswith(name)


def test_job_done_returns_pano_and_info(ws, tmp_path, chain_jpgs):
    ids = ['%032d' % k for k in range(3)]
    for i, d in zip(ids, chain_jpgs):
        assert 'error' not in add(ws, tmp_path, i, 'p%s.jpg' % i[-1], d)
    r = json.loads(ws.run_job(json.dumps({'id': 'j' * 32, 'photos': ids, 'blend': 'seam', 'fov': None})))
    assert r['state'] == 'done', r
    pano = Path(r['pano_path']).read_bytes()
    assert pano[:3] == b'\xff\xd8\xff'
    img = cv2.imdecode(np.frombuffer(pano, np.uint8), cv2.IMREAD_COLOR)
    assert r['info'] == {'photos': 3, 'width': img.shape[1], 'height': img.shape[0], 'blend': 'seam', 'fov': None,
                         'approximate': []}


def test_job_failure_names_the_photos_not_the_stored_paths(ws, tmp_path, monkeypatch):
    monkeypatch.setattr(ws, 'stitch_args', lambda blend, fov, budget=None: ['--blend', blend])      # without --best-effort
    ids = ['c' * 32, 'd' * 32]
    add(ws, tmp_path, ids[0], 'wall_0.png', png(200, 300, 120))
    add(ws, tmp_path, ids[1], 'wall_1.png', png(200, 300, 121))
    r = json.loads(ws.run_job(json.dumps({'id': 'k' * 32, 'photos': ids, 'blend': 'feather', 'fov': None})))
    assert r['state'] == 'failed'
    assert 'wall_0.png' in r['error'] and 'wall_1.png' in r['error'] and str(tmp_path) not in r['error']
    assert not r['error'].startswith('FAILED')


def test_job_fov_too_wide_is_a_failure_message(ws, tmp_path, chain_jpgs):
    ids = ['%032d' % k for k in range(2)]
    for i, d in zip(ids, chain_jpgs):
        add(ws, tmp_path, i, 'p.jpg', d)
    r = json.loads(ws.run_job(json.dumps({'id': 'm' * 32, 'photos': ids, 'blend': 'feather', 'fov': 170})))
    assert r['state'] == 'failed' and 'too wide' in r['error']


@pytest.mark.parametrize('job', [{'photos': ['e' * 32, 'f' * 32]},              # unknown ids
                                 {'photos': ['%032d' % 0], 'blend': 'feather'},  # one photo
                                 {'photos': ['%032d' % 0, '%032d' % 1], 'blend': 'nope'}])
def test_job_bad_input_is_failed_not_an_exception(ws, tmp_path, chain_jpgs, job):
    for k in range(2):
        add(ws, tmp_path, '%032d' % k, 'p.jpg', chain_jpgs[k])
    r = json.loads(ws.run_job(json.dumps({'id': 'n' * 32, 'blend': 'feather', 'fov': None, **job})))
    assert r['state'] == 'failed' and r['error']


def test_job_writes_no_match_figure_and_restores_stitch(ws, tmp_path, chain_jpgs):
    ids = ['%032d' % k for k in range(2)]
    for i, d in zip(ids, chain_jpgs):
        add(ws, tmp_path, i, 'p.jpg', d)
    before = (stitch.match_figure, stitch.match_figure_chain)
    r = json.loads(ws.run_job(json.dumps({'id': 'o' * 32, 'photos': ids, 'blend': 'feather', 'fov': None})))
    assert r['state'] == 'done'
    assert not list(Path(r['pano_path']).parent.glob('*_matches.png'))     # matplotlib is not loaded in the page
    assert (stitch.match_figure, stitch.match_figure_chain) == before


def test_worker_loads_every_module_the_pipeline_imports():
    """worker.js copies a fixed list of .py files into Pyodide; it must cover webstitch's own imports."""
    listed = set(re.search(r'const MODULES = \[([^\]]*)\]', (GUI / 'worker.js').read_text()).group(1)
                 .replace("'", '').replace(' ', '').split(','))
    code = HERE.parent / 'code'
    need, todo = set(), ['webstitch']
    while todo:
        m = todo.pop()
        if m in need:
            continue
        need.add(m)
        src = (code / (m + '.py')).read_text()
        todo += [x for x in re.findall(r'^(?:from|import) (\w+)', src, re.M) if (code / (x + '.py')).is_file()]
    assert need <= listed, sorted(need - listed)


def test_site_has_the_page_and_every_module(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location('build_site', HERE.parent / 'packaging' / 'build_site.py')
    bs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bs)
    out = bs.build(tmp_path / 'site')
    html = (out / 'index.html').read_text()
    for ref in re.findall(r'(?:href|src)="(gui/[^"]+)"', html):
        assert (out / ref).is_file(), ref
    assert not re.search(r'(?:href|src)="/', html)              # relative: Pages serves under /Photo-Stitcher/
    assert sorted(p.stem for p in (out / 'py').glob('*.py')) == sorted(bs.modules())
    assert (out / 'gui' / 'worker.js').is_file() and (out / 'gui' / 'webapi.js').is_file()
