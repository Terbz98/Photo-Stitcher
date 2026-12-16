import http.client
import io
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import cv2
import numpy as np
import pytest

import app
import stitch
from synth import make_chain


@pytest.fixture(autouse=True)
def no_browser(monkeypatch):
    def boom(*a, **k):
        raise AssertionError('a browser was launched')
    monkeypatch.setattr(app, 'open_browser', boom)
    monkeypatch.setattr(app.webbrowser, 'open', boom)


@pytest.fixture
def gui(tmp_path):
    d = tmp_path / 'gui'
    (d / 'sub').mkdir(parents=True)
    (d / 'index.html').write_text('<h1>hi</h1>')
    (d / 'app.js').write_text('1')
    (d / 'style.css').write_text('a{}')
    (d / 'sub' / 'icon.svg').write_text('<svg/>')
    (tmp_path / 'secret.txt').write_text('secret')
    return d


@pytest.fixture
def srv(gui):
    s = app.make_server(0, gui_dir=gui)
    t = threading.Thread(target=s.serve_forever, kwargs={'poll_interval': 0.01}, daemon=True)
    t.start()
    yield s
    s.shutdown()
    s.server_close()
    t.join(5)


def req(srv, method, path, body=None, headers=None):
    c = http.client.HTTPConnection('127.0.0.1', srv.server_address[1], timeout=20)
    try:
        c.request(method, path, body=body, headers=headers or {})
        r = c.getresponse()
        data = r.read()
        return r.status, r, data
    finally:
        c.close()


def jreq(srv, method, path, obj=None, headers=None):
    body = None if obj is None else json.dumps(obj).encode()
    status, r, data = req(srv, method, path, body, headers)
    assert r.getheader('Content-Type') == 'application/json; charset=utf-8'
    return status, json.loads(data)


# --- static, host check, routing ---------------------------------------------------------------

def test_index_served(srv):
    status, r, data = req(srv, 'GET', '/')
    assert status == 200 and data == b'<h1>hi</h1>'
    assert r.getheader('Content-Type') == 'text/html; charset=utf-8'
    assert r.getheader('Cache-Control') == 'no-store'


@pytest.mark.parametrize('path, ctype', [('/gui/app.js', 'text/javascript; charset=utf-8'),
                                          ('/gui/style.css', 'text/css; charset=utf-8'),
                                          ('/gui/sub/icon.svg', 'image/svg+xml')])
def test_static_content_types(srv, path, ctype):
    status, r, _ = req(srv, 'GET', path)
    assert status == 200 and r.getheader('Content-Type') == ctype
    assert r.getheader('Cache-Control') == 'no-store'


@pytest.mark.parametrize('path', ['/gui/../secret.txt', '/gui/%2e%2e/secret.txt', '/gui/..%2fsecret.txt',
                                  '/gui/sub/../../secret.txt', '/gui/missing.js', '/gui/sub', '/gui/a%00b'])
def test_static_outside_or_missing_is_404(srv, path):
    status, body = jreq(srv, 'GET', path)
    assert status == 404 and 'error' in body


def test_bad_host_is_403(srv):
    for host in ('evil.com', 'evil.com:80', 'localhost.evil.com', ''):
        status, body = jreq(srv, 'GET', '/', headers={'Host': host})
        assert status == 403 and 'error' in body, host


@pytest.mark.parametrize('host', ['localhost', 'localhost:1234', '127.0.0.1', '127.0.0.1:9'])
def test_good_hosts(srv, host):
    assert req(srv, 'GET', '/', headers={'Host': host})[0] == 200


def test_unknown_route_404_wrong_method_405(srv):
    assert jreq(srv, 'GET', '/nope')[0] == 404
    assert jreq(srv, 'GET', '/api/photos')[0] == 405
    assert jreq(srv, 'PUT', '/api/photos')[0] == 405
    assert jreq(srv, 'POST', '/')[0] == 405
    assert jreq(srv, 'DELETE', '/api/nothing')[0] == 404
    assert jreq(srv, 'DELETE', '/api/jobs')[0] == 405


def test_cleanup_removes_own_temp_dir_only(tmp_path, gui):
    s = app.make_server(0, gui_dir=gui)
    wd = s.work_dir
    assert wd.is_dir()
    s.server_close()
    assert not wd.exists()
    mine = tmp_path / 'mine'
    mine.mkdir()
    s = app.make_server(0, gui_dir=gui, work_dir=mine)
    s.server_close()
    assert mine.is_dir()


def test_binds_loopback_only(srv):
    assert srv.server_address[0] == '127.0.0.1'


# --- photos --------------------------------------------------------------------------------------

def encode(ext, h=60, w=90, v=100):
    ok, buf = cv2.imencode(ext, np.full((h, w, 3), v, np.uint8))
    assert ok
    return buf.tobytes()


def upload(srv, data, name='a.jpg'):
    status, r, body = req(srv, 'POST', '/api/photos', data, {'X-Filename': urllib.parse.quote(name)})
    assert r.getheader('Content-Type') == 'application/json; charset=utf-8'
    return status, json.loads(body)


@pytest.mark.parametrize('ext', ['.jpg', '.png'])
def test_upload_ok(srv, ext):
    status, body = upload(srv, encode(ext), 'IMG 1\u00e9' + ext.upper())
    assert status == 201
    assert re.fullmatch('[0-9a-f]{32}', body['id'])
    assert body['name'] == 'IMG 1\u00e9' + ext.upper()
    assert (body['width'], body['height']) == (90, 60)
    assert list((srv.work_dir / 'photos').glob(body['id'] + '*'))


def test_upload_reports_full_resolution(srv):
    status, body = upload(srv, encode('.png', h=900, w=1600))
    assert status == 201 and (body['width'], body['height']) == (1600, 900)


def test_upload_unreadable_bytes_deleted(srv):
    status, body = upload(srv, b'this is not an image', 'x.jpg')
    assert status == 400 and 'x.jpg' in body['error']
    assert not list((srv.work_dir / 'photos').glob('*'))


def test_upload_empty_body(srv):
    status, body = upload(srv, b'', 'x.jpg')
    assert status == 400 and 'empty' in body['error']


def test_upload_unsupported_extension(srv):
    status, body = upload(srv, encode('.png'), 'x.gif')
    assert status == 400
    for ext in ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'):
        assert ext in body['error']


def test_upload_no_extension(srv):
    assert upload(srv, encode('.png'), 'x')[0] == 400


def test_upload_heic_by_name(srv):
    status, body = upload(srv, encode('.png'), 'IMG_1.HEIC')
    assert status == 400 and 'HEIC' in body['error'] and 'not supported' in body['error']
    assert 'JPEG' in body['error'] and 'Most Compatible' in body['error']


@pytest.mark.parametrize('brand', [b'heic', b'heix', b'hevc', b'heim', b'heis', b'mif1', b'msf1'])
def test_upload_heic_by_magic_under_jpg_name(srv, brand):
    status, body = upload(srv, b'\x00\x00\x00\x18ftyp' + brand + b'\x00' * 20, 'IMG_1.jpg')
    assert status == 400 and 'HEIC' in body['error'] and 'Most Compatible' in body['error']


def test_upload_non_heic_ftyp_is_not_heic(srv):
    status, body = upload(srv, b'\x00\x00\x00\x18ftypmp42' + b'\x00' * 20, 'IMG_1.jpg')
    assert status == 400 and 'HEIC' not in body['error']


def test_upload_too_large_rejected_before_body(srv):
    c = http.client.HTTPConnection('127.0.0.1', srv.server_address[1], timeout=10)
    c.putrequest('POST', '/api/photos')
    c.putheader('Content-Length', str(app.MAX_UPLOAD_BYTES + 1))
    c.putheader('X-Filename', 'big.jpg')
    c.endheaders()
    r = c.getresponse()
    assert r.status == 413 and 'error' in json.loads(r.read())
    c.close()


def test_upload_missing_content_length(srv):
    c = http.client.HTTPConnection('127.0.0.1', srv.server_address[1], timeout=10)
    c.putrequest('POST', '/api/photos')
    c.putheader('X-Filename', 'a.jpg')
    c.endheaders()
    r = c.getresponse()
    assert r.status == 411 and 'error' in json.loads(r.read())
    c.close()


def test_upload_bad_content_length(srv):
    c = http.client.HTTPConnection('127.0.0.1', srv.server_address[1], timeout=10)
    c.putrequest('POST', '/api/photos')
    c.putheader('Content-Length', 'abc')
    c.endheaders()
    assert c.getresponse().status == 400
    c.close()


def test_upload_traversal_name_stays_in_photos(srv):
    status, body = upload(srv, encode('.png'), '../../evil.png')
    assert status == 201 and body['name'] == '../../evil.png'
    assert [p.parent for p in srv.work_dir.rglob('*.png')] == [srv.work_dir / 'photos']


# --- jobs ----------------------------------------------------------------------------------------

BASE = Path(__file__).resolve().parent.parent / 'data' / 'base'
SLEEP = [sys.executable, '-c', 'import time; time.sleep(30)']


@pytest.fixture(scope='module')
def chain_jpgs():
    imgs, _ = make_chain(stitch.load(BASE / 'sea.jpg', width=0), 3, size=(300, 400), overlap=0.4, seed=1)
    return [encode_rgb(im) for im in imgs]


def encode_rgb(rgb):
    bgr = np.ascontiguousarray((rgb * 255).round().astype(np.uint8)[:, :, ::-1])
    ok, buf = cv2.imencode('.jpg', bgr)
    assert ok
    return buf.tobytes()


def upload_all(srv, datas, names=None):
    ids = []
    for i, d in enumerate(datas):
        status, body = upload(srv, d, names[i] if names else 'p%d.jpg' % i)
        assert status == 201, body
        ids.append(body['id'])
    return ids


def start(srv, ids, blend='feather', fov=None):
    status, body = jreq(srv, 'POST', '/api/jobs', {'photos': ids, 'blend': blend, 'fov': fov})
    assert status == 202, body
    assert re.fullmatch('[0-9a-f]{32}', body['id'])
    return body['id']


def wait(srv, jid, timeout=60):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        status, body = jreq(srv, 'GET', '/api/jobs/' + jid)
        assert status == 200
        if body['state'] != 'running':
            return body
        time.sleep(0.05)
    raise AssertionError('job still running')


def test_stitch_cmd(tmp_path):
    cmd = app.stitch_cmd(['a.jpg', 'b.jpg'], tmp_path, 'seam', None)
    assert cmd == [sys.executable, str(Path(app.__file__).resolve().parent / 'stitch.py'), 'a.jpg', 'b.jpg',
                   '--out', str(tmp_path), '--name', 'pano', '--blend', 'seam', '--anms', '--rgb-gain', '--retry', '--best-effort', '--budget', '10.0']
    assert app.stitch_cmd(['a'], tmp_path, 'feather', 90.5)[-4:] == ['--fov', '90.5', '--model', 'similarity']


def test_job_done_end_to_end(srv, chain_jpgs):
    ids = upload_all(srv, chain_jpgs)
    jid = start(srv, ids, 'seam')
    body = wait(srv, jid)
    assert body['state'] == 'done', body
    assert 'error' not in body and body['elapsed_s'] > 0
    info = body['info']
    assert info['photos'] == 3 and info['blend'] == 'seam' and info['fov'] is None
    status, r, data = req(srv, 'GET', '/api/jobs/%s/pano.jpg' % jid)
    assert status == 200 and r.getheader('Content-Type') == 'image/jpeg'
    assert r.getheader('Content-Disposition') is None
    pano = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert pano.shape[1] == info['width'] and pano.shape[0] == info['height']
    assert pano.shape[1] > 400 and pano.shape[0] > 200
    assert body['elapsed_s'] == wait(srv, jid)['elapsed_s']        # the clock stops when the job ends


def test_job_failed_error_uses_original_names(srv, monkeypatch):
    monkeypatch.setattr(app, 'stitch_args', lambda blend, fov: ['--blend', blend])     # without --best-effort
    grey = encode('.jpg', 200, 300, 128)
    ids = upload_all(srv, [grey, grey], ['left side.jpg', 'right.jpg'])
    body = wait(srv, start(srv, ids))
    assert body['state'] == 'failed' and 'info' not in body
    err = body['error']
    assert not err.startswith('FAILED') and 'left side.jpg' in err and 'right.jpg' in err
    assert '/photos/' not in err and str(srv.work_dir) not in err


def test_job_fov_over_limit_reported(srv, chain_jpgs):
    body = wait(srv, start(srv, upload_all(srv, chain_jpgs), fov=150))
    assert body['state'] == 'failed' and 'fov' in body['error'].lower()


def test_job_fov_passed_to_info(srv, chain_jpgs):
    body = wait(srv, start(srv, upload_all(srv, chain_jpgs), fov=70))
    assert body['state'] == 'done' and body['info']['fov'] == 70


def test_failed_fallbacks(srv, monkeypatch):
    ids = upload_all(srv, [encode('.jpg')] * 2)
    for code, want in (('import sys; sys.exit(3)', 'stitch failed (exit 3)'),
                       ('import sys; print("a\\nboom", file=sys.stderr); sys.exit(1)', 'boom'),
                       ('import sys; print("x FAILED: y", file=sys.stderr); sys.exit(1)', 'x FAILED: y'),
                       ('import sys; print("noise\\nFAILED: real one\\n", file=sys.stderr); sys.exit(1)',
                        'real one')):
        monkeypatch.setattr(app, 'stitch_cmd', lambda *a, code=code: [sys.executable, '-c', code])
        body = wait(srv, start(srv, ids))
        assert body['state'] == 'failed' and body['error'] == want


def test_pano_404_unless_done(srv, monkeypatch):
    monkeypatch.setattr(app, 'stitch_cmd', lambda *a: SLEEP)
    jid = start(srv, upload_all(srv, [encode('.jpg')] * 2))
    assert jreq(srv, 'GET', '/api/jobs/%s/pano.jpg' % jid)[0] == 404
    assert jreq(srv, 'DELETE', '/api/jobs/' + jid)[0] == 200
    assert jreq(srv, 'GET', '/api/jobs/%s/pano.jpg' % jid)[0] == 404
    assert jreq(srv, 'GET', '/api/jobs/%s/pano.jpg' % ('0' * 32))[0] == 404


def test_cancel_running_job(srv, monkeypatch):
    monkeypatch.setattr(app, 'stitch_cmd', lambda *a: SLEEP)
    jid = start(srv, upload_all(srv, [encode('.jpg')] * 2))
    assert jreq(srv, 'GET', '/api/jobs/' + jid)[1]['state'] == 'running'
    proc = srv.jobs[jid].proc
    t0 = time.monotonic()
    status, body = jreq(srv, 'DELETE', '/api/jobs/' + jid)
    assert status == 200 and body['state'] == 'cancelled'
    assert proc.poll() is not None
    assert time.monotonic() - t0 < app.KILL_GRACE_S      # terminated at once, not killed after the grace time
    time.sleep(0.2)
    assert wait(srv, jid)['state'] == 'cancelled'


def test_cancel_finished_job_keeps_state(srv, monkeypatch):
    monkeypatch.setattr(app, 'stitch_cmd', lambda *a: [sys.executable, '-c', 'import sys; sys.exit(1)'])
    jid = start(srv, upload_all(srv, [encode('.jpg')] * 2))
    assert wait(srv, jid)['state'] == 'failed'
    status, body = jreq(srv, 'DELETE', '/api/jobs/' + jid)
    assert status == 200 and body['state'] == 'failed'


def test_new_job_cancels_previous(srv, monkeypatch):
    monkeypatch.setattr(app, 'stitch_cmd', lambda *a: SLEEP)
    ids = upload_all(srv, [encode('.jpg')] * 2)
    first = start(srv, ids)
    proc = srv.jobs[first].proc
    second = start(srv, ids)
    assert proc.poll() is not None
    assert jreq(srv, 'GET', '/api/jobs/' + first)[1]['state'] == 'cancelled'
    assert jreq(srv, 'GET', '/api/jobs/' + second)[1]['state'] == 'running'


def test_job_timeout(srv, monkeypatch):
    monkeypatch.setattr(app, 'stitch_cmd', lambda *a: SLEEP)
    monkeypatch.setattr(app, 'JOB_TIMEOUT_S', 0.3)
    jid = start(srv, upload_all(srv, [encode('.jpg')] * 2))
    proc = srv.jobs[jid].proc
    body = wait(srv, jid)
    assert body['state'] == 'failed' and 'took over' in body['error']
    assert proc.poll() is not None


def test_server_close_kills_running_job(gui, monkeypatch):
    monkeypatch.setattr(app, 'stitch_cmd', lambda *a: SLEEP)
    s = app.make_server(0, gui_dir=gui)
    t = threading.Thread(target=s.serve_forever, kwargs={'poll_interval': 0.01}, daemon=True)
    t.start()
    jid = start(s, upload_all(s, [encode('.jpg')] * 2))
    proc = s.jobs[jid].proc
    s.shutdown()
    s.server_close()
    t.join(5)
    assert proc.poll() is not None


def test_unknown_job(srv):
    for method in ('GET', 'DELETE'):
        assert jreq(srv, method, '/api/jobs/' + '0' * 32)[0] == 404
    assert jreq(srv, 'GET', '/api/jobs/abc')[0] == 404
    assert jreq(srv, 'POST', '/api/jobs/' + '0' * 32)[0] == 405


@pytest.fixture
def two(srv):
    return upload_all(srv, [encode('.jpg')] * 2)


@pytest.mark.parametrize('mutate', [
    lambda ids: {'photos': ids[:1], 'blend': 'seam', 'fov': None},
    lambda ids: {'photos': [], 'blend': 'seam', 'fov': None},
    lambda ids: {'photos': [ids[0], ids[0]], 'blend': 'seam', 'fov': None},
    lambda ids: {'photos': ids + ['0' * 32], 'blend': 'seam', 'fov': None},
    lambda ids: {'photos': ids + ['../x'], 'blend': 'seam', 'fov': None},
    lambda ids: {'photos': ids + [5], 'blend': 'seam', 'fov': None},
    lambda ids: {'photos': 'ab', 'blend': 'seam', 'fov': None},
    lambda ids: {'blend': 'seam', 'fov': None},
    lambda ids: {'photos': ids, 'blend': 'median', 'fov': None},
    lambda ids: {'photos': ids, 'fov': None},
    lambda ids: {'photos': ids, 'blend': ['seam'], 'fov': None},
    lambda ids: {'photos': ids, 'blend': 'seam', 'fov': 0},
    lambda ids: {'photos': ids, 'blend': 'seam', 'fov': -5},
    lambda ids: {'photos': ids, 'blend': 'seam', 'fov': 180},
    lambda ids: {'photos': ids, 'blend': 'seam', 'fov': 'x'},
    lambda ids: {'photos': ids, 'blend': 'seam', 'fov': True},
    lambda ids: {'photos': ids, 'blend': 'seam', 'fov': float('nan')},
    lambda ids: {'photos': ids, 'blend': 'seam', 'fov': float('inf')},
    lambda ids: [ids],
])
def test_job_bad_input(srv, two, mutate):
    status, body = jreq(srv, 'POST', '/api/jobs', mutate(two))
    assert status == 400 and body['error']


def test_job_too_many_photos(srv):
    ids = upload_all(srv, [encode('.jpg')] * 2)
    assert jreq(srv, 'POST', '/api/jobs', {'photos': ids * 16, 'blend': 'seam', 'fov': None})[0] == 400
    pid = upload_all(srv, [encode('.jpg')])[0]
    many = [pid] + [upload_all(srv, [encode('.jpg')])[0] for _ in range(30)]
    assert len(many) == 31
    assert jreq(srv, 'POST', '/api/jobs', {'photos': many, 'blend': 'seam', 'fov': None})[0] == 400


@pytest.mark.parametrize('body', [b'{not json', b'', b'\xff\xfe'])
def test_job_bad_json(srv, body):
    status, r, data = req(srv, 'POST', '/api/jobs', body)
    assert status == 400 and 'error' in json.loads(data)


def test_main_opens_browser_unless_told_not_to(monkeypatch, capsys):
    opened = []
    monkeypatch.setattr(app, 'open_browser', opened.append)
    monkeypatch.setattr(app.Server, 'serve_forever', lambda self, *a, **k: (_ for _ in ()).throw(KeyboardInterrupt))
    app.main(['--port', '0', '--no-browser'])
    assert opened == [] and 'http://127.0.0.1:' in capsys.readouterr().out
    app.main(['--port', '0'])
    assert len(opened) == 1 and opened[0].startswith('http://127.0.0.1:')


def test_open_browser_chrome_app_mode(monkeypatch):
    calls = []
    monkeypatch.undo()
    monkeypatch.setattr(app.subprocess, 'Popen', lambda cmd, **k: calls.append(cmd))
    monkeypatch.setattr(app.webbrowser, 'open', lambda url: calls.append(('web', url)))
    monkeypatch.setattr(app, 'CHROME_MAC', Path(__file__))          # exists
    app.open_browser('http://x')
    assert calls == [[str(Path(__file__)), '--app=http://x', '--new-window']]
    calls.clear()
    monkeypatch.setattr(app, 'CHROME_MAC', Path('/nonexistent/chrome'))
    app.open_browser('http://x')
    assert calls == [('web', 'http://x')]


# --- GUI review 2026-11-26 ---------------------------------------------------------------------

def raw_content_length(srv, value):
    c = http.client.HTTPConnection('127.0.0.1', srv.server_address[1], timeout=10)
    c.putrequest('POST', '/api/photos')
    c.putheader('Content-Length', value)
    c.endheaders()
    r = c.getresponse()
    out = r.status, json.loads(r.read())
    c.close()
    return out


@pytest.mark.parametrize('value', ['\u00b2', '1' * 5000, '1' * 13, '-1', '+5', '1 2'])
def test_s1_bad_content_length_is_400_json(srv, value):
    status, body = raw_content_length(srv, value)
    assert status == 400 and body['error'] == 'bad Content-Length'


def exif_jpeg(orientation, h=60, w=90):
    tiff = b'MM\x00*\x00\x00\x00\x08' + b'\x00\x01' + b'\x01\x12\x00\x03\x00\x00\x00\x01' \
           + orientation.to_bytes(2, 'big') + b'\x00\x00' + b'\x00\x00\x00\x00'
    seg = b'Exif\x00\x00' + tiff
    jpg = encode('.jpg', h, w)
    return jpg[:2] + b'\xff\xe1' + (len(seg) + 2).to_bytes(2, 'big') + seg + jpg[2:]


def test_s2_upload_validation_does_not_use_float_decode(srv, monkeypatch):
    calls = []
    real = stitch.load
    monkeypatch.setattr(stitch, 'load', lambda *a, **k: calls.append((a, k)) or real(*a, **k))
    status, body = upload(srv, encode('.png', 60, 90))
    assert status == 201 and (body['width'], body['height']) == (90, 60)
    status, body = upload(srv, b'this is not an image', 'x.jpg')
    assert status == 400 and body['error'] == 'x.jpg: not a readable image'
    assert len(list((srv.work_dir / 'photos').glob('*'))) == 1
    assert calls == []


def test_s2_upload_size_applies_exif_orientation(srv):
    status, body = upload(srv, exif_jpeg(6, h=60, w=90))
    assert status == 201 and (body['width'], body['height']) == (60, 90)
    assert stitch.load(srv.photos[body['id']][0], width=0).shape[:2] == (90, 60)


def test_s3_port_in_use_is_one_line_exit_1(capsys):
    with socket.socket() as busy:
        busy.bind(('127.0.0.1', 0))
        busy.listen()
        port = busy.getsockname()[1]
        with pytest.raises(SystemExit) as e:
            app.main(['--port', str(port), '--no-browser'])
    out, err = capsys.readouterr()
    assert e.value.code == 1 and out == ''
    assert err == 'FAILED: port %d is in use (is Seamline already running? try --port %d)\n' % (port, port + 1)


@pytest.mark.skipif(sys.platform == 'win32', reason='Windows has no SIGTERM: terminate() is TerminateProcess')
def test_s3_sigterm_cleans_up_like_ctrl_c(tmp_path):
    env = dict(os.environ, TMPDIR=str(tmp_path), PYTHONUNBUFFERED='1')
    p = subprocess.Popen([sys.executable, app.__file__, '--port', '0', '--no-browser'], env=env, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert p.stdout.readline().startswith('http://127.0.0.1:')
        assert list(tmp_path.glob('stitcher_*'))
        p.send_signal(signal.SIGTERM)
        assert p.wait(30) == 0
        assert not list(tmp_path.glob('stitcher_*'))
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
        p.stdout.close()
        p.stderr.close()


def test_s3_main_restores_sigterm_handler(monkeypatch):
    monkeypatch.setattr(app.Server, 'serve_forever', lambda self, *a, **k: (_ for _ in ()).throw(KeyboardInterrupt))
    before = signal.getsignal(signal.SIGTERM)
    app.main(['--port', '0', '--no-browser'])
    assert signal.getsignal(signal.SIGTERM) is before


@pytest.mark.parametrize('host', ['evil.com\\@localhost', 'evil.com#@localhost', 'user@localhost', 'localhost:',
                                  'localhost:abc', 'localhost:123456', 'localhost evil.com', '127.0.0.1.evil.com'])
def test_s4_tricky_hosts_are_403(srv, host):
    status, body = jreq(srv, 'GET', '/', headers={'Host': host})
    assert status == 403 and 'error' in body


@pytest.mark.parametrize('host', ['LOCALHOST', 'LocalHost:8765'])
def test_s4_host_case_insensitive(srv, host):
    assert req(srv, 'GET', '/', headers={'Host': host})[0] == 200


@pytest.mark.parametrize('origin', ['http://evil.com', 'null', 'https://localhost', 'http://localhost.evil.com',
                                    'http://localhost:80@evil.com', 'http://evil.com/localhost'])
def test_s4_cross_origin_post_and_delete_are_403(srv, origin):
    h = {'Origin': origin, 'Content-Type': 'text/plain'}
    assert jreq(srv, 'POST', '/api/jobs', {'photos': [], 'blend': 'seam', 'fov': None}, h)[0] == 403
    assert jreq(srv, 'DELETE', '/api/jobs/' + '0' * 32, headers={'Origin': origin})[0] == 403


def test_error_reply_reads_the_body_first(srv):
    # a 403 sent before the body is read used to reset the connection (the client lost the reply; CI on Windows)
    body = json.dumps({'photos': [], 'blend': 'seam', 'fov': None, 'pad': 'x' * 900000}).encode()
    for _ in range(20):
        status, _, data = req(srv, 'POST', '/api/jobs', body, {'Origin': 'http://evil.com'})
        assert status == 403 and json.loads(data) == {'error': 'forbidden origin'}


def test_error_reply_does_not_read_a_huge_body():
    class H(app.Handler):
        def __init__(self):
            self.unread, self.rfile = app.DRAIN_MAX_BYTES + 1, None   # reading would raise on None
    H().drain()
    h = H(); h.unread = 3; h.rfile = io.BytesIO(b'abcdef'); h.drain()
    assert h.rfile.tell() == 3 and h.unread == 0


@pytest.mark.parametrize('host', ['127.0.0.1', 'localhost'])
def test_s4_same_origin_requests_work(srv, host):
    origin = 'http://%s:%d' % (host, srv.server_address[1])
    status, r, body = req(srv, 'POST', '/api/photos', encode('.png'), {'X-Filename': 'a.png', 'Origin': origin})
    assert status == 201
    assert jreq(srv, 'POST', '/api/jobs', {'photos': [], 'blend': 'seam', 'fov': None}, {'Origin': origin})[0] == 400
    assert jreq(srv, 'DELETE', '/api/jobs/' + '0' * 32, headers={'Origin': origin})[0] == 404


def test_s4_foreign_origin_get_is_not_blocked(srv):
    assert req(srv, 'GET', '/', headers={'Origin': 'http://evil.com'})[0] == 200


def test_s5_handler_has_socket_timeout():
    assert app.Handler.timeout == app.REQUEST_TIMEOUT_S and 0 < app.REQUEST_TIMEOUT_S <= 120


def test_s6_pano_route_dot_is_literal(srv):
    jid = 'a' * 32
    out = srv.work_dir / 'jobs' / jid
    out.mkdir(parents=True)
    (out / 'pano_pano.jpg').write_bytes(encode('.jpg'))
    job = app.Job(None, [], 'seam', None, out)
    job.state = 'done'
    srv.jobs[jid] = job
    assert req(srv, 'GET', '/api/jobs/%s/pano.jpg' % jid)[0] == 200
    assert jreq(srv, 'GET', '/api/jobs/%s/panoXjpg' % jid)[0] == 404


def test_upload_reports_the_exif_fov(srv):
    from test_robust import exif_jpeg
    status, body = upload(srv, exif_jpeg(26, (400, 300)), 'IMG_3.jpg')
    assert status == 201 and body['fov'] == 67.3
    status, body = upload(srv, encode('.png'))
    assert status == 201 and body['fov'] is None
