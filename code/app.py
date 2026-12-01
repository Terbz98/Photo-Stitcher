"""Local web app for the stitcher: app.py [--port N] [--no-browser]

Serves code/gui/ and a JSON API on 127.0.0.1 (see GUI_SPEC.md). Uploaded photos and job results live in a temp
dir that is removed on exit. Stitching runs stitch.py as a subprocess, one job at a time.
"""
import argparse
import errno
import http.server
import json
import math
import os
import re
import secrets
import signal
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path

import cv2
import numpy as np

import stitch

CODE = Path(__file__).resolve().parent
GUI_DIR = CODE / 'gui'
MAX_JSON_BYTES = 1 << 20
DEFAULT_PORT = 8765
JOB_TIMEOUT_S = 300
KILL_GRACE_S = 2                        # terminate, then kill after this long
MIN_PHOTOS, MAX_PHOTOS = 2, 30
ID_RE = re.compile('[0-9a-f]{32}')
CHROME_MAC = Path('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')
HOST_RE = re.compile(r'(localhost|127\.0\.0\.1)(:\d{1,5})?', re.IGNORECASE)
ORIGIN_RE = re.compile(r'http://' + HOST_RE.pattern, re.IGNORECASE)
REQUEST_TIMEOUT_S = 60                  # a client that stalls this long is dropped
MAX_UPLOAD_BYTES = 64 * 1024 * 1024
PHOTO_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp')
HEIC_EXTS = ('.heic', '.heif')
MAX_SHARED_FILES = 2000                 # files listed from one folder picked in the desktop app
HEIC_BRANDS = (b'heic', b'heix', b'hevc', b'heim', b'heis', b'mif1', b'msf1')   # ISO-BMFF brands of HEIC/HEIF
CONTENT_TYPES = {'.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8',
                 '.js': 'text/javascript; charset=utf-8', '.svg': 'image/svg+xml', '.png': 'image/png',
                 '.ico': 'image/x-icon'}


def open_browser(url):
    """Chrome in app mode (no tabs or address bar) if installed, else the default browser."""
    if CHROME_MAC.is_file():
        subprocess.Popen([str(CHROME_MAC), '--app=' + url, '--new-window'],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        webbrowser.open(url)


def stitch_cmd(paths, out, blend, fov):
    # a packaged app (PyInstaller) has no python to run stitch.py with: it runs itself with --stitch (desktop.py)
    run = [sys.executable, '--stitch'] if getattr(sys, 'frozen', False) else [sys.executable, str(CODE / 'stitch.py')]
    cmd = [*run, *map(str, paths), '--out', str(out), '--name', 'pano', '--blend', blend]
    if fov is not None:
        cmd += ['--fov', str(fov)]
    return cmd


def parse_job(req, photos):
    """Validated (ids, blend, fov) of a POST /api/jobs body; ValueError with the reason if bad."""
    if not isinstance(req, dict):
        raise ValueError('body must be a JSON object')
    ids, blend, fov = req.get('photos'), req.get('blend'), req.get('fov')
    if not isinstance(ids, list) or not MIN_PHOTOS <= len(ids) <= MAX_PHOTOS:
        raise ValueError('photos must be a list of %d to %d ids' % (MIN_PHOTOS, MAX_PHOTOS))
    if not all(isinstance(i, str) and ID_RE.fullmatch(i) and i in photos for i in ids):
        raise ValueError('unknown photo id')
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate photo id')
    if blend not in stitch.BLEND_MODES:
        raise ValueError('blend must be one of %s' % ', '.join(stitch.BLEND_MODES))
    if fov is not None and not (isinstance(fov, (int, float)) and not isinstance(fov, bool)
                                and math.isfinite(fov) and 0 < fov < 180):
        raise ValueError('fov must be null or a number of degrees, 0 < fov < 180')
    return ids, blend, fov


def failure_message(stderr, code, names):
    """The `FAILED: ...` line of stitch.py (else its last line), with stored paths replaced by upload names."""
    lines = [l.strip() for l in stderr.splitlines() if l.strip()]
    failed = [l for l in lines if l.startswith('FAILED: ')]
    msg = failed[-1][len('FAILED: '):] if failed else lines[-1] if lines else 'stitch failed (exit %d)' % code
    for path, name in names:
        msg = msg.replace(str(path), name)
    return msg


class Job:
    def __init__(self, proc, names, blend, fov, out):
        self.proc, self.names, self.blend, self.fov, self.out = proc, names, blend, fov, out
        self.state, self.error, self.info = 'running', None, None
        self.t0, self.t1 = time.monotonic(), None

    @property
    def pano(self):
        return self.out / 'pano_pano.jpg'


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port, gui_dir, work_dir):
        self.current, self.own_work_dir = None, False    # server_close() runs even if the bind below fails
        super().__init__(('127.0.0.1', port), Handler)
        self.gui_dir = Path(gui_dir)
        self.own_work_dir = work_dir is None
        self.work_dir = Path(tempfile.mkdtemp(prefix='stitcher_') if work_dir is None else work_dir)
        self.lock = threading.Lock()
        self.photos = {}                    # id -> (stored path, original name)
        self.shared = {}                    # token -> path of a file in a folder picked in the desktop app
        self.jobs = {}                      # id -> Job
        self.current = None                 # the job that may still be running
        self.job_lock = threading.Lock()    # one job start (cancel + launch) at a time

    def start_job(self, ids, blend, fov):
        with self.job_lock:
            if self.current:
                self.cancel(self.current)
            jid = secrets.token_hex(16)
            names = [self.photos[i] for i in ids]
            out = self.work_dir / 'jobs' / jid
            proc = subprocess.Popen(stitch_cmd([p for p, _ in names], out, blend, fov),
                                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            job = Job(proc, names, blend, fov, out)
            with self.lock:
                self.jobs[jid] = self.current = job
            threading.Thread(target=self.watch, args=(job,), daemon=True).start()
            return jid

    def watch(self, job):
        """Waits for the subprocess (at most JOB_TIMEOUT_S) and records how it ended, unless cancelled."""
        try:
            _, err = job.proc.communicate(timeout=JOB_TIMEOUT_S)
            timeout = False
        except subprocess.TimeoutExpired:
            job.proc.kill()
            _, err = job.proc.communicate()
            timeout = True
        state, error, info = 'failed', None, None
        if timeout:
            error = 'stitch took over %g s -- try fewer or smaller photos' % JOB_TIMEOUT_S
        elif job.proc.returncode != 0:
            error = failure_message(err, job.proc.returncode, job.names)
        else:
            pano = cv2.imdecode(np.fromfile(str(job.pano), np.uint8), cv2.IMREAD_COLOR) if job.pano.is_file() else None
            if pano is None:
                error = 'stitch wrote no panorama'
            else:
                state, info = 'done', {'photos': len(job.names), 'width': pano.shape[1], 'height': pano.shape[0],
                                       'blend': job.blend, 'fov': job.fov}
        with self.lock:
            if job.state == 'running':
                job.state, job.error, job.info, job.t1 = state, error, info, time.monotonic()

    def cancel(self, job):
        with self.lock:
            if job.state != 'running':
                return
            job.state, job.t1 = 'cancelled', time.monotonic()
        job.proc.terminate()
        try:
            job.proc.wait(KILL_GRACE_S)
        except subprocess.TimeoutExpired:
            job.proc.kill()
            job.proc.wait()

    def share_folder(self, folder):
        """Every visible file under folder (at most MAX_SHARED_FILES): {name, size, modified (ms), url}; url is
        None unless the extension is a photo type. Only these files can then be read, by their url."""
        out = []
        for root, dirs, files in os.walk(folder):
            dirs[:] = sorted(d for d in dirs if not d.startswith('.'))
            for f in sorted(files):
                if f.startswith('.'):
                    continue
                path = Path(root) / f
                try:
                    st = path.stat()
                except OSError:
                    continue
                url = None
                if path.suffix.lower() in PHOTO_EXTS:
                    tok = secrets.token_hex(16)
                    with self.lock:
                        self.shared[tok] = path
                    url = '/api/local/' + tok
                out.append({'name': f, 'size': st.st_size, 'modified': int(st.st_mtime * 1000), 'url': url})
                if len(out) == MAX_SHARED_FILES:
                    return out
        return out

    def server_close(self):
        super().server_close()
        if self.current:
            self.cancel(self.current)
        if self.own_work_dir:
            shutil.rmtree(self.work_dir, ignore_errors=True)


def make_server(port=0, gui_dir=GUI_DIR, work_dir=None):
    return Server(port, gui_dir, work_dir)


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    timeout = REQUEST_TIMEOUT_S

    def log_message(self, *args):
        pass

    def send(self, status, body, ctype, headers=()):
        self.send_response(status)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        for k, v in headers:
            self.send_header(k, v)
        if status >= 400:                   # the request body may be unread: do not reuse the connection
            self.send_header('Connection', 'close')
            self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, obj):
        self.send(status, json.dumps(obj).encode(), 'application/json; charset=utf-8')

    def error(self, status, msg):
        self.send_json(status, {'error': msg})

    def dispatch(self):
        if not HOST_RE.fullmatch(self.headers.get('Host') or ''):
            return self.error(403, 'forbidden host')
        origin = self.headers.get('Origin')
        if self.command in ('POST', 'DELETE') and origin is not None and not ORIGIN_RE.fullmatch(origin):
            return self.error(403, 'forbidden origin')
        url = urllib.parse.urlsplit(self.path)
        for method, pattern, fn in ROUTES:
            m = pattern.fullmatch(url.path)
            if m and method == self.command:
                return fn(self, *m.groups())
        if any(p.fullmatch(url.path) for _, p, _ in ROUTES):
            return self.error(405, 'method not allowed')
        self.error(404, 'not found')

    do_GET = do_POST = do_DELETE = do_PUT = do_PATCH = do_OPTIONS = dispatch

    def read_body(self, limit):
        """Request body (bytes), or None after replying with the error."""
        raw = self.headers.get('Content-Length')
        if raw is None:
            return self.error(411, 'Content-Length required')
        if not re.fullmatch('[0-9]{1,12}', raw):
            return self.error(400, 'bad Content-Length')
        if int(raw) > limit:
            return self.error(413, 'request body is larger than %d MB' % (limit >> 20))
        data = self.rfile.read(int(raw))
        return data if len(data) == int(raw) else self.error(400, 'incomplete request body')

    def post_photo(self):
        name = urllib.parse.unquote(self.headers.get('X-Filename') or 'photo')
        data = self.read_body(MAX_UPLOAD_BYTES)
        if data is None:
            return
        ext = Path(name).suffix.lower()
        if not data:
            return self.error(400, '%s: empty upload' % name)
        if ext in HEIC_EXTS or (data[4:8] == b'ftyp' and data[8:12] in HEIC_BRANDS):
            return self.error(400, '%s: HEIC is not supported. Export the photo as JPEG, or on iPhone set '
                                   'Settings > Camera > Formats > Most Compatible.' % name)
        if ext not in PHOTO_EXTS:
            return self.error(400, '%s: unsupported type. Accepted: %s' % (name, ' '.join(PHOTO_EXTS)))
        try:                                # uint8 decode (EXIF-rotated, as stitch.load): 3 bytes/px, freed at once
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        except cv2.error:
            img = None
        if img is None:
            return self.error(400, '%s: not a readable image' % name)
        h, w = img.shape[:2]
        del img
        pid = secrets.token_hex(16)
        path = self.server.work_dir / 'photos' / (pid + ext)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        with self.server.lock:
            self.server.photos[pid] = (path, name)
        self.send_json(201, {'id': pid, 'name': name, 'width': w, 'height': h})

    def post_job(self):
        data = self.read_body(MAX_JSON_BYTES)
        if data is None:
            return
        try:
            with self.server.lock:
                ids, blend, fov = parse_job(json.loads(data), self.server.photos)
        except ValueError as e:              # includes bad JSON and bad UTF-8
            return self.error(400, str(e))
        self.send_json(202, {'id': self.server.start_job(ids, blend, fov)})

    def find_job(self, jid):
        with self.server.lock:
            job = self.server.jobs.get(jid)
        if job is None:
            self.error(404, 'unknown job')
        return job

    def get_job(self, jid):
        job = self.find_job(jid)
        if job is None:
            return
        with self.server.lock:
            body = {'state': job.state, 'elapsed_s': round((job.t1 or time.monotonic()) - job.t0, 2)}
            if job.error:
                body['error'] = job.error
            if job.info:
                body['info'] = job.info
        self.send_json(200, body)

    def delete_job(self, jid):
        job = self.find_job(jid)
        if job is None:
            return
        self.server.cancel(job)
        self.send_json(200, {'state': job.state})

    def get_pano(self, jid):
        job = self.find_job(jid)
        if job is None:
            return
        if job.state != 'done':
            return self.error(404, 'no panorama for this job')
        self.send(200, job.pano.read_bytes(), 'image/jpeg')

    def get_local(self, tok):
        with self.server.lock:
            path = self.server.shared.get(tok)
        try:
            data = path.read_bytes() if path else None
        except OSError:
            data = None
        if data is None:
            return self.error(404, 'not found')
        self.send(200, data, 'application/octet-stream')

    def get_static(self, rel):
        root = self.server.gui_dir.resolve()
        try:
            path = (root / urllib.parse.unquote(rel)).resolve()
            ok = path.is_relative_to(root) and path.is_file()
        except (ValueError, OSError):
            ok = False
        if not ok:
            return self.error(404, 'not found')
        self.send(200, path.read_bytes(), CONTENT_TYPES.get(path.suffix.lower(), 'application/octet-stream'))

    def get_index(self):
        self.get_static('index.html')


ROUTES = [
    ('POST', re.compile('/api/photos'), Handler.post_photo),
    ('POST', re.compile('/api/jobs'), Handler.post_job),
    ('GET', re.compile('/api/jobs/([0-9a-f]{32})'), Handler.get_job),
    ('DELETE', re.compile('/api/jobs/([0-9a-f]{32})'), Handler.delete_job),
    ('GET', re.compile(r'/api/jobs/([0-9a-f]{32})/pano\.jpg'), Handler.get_pano),
    ('GET', re.compile('/api/local/([0-9a-f]{32})'), Handler.get_local),
    ('GET', re.compile('/'), Handler.get_index),
    ('GET', re.compile('/gui/(.*)'), Handler.get_static),
]


def main(argv=None):
    ap = argparse.ArgumentParser(description='Local web app for the stitcher.')
    ap.add_argument('--port', type=int, default=DEFAULT_PORT)
    ap.add_argument('--no-browser', action='store_true')
    args = ap.parse_args(argv)
    try:
        server = make_server(args.port)
    except OSError as e:
        if e.errno != errno.EADDRINUSE:
            raise
        print('FAILED: port %d is in use (is Seamline already running? try --port %d)'
              % (args.port, args.port + 1), file=sys.stderr)
        sys.exit(1)

    def on_sigterm(signum, frame):
        raise KeyboardInterrupt             # same cleanup as Ctrl+C

    old_handler = signal.signal(signal.SIGTERM, on_sigterm)
    url = 'http://127.0.0.1:%d/' % server.server_address[1]
    try:
        print(url)
        if not args.no_browser:
            open_browser(url)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, old_handler)
        server.server_close()


if __name__ == '__main__':
    main()
