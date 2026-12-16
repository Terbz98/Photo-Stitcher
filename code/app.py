"""Local web app for the stitcher: app.py [--port N] [--no-browser]

Serves code/gui/ and a JSON API on 127.0.0.1 (see GUI_SPEC.md). Uploaded photos and job results live in a temp
dir that is removed on exit. Stitching runs stitch.py as a subprocess, one job at a time.
"""
import argparse
import errno
import http.server
import json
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
from photos import approximate_pairs, stitch_args
from photos import (HEIC_BRANDS, HEIC_EXTS, ID_RE, MAX_PHOTOS, MIN_PHOTOS, PHOTO_EXTS,  # noqa: F401 (re-exported)
                    check_photo, exif_fov, failure_message, parse_job)

CODE = Path(__file__).resolve().parent
GUI_DIR = CODE / 'gui'
MAX_JSON_BYTES = 1 << 20
DEFAULT_PORT = 8765
JOB_TIMEOUT_S = 300
KILL_GRACE_S = 2                        # terminate, then kill after this long
CHROME_MAC = Path('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')
HOST_RE = re.compile(r'(localhost|127\.0\.0\.1)(:\d{1,5})?', re.IGNORECASE)
ORIGIN_RE = re.compile(r'http://' + HOST_RE.pattern, re.IGNORECASE)
REQUEST_TIMEOUT_S = 60                  # a client that stalls this long is dropped
# an error reply first reads an unread request body up to this size: closing a socket with unread bytes resets
# the connection, and the client (always on Windows) can then lose the reply; larger bodies are not read
DRAIN_MAX_BYTES = 1 << 20
MAX_UPLOAD_BYTES = 64 * 1024 * 1024
MAX_SHARED_FILES = 2000                 # files listed from one folder picked in the desktop app
CONTENT_TYPES = {'.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8',
                 '.js': 'text/javascript; charset=utf-8', '.svg': 'image/svg+xml', '.png': 'image/png',
                 '.ico': 'image/x-icon', '.webmanifest': 'application/manifest+json'}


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
    return [*run, *map(str, paths), '--out', str(out), '--name', 'pano', *stitch_args(blend, fov)]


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
    request_queue_size = 128                # listen backlog; the default 5 resets bursts (a folder of photos)

    def __init__(self, port, gui_dir, work_dir):
        self.current, self.own_work_dir = None, False    # server_close() runs even if the bind below fails
        self.job_lock = threading.Lock()    # one job start (cancel + launch) at a time
        self.closed = False                 # set by server_close: no new stitch after that
        super().__init__(('127.0.0.1', port), Handler)
        self.gui_dir = Path(gui_dir)
        self.own_work_dir = work_dir is None
        self.work_dir = Path(tempfile.mkdtemp(prefix='stitcher_') if work_dir is None else work_dir)
        self.lock = threading.Lock()
        self.photos = {}                    # id -> (stored path, original name)
        self.shared = {}                    # token -> path of a file in a folder picked in the desktop app
        self.jobs = {}                      # id -> Job
        self.current = None                 # the job that may still be running

    def start_job(self, ids, blend, fov):
        """The new job's id, or None once the server is closing."""
        with self.job_lock:
            if self.closed:
                return None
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
                                       'blend': job.blend, 'fov': job.fov, 'approximate': approximate_pairs(job.out)}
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
        None unless the extension is a photo type. Only these files, from the latest pick, can then be read, by their
        url; symbolic links are left out (they can point outside the folder)."""
        out = []
        with self.lock:
            self.shared = {}                # only the latest pick can be read
        for root, dirs, files in os.walk(folder):
            dirs[:] = sorted(d for d in dirs if not d.startswith('.'))
            for f in sorted(files):
                if f.startswith('.'):
                    continue
                path = Path(root) / f
                if path.is_symlink():       # may point outside the picked folder
                    continue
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
        with self.job_lock:                 # waits for a start in progress; none after this
            self.closed = True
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
            self.drain()
            self.send_header('Connection', 'close')
            self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def drain(self):
        """Read and drop the unread request body if it is at most DRAIN_MAX_BYTES (see there)."""
        n, self.unread = getattr(self, 'unread', 0), 0
        if 0 < n <= DRAIN_MAX_BYTES:
            try:
                self.rfile.read(n)
            except OSError:                 # client gone or stalled past the timeout: nothing to protect
                pass

    def send_json(self, status, obj):
        self.send(status, json.dumps(obj).encode(), 'application/json; charset=utf-8')

    def error(self, status, msg):
        self.send_json(status, {'error': msg})

    def dispatch(self):
        raw = self.headers.get('Content-Length') or ''
        self.unread = int(raw) if re.fullmatch('[0-9]{1,12}', raw) else 0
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
        self.unread = 0
        data = self.rfile.read(int(raw))
        return data if len(data) == int(raw) else self.error(400, 'incomplete request body')

    def post_photo(self):
        name = urllib.parse.unquote(self.headers.get('X-Filename') or 'photo')
        data = self.read_body(MAX_UPLOAD_BYTES)
        if data is None:
            return
        try:
            w, h = check_photo(name, data)
        except ValueError as e:
            return self.error(400, str(e))
        ext = Path(name).suffix.lower()
        pid = secrets.token_hex(16)
        path = self.server.work_dir / 'photos' / (pid + ext)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        with self.server.lock:
            self.server.photos[pid] = (path, name)
        self.send_json(201, {'id': pid, 'name': name, 'width': w, 'height': h, 'fov': exif_fov(data, w, h)})

    def post_job(self):
        data = self.read_body(MAX_JSON_BYTES)
        if data is None:
            return
        try:
            with self.server.lock:
                ids, blend, fov = parse_job(json.loads(data), self.server.photos)
        except ValueError as e:              # includes bad JSON and bad UTF-8
            return self.error(400, str(e))
        jid = self.server.start_job(ids, blend, fov)
        if jid is None:
            return self.error(503, 'Seamline is closing')
        self.send_json(202, {'id': jid})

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
        if e.errno not in (errno.EADDRINUSE, errno.EACCES):     # Windows reports a taken port as EACCES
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
