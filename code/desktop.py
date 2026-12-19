"""Seamline in a native window (pywebview): desktop.py [--self-test IMG IMG ...]

Starts the app.py server on a free port of 127.0.0.1 and shows the page in the system web view (WebKit on macOS,
WebView2 on Windows) instead of a browser. This is also the entry of the packaged app (packaging/seamline.spec):
  --stitch ARGS...      run stitch.py's command line (app.stitch_cmd uses this inside the packaged app)
  --self-test IMG...    no window: upload the images, stitch them through the API, check the panorama; exit 0/1
"""
import json
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import app

SAVE, FOLDER = 'save', 'folder'
BG_LIGHT, BG_DARK = '#f6f3ef', '#100e0c'    # --bg of app.css (stone-100 / stone-950): no white flash on open


class Bridge:
    """Called from the page as window.pywebview.api.<name>(...). Public attributes are exposed to the page."""

    def __init__(self, server):
        self._server, self._window = server, None

    def _dialog(self, kind, **kw):
        import webview
        t = webview.FileDialog.SAVE if kind == SAVE else webview.FileDialog.FOLDER
        return self._window.create_file_dialog(t, **kw)

    @staticmethod
    def _one(answer):
        if isinstance(answer, (list, tuple)):
            answer = answer[0] if answer else None
        return answer or None

    def save_pano(self, job_id, name):
        """Native Save dialog for a finished panorama: {name, path}, None if cancelled, or {error}."""
        with self._server.lock:
            job = self._server.jobs.get(job_id) if isinstance(job_id, str) else None
        if job is None or job.state != 'done':
            return {'error': 'no finished panorama to save'}
        path = self._one(self._dialog(SAVE, directory=str(Path.home() / 'Downloads'), save_filename=str(name),
                                      file_types=('JPEG image (*.jpg;*.jpeg)',)))
        if path is None:
            return None
        path = Path(path)
        if path.suffix.lower() not in ('.jpg', '.jpeg'):
            path = path.with_name(path.name + '.jpg')
            if path.exists():               # the panel confirmed replacing the typed name, not this one
                return {'error': '%s already exists: choose another name' % path.name}
        try:
            shutil.copyfile(job.pano, path)
        except OSError as e:
            return {'error': '%s: %s' % (path.name, e.strerror or e)}
        return {'name': path.name, 'path': str(path)}

    def pick_folder(self):
        """Native folder dialog (WebKit's own picker cannot choose folders): the files, as Server.share_folder."""
        folder = self._one(self._dialog(FOLDER))
        return [] if folder is None else self._server.share_folder(folder)


def system_dark():
    try:
        if sys.platform == 'darwin':
            r = subprocess.run(['defaults', 'read', '-g', 'AppleInterfaceStyle'], capture_output=True, text=True,
                               timeout=2)
            return r.stdout.strip() == 'Dark'
        if sys.platform == 'win32':
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                                r'Software\Microsoft\Windows\CurrentVersion\Themes\Personalize') as k:
                return winreg.QueryValueEx(k, 'AppsUseLightTheme')[0] == 0
    except (OSError, subprocess.SubprocessError):
        pass
    return False


def serve():
    server = app.make_server(0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, 'http://127.0.0.1:%d/' % server.server_address[1]


def self_test(images):
    """The release build runs this on each OS: same server, same stitch subprocess, no window."""
    server, url = serve()

    def call(method, path, body=None, headers=None):
        r = urllib.request.urlopen(urllib.request.Request(url + path.lstrip('/'), data=body, method=method,
                                                          headers=headers or {}), timeout=60)
        return r.read()

    try:
        for page in ('/', '/gui/app.js', '/gui/app.css'):      # the bundle carries the GUI files
            call('GET', page)
        ids = []
        for p in images:
            data = Path(p).read_bytes()
            ids.append(json.loads(call('POST', '/api/photos', data, {'X-Filename': Path(p).name}))['id'])
        body = json.dumps({'photos': ids, 'blend': 'seam', 'fov': None}).encode()
        jid = json.loads(call('POST', '/api/jobs', body, {'Content-Type': 'application/json'}))['id']
        end = time.monotonic() + app.JOB_TIMEOUT_S + 10
        while (s := json.loads(call('GET', '/api/jobs/' + jid)))['state'] == 'running' and time.monotonic() < end:
            time.sleep(0.2)
        if s['state'] != 'done':
            print('SELF-TEST FAILED: job %s: %s' % (s['state'], s.get('error')))
            return 1
        if s['info'].get('approximate'):    # the app never fails on a pair, so a real match must be checked here
            print('SELF-TEST FAILED: %d photo pair(s) could not be matched (placed roughly)' % len(s['info']['approximate']))
            return 1
        pano = call('GET', '/api/jobs/%s/pano.jpg' % jid)
        if pano[:3] != b'\xff\xd8\xff':
            print('SELF-TEST FAILED: panorama is not a JPEG')
            return 1
        print('SELF-TEST OK %dx%d from %d photos' % (s['info']['width'], s['info']['height'], len(ids)))
        return 0
    except Exception as e:                  # report any failure as one line, exit 1
        print('SELF-TEST FAILED: %s' % e)
        return 1
    finally:
        server.shutdown()
        server.server_close()


def main(argv=None, on_start=None):
    """on_start(window): run in a thread once the window is up (tests/desktop_window_check.py)."""
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['--stitch']:
        import stitch
        sys.argv = ['stitch.py', *argv[1:]]
        return stitch.main()
    if argv[:1] == ['--self-test']:
        sys.exit(self_test(argv[1:]))

    import webview
    server, url = serve()
    bridge = Bridge(server)
    bridge._window = webview.create_window('Seamline', url, js_api=bridge, width=1100, height=800,
                                           min_size=(720, 560), background_color=BG_DARK if system_dark() else BG_LIGHT)
    lock, stopped = threading.Lock(), []

    def stop():                         # cancels a running stitch, removes the temp dir; once
        with lock:
            if stopped:
                return
            stopped.append(True)
            server.shutdown()
            server.server_close()

    # Quit from the menu / Cmd+Q ends the process inside webview.start (macOS), so the finally below never runs;
    # the window's closing event still fires first.
    bridge._window.events.closing += stop
    try:
        webview.start(on_start, bridge._window) if on_start else webview.start()
    finally:
        stop()


if __name__ == '__main__':
    main()
