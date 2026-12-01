"""Native window (code/desktop.py): the page's Python bridge, the frozen-app stitch entry, shared folders,
the self-test the release build runs. The real window: SEAMLINE_DESKTOP=1 (macOS/Windows, needs a display)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import app
import desktop
from test_app import chain_jpgs, gui, req, srv, start, upload_all, wait  # noqa: F401  (fixtures)

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / 'code'
SEA = HERE.parent / 'data' / 'synth' / 'sea'


class FakeBridge(desktop.Bridge):
    """Bridge whose native dialog returns a scripted answer and records how it was asked."""

    def __init__(self, server, answer):
        super().__init__(server)
        self.answer, self.asked = answer, []

    def _dialog(self, kind, **kw):
        self.asked.append((kind, kw))
        return self.answer


@pytest.fixture
def done_job(srv, chain_jpgs):
    jid = start(srv, upload_all(srv, chain_jpgs[:2]), 'feather')
    assert wait(srv, jid)['state'] == 'done'
    return jid


# --- frozen app: stitch.py is the app itself with --stitch ----------------------------------------

def test_stitch_cmd_frozen_reruns_the_app(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    cmd = app.stitch_cmd(['a.jpg', 'b.jpg'], tmp_path, 'seam', None)
    assert cmd == [sys.executable, '--stitch', 'a.jpg', 'b.jpg', '--out', str(tmp_path), '--name', 'pano',
                   '--blend', 'seam']


def test_stitch_entry_runs_the_cli(tmp_path):
    r = subprocess.run([sys.executable, str(CODE / 'desktop.py'), '--stitch', str(SEA / 'a.jpg'), str(SEA / 'b.jpg'),
                        '--out', str(tmp_path), '--name', 'pano'], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / 'pano_pano.jpg').is_file()


def test_stitch_entry_failure_is_one_line_exit_1(tmp_path):
    r = subprocess.run([sys.executable, str(CODE / 'desktop.py'), '--stitch', str(tmp_path / 'no.jpg'),
                        str(tmp_path / 'nope.jpg'), '--out', str(tmp_path)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and r.stderr.startswith('FAILED: ') and r.stderr.count('\n') == 1, r.stderr


def test_self_test_passes_on_a_stitchable_pair():
    r = subprocess.run([sys.executable, str(CODE / 'desktop.py'), '--self-test', str(SEA / 'a.jpg'), str(SEA / 'b.jpg')],
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.startswith('SELF-TEST OK')


def test_self_test_fails_loudly_on_unstitchable_photos(tmp_path):
    import cv2
    import numpy as np
    for k in range(2):
        cv2.imwrite(str(tmp_path / ('wall%d.png' % k)), np.full((200, 300, 3), 120 + k, np.uint8))
    r = subprocess.run([sys.executable, str(CODE / 'desktop.py'), '--self-test', str(tmp_path / 'wall0.png'),
                        str(tmp_path / 'wall1.png')], capture_output=True, text=True, timeout=180)
    assert r.returncode == 1 and 'SELF-TEST FAILED' in r.stdout + r.stderr


# --- save_pano -----------------------------------------------------------------------------------

def test_save_copies_the_panorama(srv, done_job, tmp_path):
    dest = tmp_path / 'out' / 'my_pano.jpg'
    dest.parent.mkdir()
    b = FakeBridge(srv, str(dest))
    assert b.save_pano(done_job, 'panorama_x.jpg') == {'name': 'my_pano.jpg', 'path': str(dest)}
    assert dest.read_bytes() == srv.jobs[done_job].pano.read_bytes()
    kind, kw = b.asked[0]
    assert kind == desktop.SAVE and kw['save_filename'] == 'panorama_x.jpg'


def test_save_adds_jpg_when_the_name_has_no_extension(srv, done_job, tmp_path):
    b = FakeBridge(srv, (str(tmp_path / 'holiday'),))     # some backends return a tuple
    assert b.save_pano(done_job, 'x.jpg')['name'] == 'holiday.jpg'
    assert (tmp_path / 'holiday.jpg').is_file()


@pytest.mark.parametrize('answer', [None, '', ()])
def test_save_cancelled_returns_none(srv, done_job, answer):
    assert FakeBridge(srv, answer).save_pano(done_job, 'x.jpg') is None


@pytest.mark.parametrize('jid', ['0' * 32, None, 5, '../x'])
def test_save_unknown_job_is_an_error_without_a_dialog(srv, jid):
    b = FakeBridge(srv, '/tmp/should_not_be_written.jpg')
    assert 'error' in b.save_pano(jid, 'x.jpg')
    assert b.asked == []


def test_save_write_error_is_reported(srv, done_job, tmp_path):
    r = FakeBridge(srv, str(tmp_path / 'missing_dir' / 'p.jpg')).save_pano(done_job, 'x.jpg')
    assert 'error' in r


# --- pick_folder / shared files ------------------------------------------------------------------

@pytest.fixture
def folder(tmp_path):
    d = tmp_path / 'trip'
    (d / 'more').mkdir(parents=True)
    (d / '.hidden').mkdir()
    (d / 'IMG_2.jpg').write_bytes(b'two')
    (d / 'more' / 'IMG_10.png').write_bytes(b'ten!')
    (d / 'notes.txt').write_bytes(b'n')
    (d / 'photo.heic').write_bytes(b'h')
    (d / '.DS_Store').write_bytes(b'x')
    (d / '.hidden' / 'secret.jpg').write_bytes(b's')
    return d


def test_pick_folder_lists_every_visible_file_with_urls_for_photos(srv, folder):
    files = FakeBridge(srv, str(folder)).pick_folder()
    by_name = {f['name']: f for f in files}
    assert sorted(by_name) == ['IMG_10.png', 'IMG_2.jpg', 'notes.txt', 'photo.heic']
    assert by_name['IMG_2.jpg']['size'] == 3 and isinstance(by_name['IMG_2.jpg']['modified'], int)
    assert by_name['notes.txt']['url'] is None and by_name['photo.heic']['url'] is None
    status, r, data = req(srv, 'GET', by_name['IMG_10.png']['url'])
    assert status == 200 and data == b'ten!'


@pytest.mark.parametrize('answer', [None, '', ()])
def test_pick_folder_cancelled_is_empty(srv, answer):
    assert FakeBridge(srv, answer).pick_folder() == []


def test_pick_folder_asks_for_a_folder(srv, folder):
    b = FakeBridge(srv, [str(folder)])
    assert b.pick_folder()
    assert b.asked[0][0] == desktop.FOLDER


def test_local_files_only_by_token(srv, folder):
    assert req(srv, 'GET', '/api/local/' + '0' * 32)[0] == 404
    assert req(srv, 'GET', '/api/local/..%2F..%2Fetc%2Fpasswd')[0] == 404
    url = FakeBridge(srv, str(folder)).pick_folder()[0]['url'] or ''
    assert req(srv, 'GET', url, headers={'Host': 'evil.example'})[0] == 403


def test_shared_folder_size_is_capped(srv, tmp_path):
    for k in range(app.MAX_SHARED_FILES + 5):
        (tmp_path / ('f%04d.jpg' % k)).write_bytes(b'x')
    assert len(FakeBridge(srv, str(tmp_path)).pick_folder()) == app.MAX_SHARED_FILES


def test_bridge_exposes_only_the_two_calls():
    public = [n for n in dir(desktop.Bridge) if not n.startswith('_')]
    assert sorted(public) == ['pick_folder', 'save_pano']


# --- the real window ----------------------------------------------------------------------------

@pytest.mark.skipif(os.environ.get('SEAMLINE_DESKTOP') != '1', reason='set SEAMLINE_DESKTOP=1 (opens a window)')
def test_real_window_folder_stitch_save(tmp_path):
    r = subprocess.run([sys.executable, str(HERE / 'desktop_window_check.py'), str(SEA), str(tmp_path)],
                       capture_output=True, text=True, timeout=240)
    print(r.stdout)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert json.loads(r.stdout.strip().splitlines()[-1])['saved']


@pytest.mark.skipif(os.environ.get('SEAMLINE_DESKTOP') != '1', reason='set SEAMLINE_DESKTOP=1 (opens a window)')
def test_real_window_quit_from_the_menu_removes_the_temp_dir():
    r = subprocess.run([sys.executable, str(HERE / 'desktop_quit_check.py')], capture_output=True, text=True, timeout=60)
    line = [l for l in r.stdout.splitlines() if l.startswith('WORKDIR ')]
    assert line, r.stdout + r.stderr
    assert not Path(line[0][len('WORKDIR '):]).exists()
