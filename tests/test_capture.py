import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import capture
from capture import KEY_ENTER, KEY_ESC, KEY_SAVE, Session, list_cameras, loop, overlay, stitch_cmd
from stitch import load
from synth import make_chain

BASE = Path(__file__).resolve().parent.parent / 'data' / 'base'


class FakeCap:
    def __init__(self, frames, fail_after=None):
        self.frames, self.i, self.fail_after, self.released = frames, 0, fail_after, False

    def read(self):
        if self.fail_after is not None and self.i >= self.fail_after:
            return False, None
        f = self.frames[min(self.i, len(self.frames) - 1)]
        self.i += 1
        return True, f.copy()

    def isOpened(self):
        return True

    def release(self):
        self.released = True


def keys(seq):
    it = iter(seq)
    return lambda: next(it)


def bgr(rgb):
    return np.ascontiguousarray((rgb * 255).round().astype(np.uint8)[:, :, ::-1])


@pytest.fixture(scope='module')
def chain_frames():
    imgs, _ = make_chain(load(BASE / 'sea.jpg', width=0), 3, size=(300, 400), overlap=0.4, seed=1)
    return [bgr(im) for im in imgs]


def solid(v, shape=(60, 90, 3)):
    return np.full(shape, v, np.uint8)


# --- Session -----------------------------------------------------------------------------------

def test_save_writes_numbered_jpgs_in_order(tmp_path):
    s = Session(tmp_path / 'set')
    paths = [s.save(solid(v)) for v in (10, 20, 30)]
    assert [p.name for p in paths] == ['00.jpg', '01.jpg', '02.jpg']
    assert all(p.is_file() for p in paths)
    back = cv2.imread(str(paths[1]))
    assert back.shape == (60, 90, 3) and abs(int(back.mean()) - 20) <= 2


def test_undo_removes_the_last_file_and_restores_the_previous_ghost(tmp_path):
    s = Session(tmp_path / 'set')
    s.save(solid(10))
    p = s.save(solid(200))
    assert s.undo() == p and not p.is_file()
    assert len(s.saved) == 1 and abs(int(s.last.mean()) - 10) <= 2
    assert s.undo() is not None and s.last is None
    assert s.undo() is None


def test_existing_set_is_refused_unless_overwrite(tmp_path):
    s = Session(tmp_path / 'set')
    s.save(solid(10))
    s.save(solid(20))
    (tmp_path / 'set' / 'notes.txt').write_text('keep')
    with pytest.raises(ValueError, match='already holds 2 frames'):
        Session(tmp_path / 'set')
    Session(tmp_path / 'set', overwrite=True).save(solid(30))
    assert [p.name for p in (tmp_path / 'set').glob('*.jpg')] == ['00.jpg']
    assert (tmp_path / 'set' / 'notes.txt').read_text() == 'keep'


# --- overlay -----------------------------------------------------------------------------------

def test_overlay_blends_the_right_third_of_the_last_frame_over_the_left_third():
    frame = solid(0, (60, 90, 3))
    last = solid(0, (60, 90, 3))
    last[:, 60:] = 250
    out = overlay(frame, last, 1)
    band = out[40:, :30]                            # below the status text
    assert abs(int(band.mean()) - 100) <= 2          # 0.6 * 0 + 0.4 * 250
    assert out[40:, 30:].max() == 0
    assert frame.max() == 0                          # input not modified


def test_overlay_without_a_last_frame_only_adds_text():
    frame = solid(0)
    out = overlay(frame, None, 0)
    assert out[40:].max() == 0 and out[:30].max() > 0


# --- loop --------------------------------------------------------------------------------------

def test_loop_saves_on_space_ignores_no_key_and_quits_on_esc(tmp_path):
    s = Session(tmp_path / 'set')
    shown, log = [], []
    r = loop(FakeCap([solid(10), solid(20), solid(30)]), s, shown.append,
             keys([-1, KEY_SAVE, -1, KEY_SAVE, KEY_ESC]), stitch=None, log=log.append)
    assert r == 'quit' and len(s.saved) == 2 and len(shown) == 5


def test_loop_refuses_to_stitch_fewer_than_two_frames(tmp_path):
    s = Session(tmp_path / 'set')
    called, log = [], []
    r = loop(FakeCap([solid(10)]), s, lambda im: None, keys([KEY_SAVE, KEY_ENTER, ord('q')]),
             stitch=lambda p: called.append(p), log=log.append)
    assert r == 'quit' and not called and any('at least 2' in m for m in log)


def test_loop_keeps_running_after_a_failed_stitch(tmp_path):
    s = Session(tmp_path / 'set')
    calls = []

    def stitch(paths):
        calls.append(paths)
        return len(calls) > 1, 'msg'
    r = loop(FakeCap([solid(10)]), s, lambda im: None,
             keys([KEY_SAVE, KEY_SAVE, KEY_ENTER, KEY_SAVE, KEY_ENTER]), stitch, log=lambda m: None)
    assert r == 'stitched' and [len(c) for c in calls] == [2, 3]


def test_loop_undo_key(tmp_path):
    s = Session(tmp_path / 'set')
    loop(FakeCap([solid(10)]), s, lambda im: None, keys([KEY_SAVE, KEY_SAVE, ord('u'), KEY_ESC]), None,
         log=lambda m: None)
    assert [p.name for p in s.saved] == ['00.jpg']


def test_loop_raises_when_the_camera_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "MAX_FAILED_READS", 3)
    with pytest.raises(ValueError, match='no frame'):
        loop(FakeCap([solid(10)], fail_after=2), Session(tmp_path / 'set'), lambda im: None,
             keys([-1] * 5), None)


def test_saved_frames_stitch_end_to_end(tmp_path, chain_frames):
    s = Session(tmp_path / 'set')
    out = tmp_path / 'results'

    def stitch(paths):
        r = subprocess.run(stitch_cmd(paths, 'live', 'pyramid', out=out), capture_output=True, text=True)
        return r.returncode == 0, r.stderr
    cap = FakeCap(chain_frames)                      # each read advances to the next view
    r = loop(cap, s, lambda im: None, keys([KEY_SAVE, KEY_SAVE, KEY_SAVE, KEY_ENTER]), stitch,
             log=lambda m: None)
    assert r == 'stitched'
    assert (out / 'live_pano.jpg').is_file() and (out / 'live_metrics.json').is_file()


def test_stitch_cmd_passes_fov_only_when_given():
    assert '--fov' not in stitch_cmd(['a', 'b'], 'n')
    cmd = stitch_cmd(['a', 'b'], 'n', 'seam', 65.0)
    assert cmd[cmd.index('--fov') + 1] == '65.0' and cmd[cmd.index('--blend') + 1] == 'seam'


def test_list_cameras_reports_only_cameras_that_deliver_frames():
    class Cap(FakeCap):
        def __init__(self, i):
            super().__init__([solid(0, (48, 64, 3))], fail_after=None if i == 1 else 0)
    assert list_cameras(3, Cap) == [(1, 64, 48)]


def test_cli_requires_a_valid_set_name():
    r = subprocess.run([sys.executable, capture.__file__, '--set', '../x'], capture_output=True, text=True)
    assert r.returncode == 2


# --- review 2026-11-25 -------------------------------------------------------------------------

def test_overwrite_deletes_old_frames_only_at_the_first_new_save(tmp_path):
    s = Session(tmp_path / 'set')
    s.save(solid(10))
    s.save(solid(20))
    (tmp_path / 'set' / 'other.jpg').write_bytes(b'x')
    s2 = Session(tmp_path / 'set', overwrite=True)
    assert len(list((tmp_path / 'set').glob('[0-9][0-9].jpg'))) == 2       # nothing deleted yet
    s2.save(solid(30))
    assert sorted(p.name for p in (tmp_path / 'set').glob('*.jpg')) == ['00.jpg', 'other.jpg']


class Args:
    def __init__(self, **kw):
        self.set, self.camera, self.fov, self.blend, self.overwrite = 'x', 0, None, 'feather', False
        self.__dict__.update(kw)


class ClosedCap(FakeCap):
    def __init__(self, *a):
        super().__init__([solid(0)])

    def isOpened(self):
        return False


def test_failed_camera_start_keeps_the_existing_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, 'ROOT', tmp_path)
    s = Session(tmp_path / 'data' / 'capture' / 'x')
    s.save(solid(10))
    s.save(solid(20))
    with pytest.raises(ValueError, match='cannot open camera'):
        capture.run(Args(overwrite=True), open_cap=ClosedCap)
    assert len(list((tmp_path / 'data' / 'capture' / 'x').glob('*.jpg'))) == 2


def test_capture_never_writes_into_a_photo_set_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, 'ROOT', tmp_path)
    photos = tmp_path / 'data' / 'x'
    photos.mkdir(parents=True)
    (photos / '00.jpg').write_bytes(b'phone photo')
    log = []
    monkeypatch.setattr(capture.cv2, 'imshow', lambda *a: None)
    k = keys([KEY_SAVE, KEY_ESC])
    monkeypatch.setattr(capture.cv2, 'waitKey', lambda *a: k())
    monkeypatch.setattr(capture.cv2, 'destroyAllWindows', lambda: None)
    capture.run(Args(overwrite=True), open_cap=lambda i: FakeCap([solid(5)]))
    assert (photos / '00.jpg').read_bytes() == b'phone photo'
    assert (tmp_path / 'data' / 'capture' / 'x' / '00.jpg').is_file()


@pytest.mark.parametrize('fov', [0.0, 180.0, float('nan')])
def test_bad_fov_fails_before_the_camera_opens(tmp_path, monkeypatch, fov):
    monkeypatch.setattr(capture, 'ROOT', tmp_path)
    opened = []
    with pytest.raises(ValueError, match='field of view'):
        capture.run(Args(fov=fov), open_cap=lambda i: opened.append(i))
    assert not opened


def test_a_few_failed_reads_are_tolerated(tmp_path):
    class Flaky(FakeCap):
        def read(self):
            self.i += 1
            return (False, None) if self.i <= 5 else (True, solid(10))
    s = Session(tmp_path / 'set')
    r = loop(Flaky([]), s, lambda im: None, keys([-1] * 5 + [KEY_SAVE, KEY_ESC]), None, log=lambda m: None)
    assert r == 'quit' and len(s.saved) == 1


def test_a_dead_camera_reports_the_saved_frames(tmp_path):
    s = Session(tmp_path / 'set')
    with pytest.raises(ValueError, match='1 frames saved'):
        loop(FakeCap([solid(10)], fail_after=1), s, lambda im: None,
             keys([KEY_SAVE] + [-1] * capture.MAX_FAILED_READS), None, log=lambda m: None)


def test_list_cameras_waits_for_a_warming_camera():
    class Warm(FakeCap):
        def __init__(self, i):
            super().__init__([solid(0, (48, 64, 3))])

        def read(self):
            self.i += 1
            return (False, None) if self.i < 4 else (True, self.frames[0])
    assert list_cameras(1, Warm) == [(0, 64, 48)]


# --- cross-model review 2026-11-25 ---

def _two_old_frames(tmp_path):
    s = Session(tmp_path / 'set')
    s.save(solid(10))
    s.save(solid(20))
    return tmp_path / 'set'


def _old_bytes(d):
    return {p.name: p.read_bytes() for p in d.glob('*') if p.is_file()}


def test_overwrite_keeps_old_frames_when_the_first_encode_fails(tmp_path, monkeypatch):
    d = _two_old_frames(tmp_path)
    before = _old_bytes(d)
    s2 = Session(d, overwrite=True)
    monkeypatch.setattr(capture.cv2, 'imencode', lambda *a, **k: (False, None))
    with pytest.raises(OSError):
        s2.save(solid(30))
    assert _old_bytes(d) == before and s2.saved == []


def test_overwrite_keeps_old_frames_when_the_write_fails(tmp_path, monkeypatch):
    d = _two_old_frames(tmp_path)
    before = _old_bytes(d)
    s2 = Session(d, overwrite=True)

    class BadBuf:
        def tofile(self, path):
            Path(path).write_bytes(b'partial')
            raise OSError('disk full')
    monkeypatch.setattr(capture.cv2, 'imencode', lambda *a, **k: (True, BadBuf()))
    with pytest.raises(OSError):
        s2.save(solid(30))
    assert _old_bytes(d) == before and s2.saved == []


def test_overwrite_replaces_00_and_deletes_the_other_old_frames_after_a_good_write(tmp_path):
    d = _two_old_frames(tmp_path)
    old0 = (d / '00.jpg').read_bytes()
    s2 = Session(d, overwrite=True)
    s2.save(solid(200))
    assert sorted(p.name for p in d.iterdir()) == ['00.jpg'] and (d / '00.jpg').read_bytes() != old0


def test_a_failed_stitch_message_goes_to_the_error_channel(tmp_path):
    s = Session(tmp_path / 'set')
    log, err = [], []
    loop(FakeCap([solid(10)]), s, lambda im: None, keys([KEY_SAVE, KEY_SAVE, KEY_ENTER, ord('q')]),
         lambda p: (False, 'stitch exploded'), log=log.append, err=err.append)
    assert err == ['stitch exploded'] and 'stitch exploded' not in log


def test_a_failed_stitch_message_defaults_to_stderr(tmp_path, capsys):
    s = Session(tmp_path / 'set')
    loop(FakeCap([solid(10)]), s, lambda im: None, keys([KEY_SAVE, KEY_SAVE, KEY_ENTER, ord('q')]),
         lambda p: (False, 'stitch exploded'))
    cap = capsys.readouterr()
    assert 'stitch exploded' in cap.err and 'stitch exploded' not in cap.out


@pytest.mark.parametrize('key', [KEY_ESC, ord('q'), ord('Q')])
def test_quit_key_during_a_camera_dropout_quits(tmp_path, key):
    s = Session(tmp_path / 'set')
    r = loop(FakeCap([solid(10)], fail_after=0), s, lambda im: None, keys([-1, key] + [-1] * 100), None,
             log=lambda m: None)
    assert r == 'quit'
