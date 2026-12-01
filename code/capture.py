"""Live capture for the stitcher: capture.py --set NAME [--camera N] [--fov DEG] [--blend MODE] [--overwrite]
                                      capture.py --list-cameras

Preview window keys: SPACE save a frame, U undo the last frame, ENTER stitch the saved frames (2 or more),
Q or ESC quit. Frames go to data/capture/NAME/00.jpg, 01.jpg, ... (file-name order = left to right, as
stitch.py and evaluate.py expect; a folder apart from the phone photo sets in data/NAME/). An existing set is
refused unless --overwrite; its old frames are deleted only when the first new frame is saved. While shooting, the right third of the last saved frame is shown faintly over the
left third of the preview: turn the camera until the two line up, which leaves about 1/3 overlap.
After ENTER, stitch.py runs on the saved frames (results/NAME_*) and the panorama is shown.
Up to MAX_FAILED_READS failed camera reads in a row are tolerated (camera warm-up, permission prompt).
Any failure prints one line `FAILED: ...` on stderr and exits 1; a failed stitch is reported (on stderr) and the
preview continues; quitting exits 0.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from cylinder import focal_from_fov

ROOT = Path(__file__).resolve().parent.parent
MAX_FAILED_READS = 30                   # about 1 s of failed reads in a row before giving up
STITCH_TIMEOUT_S = 300
MAX_SHOW_WIDTH = 1400                   # px; the panorama is scaled down to fit the screen
GHOST_FRACTION = 1.0 / 3.0
GHOST_ALPHA = 0.4
KEY_SAVE, KEY_UNDO, KEY_ENTER, KEY_ENTER2, KEY_ESC = 32, ord('u'), 13, 10, 27
WINDOW = 'capture (SPACE save, U undo, ENTER stitch, Q quit)'


class Session:
    """Saved frames of one set. Files are NN.jpg in out_dir, in capture order."""

    def __init__(self, out_dir, overwrite=False):
        self.dir = Path(out_dir)
        old = sorted(self.dir.glob('[0-9][0-9].jpg')) if self.dir.is_dir() else []
        if old and not overwrite:
            raise ValueError('set folder %s already holds %d frames; use another --set or --overwrite'
                             % (self.dir, len(old)))
        self.old = old                      # deleted only when the first new frame is saved
        self.saved = []
        self.last = None

    def save(self, frame):
        if len(self.saved) >= 100:
            raise ValueError('at most 100 frames per set')
        path = self.dir / ('%02d.jpg' % len(self.saved))
        ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise OSError('could not encode frame %d' % len(self.saved))
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + '.tmp')
        try:
            buf.tofile(str(tmp))
            os.replace(tmp, path)           # the old frame of this name survives until the new one is complete
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        for p in self.old:
            if p != path:
                p.unlink(missing_ok=True)
        self.old = []
        self.saved.append(path)
        self.last = frame.copy()
        return path

    def undo(self):
        if not self.saved:
            return None
        p = self.saved.pop()
        p.unlink(missing_ok=True)
        self.last = cv2.imdecode(np.fromfile(str(self.saved[-1]), np.uint8), cv2.IMREAD_COLOR) if self.saved else None
        return p


def overlay(frame, last, n_saved):
    """Preview: frame with the right third of `last` blended over its left third, and a status line."""
    out = frame.copy()
    if last is not None and last.shape == frame.shape:
        w = frame.shape[1]
        k = max(1, int(round(w * GHOST_FRACTION)))
        out[:, :k] = cv2.addWeighted(frame[:, :k], 1 - GHOST_ALPHA, last[:, w - k:], GHOST_ALPHA, 0)
    text = '%d saved | SPACE save  U undo  ENTER stitch  Q quit' % n_saved
    cv2.putText(out, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def stitch_cmd(paths, name, blend='feather', fov=None, out=None):
    cmd = [sys.executable, str(Path(__file__).resolve().parent / 'stitch.py'), *map(str, paths),
           '--name', name, '--blend', blend]
    if fov is not None:
        cmd += ['--fov', str(fov)]
    if out is not None:
        cmd += ['--out', str(out)]
    return cmd


def loop(cap, session, show, wait_key, stitch, log=print, err=None):
    """Preview loop. cap.read() -> (ok, BGR frame); show(image); wait_key() -> key code or -1;
    stitch(paths) -> (ok, message). Messages of a failed stitch go to err (default: stderr), the rest to log.
    Returns 'stitched', 'quit' or raises ValueError if the camera stops."""
    if err is None:
        err = lambda m: print(m, file=sys.stderr)
    failed = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            failed += 1
            if failed >= MAX_FAILED_READS:
                raise ValueError('camera returned no frame %d times in a row (on macOS allow camera access for the '
                                 'terminal); %d frames saved in %s' % (failed, len(session.saved), session.dir))
            key = wait_key()
            if key >= 0 and (key & 0xFF) in (KEY_ESC, ord('q'), ord('Q')):
                return 'quit'
            continue
        failed = 0
        show(overlay(frame, session.last, len(session.saved)))
        key = wait_key()
        if key < 0:
            continue
        key &= 0xFF
        if key == KEY_SAVE:
            log('saved %s' % session.save(frame))
        elif key in (KEY_UNDO, ord('U')):
            p = session.undo()
            log('removed %s' % p if p else 'nothing to undo')
        elif key in (KEY_ENTER, KEY_ENTER2):
            if len(session.saved) < 2:
                log('need at least 2 frames to stitch (have %d)' % len(session.saved))
                continue
            ok, msg = stitch(list(session.saved))
            if ok:
                log(msg)
                return 'stitched'
            err(msg)
        elif key in (KEY_ESC, ord('q'), ord('Q')):
            return 'quit'


def list_cameras(n=5, open_cap=cv2.VideoCapture, reads=10):
    found = []
    for i in range(n):
        cap = open_cap(i)
        try:
            if cap.isOpened():
                for _ in range(reads):      # a camera may need a few reads to warm up
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        found.append((i, frame.shape[1], frame.shape[0]))
                        break
        finally:
            cap.release()
    return found


def main():
    ap = argparse.ArgumentParser(description='Capture frames from a camera and stitch them.')
    ap.add_argument('--set', help='set name: frames go to data/capture/SET/, results to results/SET_*')
    ap.add_argument('--camera', type=int, default=0)
    ap.add_argument('--fov', type=float, default=None, metavar='DEG', help='passed to stitch.py (cylinder)')
    ap.add_argument('--blend', choices=['feather', 'overwrite', 'pyramid', 'seam'], default='pyramid')
    ap.add_argument('--overwrite', action='store_true', help='replace the frames of an existing set')
    ap.add_argument('--list-cameras', action='store_true')
    args = ap.parse_args()
    if args.list_cameras:
        cams = list_cameras()
        print('\n'.join('camera %d: %d x %d' % c for c in cams) or 'no camera found')
        return
    if not args.set or not all(c.isalnum() or c in '_-' for c in args.set):
        ap.error('--set NAME is required (letters, digits, _ and - only)')
    try:
        run(args)
    except (OSError, ValueError, cv2.error) as e:
        raise SystemExit('FAILED: %s' % (' '.join(str(e).split()) or repr(e)))   # one line, also for cv2.error


def run(args, open_cap=cv2.VideoCapture):
    if args.fov is not None:
        focal_from_fov(1000, args.fov)      # a bad --fov fails now, not after the frames are shot
    session = Session(ROOT / 'data' / 'capture' / args.set, args.overwrite)
    cap = open_cap(args.camera)
    if not cap.isOpened():
        raise ValueError('cannot open camera %d (try --list-cameras; on macOS allow camera access)' % args.camera)

    def stitch(paths):
        try:
            r = subprocess.run(stitch_cmd(paths, args.set, args.blend, args.fov), capture_output=True, text=True,
                               timeout=STITCH_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return False, 'stitch took over %d s -- try fewer or smaller frames' % STITCH_TIMEOUT_S
        if r.returncode != 0:
            return False, (r.stderr.strip() or 'stitch failed') + ' -- shoot again or press ENTER to retry'
        return True, 'panorama: %s' % (ROOT / 'results' / (args.set + '_pano.jpg'))

    try:
        result = loop(cap, session, lambda im: cv2.imshow(WINDOW, im), lambda: cv2.waitKey(30), stitch)
        if result == 'stitched':
            pano = cv2.imdecode(np.fromfile(str(ROOT / 'results' / (args.set + '_pano.jpg')), np.uint8),
                                cv2.IMREAD_COLOR)
            if pano is not None:
                if pano.shape[1] > MAX_SHOW_WIDTH:
                    s = MAX_SHOW_WIDTH / pano.shape[1]
                    pano = cv2.resize(pano, (MAX_SHOW_WIDTH, max(1, round(pano.shape[0] * s))), interpolation=cv2.INTER_AREA)
                cv2.imshow('panorama (any key closes)', pano)
                cv2.waitKey(0)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
