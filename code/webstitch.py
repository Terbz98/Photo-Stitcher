"""Stitching for the web version (GitHub Pages): gui/worker.js runs this inside Pyodide, the page has no server.
Same checks and messages as app.py (photos.py), same pipeline (stitch.py's command line, in-process).
Calls take and return JSON strings; photo bytes and the panorama travel as files in Pyodide's file system."""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

import stitch
from photos import approximate_pairs, check_photo, exif_fov, failure_message, job_budget, parse_job, stitch_args

_work = Path('/tmp/seamline')
_photos = {}                                # id -> (stored path, original name)


def reset(work_dir):
    """Forget every photo and use work_dir (tests; the worker keeps the default)."""
    global _work
    _photos.clear()
    _work = Path(work_dir)


def add_photo(pid, name, path):
    """Validates the file at path (written by the worker) and keeps it as photo pid: {id, name, width, height, fov}
    or {error}."""
    data = Path(path).read_bytes()
    try:
        w, h = check_photo(name, data)
    except ValueError as e:
        return json.dumps({'error': str(e)})
    dest = _work / 'photos' / (pid + Path(name).suffix.lower())
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), dest)
    _photos[pid] = (dest, name)
    return json.dumps({'id': pid, 'name': name, 'width': w, 'height': h, 'fov': exif_fov(data, w, h)})


def run_job(job_json):
    """Stitches {id, photos, blend, fov}: {state: done, info, pano_path} or {state: failed, error}."""
    req = json.loads(job_json)
    try:
        ids, blend, fov = parse_job(req, _photos)
    except ValueError as e:
        return json.dumps({'state': 'failed', 'error': str(e)})
    names = [_photos[i] for i in ids]
    out = _work / 'jobs' / str(req.get('id', 'job'))
    argv = ['stitch.py', *(str(p) for p, _ in names), '--out', str(out), '--name', 'pano',
            *stitch_args(blend, fov, job_budget(req.get('budget')))]
    saved = sys.argv, stitch.match_figure, stitch.match_figure_chain
    sys.argv = argv
    stitch.match_figure = stitch.match_figure_chain = lambda *a, **k: None    # keeps matplotlib out of the page
    try:
        stitch.main()
        error = None
    except SystemExit as e:                 # stitch.main fails with SystemExit('FAILED: ...')
        error = None if e.code in (None, 0) else failure_message(str(e.code), 1, names)
    except Exception as e:                  # anything else still ends the job with a message
        error = failure_message('FAILED: %s' % e, 1, names)
    finally:
        sys.argv, stitch.match_figure, stitch.match_figure_chain = saved
    pano_path = out / 'pano_pano.jpg'
    if error is None:
        img = cv2.imdecode(np.fromfile(str(pano_path), np.uint8), cv2.IMREAD_COLOR) if pano_path.is_file() else None
        if img is None:
            error = 'stitch wrote no panorama'
    if error is not None:
        return json.dumps({'state': 'failed', 'error': error})
    return json.dumps({'state': 'done', 'pano_path': str(pano_path),
                       'info': {'photos': len(ids), 'width': img.shape[1], 'height': img.shape[0], 'blend': blend,
                                'fov': fov, 'approximate': approximate_pairs(out)}})
