"""Checks shared by the server (app.py) and the web version's worker (webstitch.py in Pyodide)."""
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np

import stitch
from cylinder import photo_fov

PHOTO_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp')
HEIC_EXTS = ('.heic', '.heif')
HEIC_BRANDS = (b'heic', b'heix', b'hevc', b'heim', b'heis', b'mif1', b'msf1')   # ISO-BMFF brands of HEIC/HEIF
MIN_PHOTOS, MAX_PHOTOS = 2, 30
ID_RE = re.compile('[0-9a-f]{32}')
# The app turns on the robustness options of the proposal review (stitch.py; measured by eval_robust.py):
# spread corners and per-channel gain always; oriented descriptors only to retry a pair that failed (they cost
# matches on photos that are not rotated); a pair that still fails is placed roughly (stitch.py --best-effort,
# listed in the job info as 'approximate'); on the cylinder (Wide turn) a similarity model, the homography as retry.
APP_OPTIONS = ('--anms', '--rgb-gain', '--retry', '--best-effort')   # best effort: never fail on a pair
APP_CYLINDER_MODEL = 'similarity'
# memory bound (stitch.py --budget): (photos) x (panorama pixels) in megapixels before the blend is scaled down.
# 10 keeps 4 overlapping 800 px photos at full scale and holds 8 side-by-side ones to ~1.3 GB (seam blend); the web
# page sends a smaller one from touch devices (gui/webapi.js TOUCH_BUDGET_MP)
APP_BUDGET_MP = 10.0
MIN_BUDGET_MP, MAX_BUDGET_MP = 0.5, 100.0


def job_budget(value):
    """The --budget of a web job: the page's value if it is a number in [MIN_BUDGET_MP, MAX_BUDGET_MP], else APP_BUDGET_MP."""
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and MIN_BUDGET_MP <= value <= MAX_BUDGET_MP
    return float(value) if ok else APP_BUDGET_MP


def stitch_args(blend, fov, budget=APP_BUDGET_MP):
    """stitch.py options of an app job (server, desktop and web version alike)."""
    args = ['--blend', blend, *APP_OPTIONS, '--budget', str(budget)]
    if fov is not None:
        args += ['--fov', str(fov), '--model', APP_CYLINDER_MODEL]
    return args


def check_photo(name, data):
    """(width, height) of an uploaded photo (EXIF-rotated, as stitch.load), or ValueError with the message
    the page shows."""
    ext = Path(name).suffix.lower()
    if not data:
        raise ValueError('%s: empty upload' % name)
    if ext in HEIC_EXTS or (data[4:8] == b'ftyp' and data[8:12] in HEIC_BRANDS):
        raise ValueError('%s: HEIC is not supported. Export the photo as JPEG, or on iPhone set '
                         'Settings > Camera > Formats > Most Compatible.' % name)
    if ext not in PHOTO_EXTS:
        raise ValueError('%s: unsupported type. Accepted: %s' % (name, ' '.join(PHOTO_EXTS)))
    try:                                    # uint8 decode: 3 bytes/px, freed at once
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        img = None
    if img is None:
        raise ValueError('%s: not a readable image' % name)
    return img.shape[1], img.shape[0]


def exif_fov(data, width, height):
    """Horizontal field of view (deg, 0.1 deg steps) of a photo from its EXIF, or None: the page fills it in
    as the Wide turn field of view."""
    fov = photo_fov(data, width, height)
    return None if fov is None else round(fov, 1)


def approximate_pairs(out):
    """The neighbour pairs stitch.py placed roughly (--best-effort), from out/pano_metrics.json, for the notice on
    the result screen: [{pair: [i, j], placed: 'beside' (no match) | 'estimate'}]; [] if unknown."""
    try:
        rough = json.loads((Path(out) / 'pano_metrics.json').read_text()).get('approximate', [])
        return [{'pair': a['pair'], 'placed': 'beside' if a['how'].startswith('side by side') else 'estimate'}
                for a in rough]
    except (OSError, ValueError, AttributeError):
        return []


def failure_message(stderr, code, names):
    """The `FAILED: ...` line of stitch.py (else its last line), with stored paths replaced by upload names."""
    lines = [l.strip() for l in stderr.splitlines() if l.strip()]
    failed = [l for l in lines if l.startswith('FAILED: ')]
    msg = failed[-1][len('FAILED: '):] if failed else lines[-1] if lines else 'stitch failed (exit %d)' % code
    for path, name in names:
        msg = msg.replace(str(path), name)
    return msg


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
