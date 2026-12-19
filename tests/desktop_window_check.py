"""Drives the real native window: pick a folder -> stitch -> save, with the two native dialogs scripted.
desktop_window_check.py PHOTO_DIR OUT_DIR; last stdout line is JSON; exit 0 when every step passed.
Run through tests/test_desktop.py with SEAMLINE_DESKTOP=1."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'code'))
import desktop  # noqa: E402

PHOTOS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
DEST = OUT / 'saved_pano.jpg'
asked = []


def scripted(self, kind, **kw):
    asked.append(kind)
    return str(PHOTOS) if kind == desktop.FOLDER else str(DEST)


desktop.Bridge._dialog = scripted
result = {'saved': False}


def until(w, js, what, timeout=90):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if w.evaluate_js(js):
            return
        time.sleep(0.2)
    raise AssertionError('timed out waiting for ' + what)


def steps(w):
    try:
        until(w, "!!(window.pywebview && window.pywebview.api && window.pywebview.api.pick_folder)", 'bridge')
        until(w, "!!document.querySelector('#blend-help').textContent", 'the page to be wired')   # else the click is lost
        w.evaluate_js("document.querySelector('#btn-folder').click()")
        until(w, "document.querySelectorAll('#strip .thumb[data-state=\"ready\"]').length === 2", 'two ready photos')
        result['names'] = w.evaluate_js(
            "[...document.querySelectorAll('#strip .thumb-name')].map(e => e.textContent).join(',')")
        w.evaluate_js("document.querySelector('#btn-stitch').click()")
        until(w, "document.querySelector('#screen-result').hasAttribute('data-active')", 'result screen', 180)
        w.evaluate_js("document.querySelector('#btn-download').click()")
        until(w, "document.querySelector('#screen-saved').hasAttribute('data-active')", 'saved screen')
        result['saved_text'] = w.evaluate_js("document.querySelector('#saved-text').textContent")
        result['saved'] = DEST.is_file() and DEST.read_bytes()[:3] == b'\xff\xd8\xff'
        result['dialogs'] = asked
        result['errors'] = w.evaluate_js("document.querySelector('#toast').hidden ? '' : "
                                         "document.querySelector('#toast').textContent")
    except Exception as e:
        result['error'] = str(e)
        try:                            # what the page showed when it stopped (CI has no screen to look at)
            result['page'] = w.evaluate_js(
                "JSON.stringify({screen: document.querySelector('.screen[data-active]')?.id,"
                " thumbs: [...document.querySelectorAll('#strip .thumb')].map(t => t.dataset.state),"
                " toast: document.querySelector('#toast').hidden ? '' : document.querySelector('#toast').textContent})")
        except Exception as e2:
            result['page'] = 'unavailable: %s' % e2
    finally:
        w.destroy()


desktop.main([], on_start=steps)
print(json.dumps(result))
ok = result['saved'] and result.get('names') == 'a.jpg,b.jpg' and asked == [desktop.FOLDER, desktop.SAVE] \
    and 'saved_pano.jpg' in result.get('saved_text', '')
sys.exit(0 if ok else 1)
