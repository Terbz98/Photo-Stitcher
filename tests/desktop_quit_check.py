"""Opens the real window, then quits the app the way the menu / Cmd+Q does (macOS: NSApp terminate:, which
exits the process without returning from webview.start). First stdout line: WORKDIR <path>.
Run through tests/test_desktop.py with SEAMLINE_DESKTOP=1."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'code'))
import desktop  # noqa: E402


def quit_like_the_menu(w):
    time.sleep(1.5)
    print('WORKDIR', w._js_api._server.work_dir, flush=True)
    if sys.platform == 'darwin':
        import AppKit
        from PyObjCTools import AppHelper
        AppHelper.callAfter(AppKit.NSApp.terminate_, None)
    else:
        w.destroy()


desktop.main([], on_start=quit_like_the_menu)
