# Spec: Seamline as a native desktop app (fork of P1)

Added 2026-11-30. Status: **approved 2026-12-01**: build both A (desktop) and B (web); Windows via GitHub Actions
first (no Windows PC at hand); PyInstaller OK. Repo: github.com/Terbz98/Photo-Stitcher (this folder is its clone).
Fork: copy of `Final_Project/P1/` at commit bed142a. `P1/` is not touched.

## Objective
Double-click an app icon (macOS Dock/Finder, Windows Start menu/desktop) and get Seamline in its own native
window: no browser, no terminal, no URL to copy. Same screens, palette and stitching pipeline as `P1/GUI_SPEC.md`.
Must run on macOS (Apple Silicon) and Windows 10/11. Shareable from GitHub.

## Evidence gathered (2026-11-30)
- pywebview 6.2.1 is already in `.venv`. Spike: our unchanged GUI loads in a native WKWebView window and renders
  (dark mode, OKLCH, `@starting-style`, pointer events). In that window: `getUserMedia` present, secure context,
  folder drops (`webkitGetAsEntry`) present, **`showSaveFilePicker` missing**.
- pywebview source: no camera-permission handler on macOS or Windows (the WebKit / WebView2 built-in prompt is used);
  the `<input webkitdirectory>` open panel ignores folders on macOS (`allowsDirectories` not read);
  Windows backend = WebView2 (Edge Chromium, preinstalled on Win 10/11) via `pythonnet`.
- The stitch pipeline only uses `cv2.imread/imdecode/imencode/resize`; the rest is our own numpy.
  Pyodide 0.29 ships numpy 2.2.5 and opencv-python 4.11, so the pipeline could also run inside a web page.
- Toolchains here: node/npm yes; Rust (Tauri) no; PyInstaller not installed (1.1 MB wheel).
- PySide6 wheels for macOS: Essentials 116 MB + Addons (QtWebEngine) 90 MB.
- A Windows build cannot be made on the Mac (PyInstaller does not cross-compile): it needs a Windows PC
  or a GitHub Actions `windows-latest` runner.

## Options compared
| Option | How it works | Reuses GUI + tests | Camera | Save dialog | Size of the app | Windows | Effort |
|---|---|---|---|---|---|---|---|
| **A. pywebview + PyInstaller** (recommended) | Python starts our server on a random port and opens a native window (WKWebView on Mac, WebView2 on Windows) | yes, all | system prompt (WebKit / Edge) | native, via a small Python bridge | ~150 MB (OpenCV dominates) | yes, same code | small |
| B. PWA on GitHub Pages + Pyodide | Static site; stitching runs as Python-in-WebAssembly in the page; "Install app" gives its own window and icon | GUI yes, server rewritten as in-page calls | browser prompt | `showSaveFilePicker` (Chrome/Edge) | nothing to install | yes (Chrome/Edge) | medium; slower stitching (single-thread WASM) |
| C. PySide6 + QtWebEngine | Qt window with bundled Chromium | yes | Qt permission signal to handle | Qt download signal → QFileDialog | ~350 MB | yes | medium |
| D. Tauri (Rust) + Python sidecar | Rust shell (system webview) runs a frozen Python server | yes | system prompt | Tauri dialog plugin | ~150 MB (sidecar) | yes | large (Rust + two builds) |
| E. Electron + Python sidecar | Bundled Chromium + frozen Python server | yes | Chromium prompt | Electron dialog | ~300 MB | yes | large |
| F. Native widgets (Tkinter / PySide6 widgets) | Rewrite every screen in a widget toolkit; camera via OpenCV | no (rewrite, lose design tests + e2e) | OpenCV (`capture.py`) | native | ~150 MB | yes | largest |

Why A: smallest change (one launcher file + a small bridge), one language, same code on both OSes, and the existing
pytest/node tests keep working. B is the strongest "GitHub-only" option and worth keeping as a later extra.
C/E bundle a second browser engine for no gain we need; D adds Rust; F throws away finished work.

"GitHub app": a GitHub App is a bot that acts on repositories, not this. What fits: **GitHub Releases** (a workflow
builds `Seamline-mac.zip` and `Seamline-windows.zip` on every tag) and, for option B, **GitHub Pages**.

## Design (option A)
- `code/desktop.py`: `make_server(0)` on a random free port in a background thread (no "port in use"), then
  `webview.create_window('Seamline', url, js_api=Bridge, width=1100, height=780, min_size=(720, 560),
  background_color` = our `--bg`) and `webview.start()`. Closing the window cancels a running job and deletes the temp dir.
- `Bridge.save_pano(job_id, name)`: native Save dialog (default folder Downloads, `.jpg` filter), copies the
  finished panorama, returns the chosen file name or `null` on cancel. `app.js` uses it when `window.pywebview`
  exists; browser behaviour unchanged.
- "Choose a folder": WKWebView never reports `allowsDirectories` to the open panel (tried: subclassed delegate,
  WebKit `DirectoryUploadEnabled` feature on; still False), so `Bridge.pick_folder()` shows the native folder dialog,
  `Server.share_folder` lists the visible files and serves only those photos at `/api/local/<token>`; the page
  fetches them as `File`s and adds them like a drop. Folder *drops* stay in the page (WebKit entries): user test.
- Quit from the menu / Cmd+Q ends the process inside `webview.start` on macOS; cleanup also runs on the window's
  `closing` event (found by launching the built app: its temp dir was left behind).
- Frozen app: `stitch.py` is started as `[sys.executable, stitch.py, ...]`; inside a PyInstaller app `sys.executable`
  is the app itself, so the app re-runs itself with `--stitch ...` (same subprocess, same cancel and timeout).
- macOS bundle: `Info.plist` gets `NSCameraUsageDescription` (without it macOS kills the app on camera use).
- Windows: WebView2 runtime (built in on Win 10/11); `pythonnet` comes with pywebview.
- No GUI redesign: window chrome stays the system title bar. Motion/palette rules from P1 still apply to any UI change.

## Commands
- Run from source: `.venv/bin/python P1_native/code/desktop.py` (Windows: `.venv\Scripts\python P1_native\code\desktop.py`)
- Build (on each OS): `python -m PyInstaller P1_native/packaging/seamline.spec` → `dist/Seamline.app` / `dist/Seamline/Seamline.exe`
- Tests: `.venv/bin/python -m pytest P1_native/tests -q`; window test: `SEAMLINE_DESKTOP=1 ... tests/test_desktop.py`

## Structure (new files only)
- `code/desktop.py`: launcher + Bridge. `packaging/seamline.spec`, `packaging/icon.icns|.ico`.
- `tests/test_desktop.py`: Bridge unit tests (save copies the pano, cancel returns None, bad job id refused, frozen
  stitch command) + opt-in real-window test (page loads, save bridge visible, folder pick, close cleans up).
- `.github/workflows/build.yml`: tests (incl. the real window) + both app builds with a `--self-test` on every
  push; a tag `v*` attaches `Seamline-macOS.zip` / `Seamline-Windows.zip` to a Release.

## Testing
TDD as before. Unit tests run anywhere. Real-window tests run on this Mac outside the sandbox.
Not verifiable here: camera prompt, Finder/Explorer drag and drop by hand, anything on Windows → vault test guide.

## Boundaries
- Always: tests first; leave `P1/` untouched; stage explicit paths only (never `git commit -a`).
- Ask first: new dependencies (PyInstaller), committing the fork, adding the GitHub workflow, pushing to GitHub.
- Never: code signing or Apple/Microsoft accounts on your behalf.

## Success criteria
1. Double-clicking `Seamline.app` opens the window within ~5 s with no terminal and no browser.
2. Add → stitch → preview → Download (native Save dialog) → Saved → main menu works in the native window.
3. "Choose a folder" and Finder drag-and-drop of a folder both add the photos.
4. Camera works after the system prompt (user test).
5. Same source builds and runs on Windows 10/11 (user test on a Windows PC or the CI build).
6. Full pytest suite passes; new desktop tests pass.

## Known limits
- Unsigned apps: macOS says "unidentified developer" (right-click → Open once); Windows SmartScreen says
  "More info → Run anyway". Removing these needs paid Apple ($99/yr) / code-signing certificates.
- App size ~150 MB per OS because of OpenCV + numpy.

## Open questions
1. Approve option A (pywebview + PyInstaller)? Or B (GitHub Pages PWA), or both?
2. Windows build: on your Windows PC, via a GitHub Actions workflow, or both?
3. OK to add PyInstaller to `.venv` and commit `P1_native/` on the main branch?
