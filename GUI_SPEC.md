# P1 GUI spec: "Seamline" (photos or camera -> panorama -> download)

Added 2026-11-25. Reference flow: LocalSend / Google Drive upload screen.

## Objective
One window for the demo and for real tests: add photos (drag and drop files or folders, browse, or the laptop /
Continuity camera), stitch them with our own pipeline (`stitch.py`, with the options of `photos.stitch_args`), preview, download, start over.

## Decisions
- Local web app: `code/app.py` (Python stdlib `http.server`, bound to 127.0.0.1) serves `code/gui/` and a JSON API.
  Opens Chrome in app mode (`--app=URL`, no tabs or address bar) if installed, else the default browser.
  Why: native drag and drop of files and folders, camera via getUserMedia (localhost is a secure context),
  save dialog via the File System Access API, no new Python dependency, no build step.
- Stitching runs `stitch.py` as a subprocess (same code path, same `FAILED:` messages as the CLI; cancellable).
  A pair that cannot be matched does not fail the job (`--best-effort`): it is placed roughly, and the result says so.
- Capture in the browser: preview + faint right third of the last shot over the left third (as `capture.py`).
- Captured frames and dropped files land in the same ordered tray; one Stitch button for both.

## Screens (one page, state machine)
1. Home: drop zone (dashed rounded rectangle, photo icons, "Drag and drop photos here", "or browse files ·
   choose a folder" buttons (the keyboard path), accepted types), "or", "Take photos with camera" (camera icon).
   Files dragged anywhere over the window light the drop zone. At most 30 photos.
2. Tray (home with photos): ordered thumbnails (index, name, pixel size once loaded, upload state, remove),
   drag to reorder (touch: hold 250 ms, then drag; a swipe scrolls; pointer cancel reverts) or arrow keys, Delete removes, "Sort by name", "Clear all" with Undo;
   drop zone and camera shrink to one "add more" row; options (blend: seam default / pyramid / feather / overwrite; "Wide turn
   (cylinder)" toggle with field of view in degrees: from the EXIF of the first photo that has one, else 65, until
   the user types one; an empty tray starts over), primary "Stitch N photos", "Clear all".
3. Camera (phones: the rear one): live preview with overlay guide, camera picker, shutter (Space), undo, thumbnails, "Done" -> tray.
4. Stitching: indeterminate progress, elapsed seconds, Cancel.
5. Result: panorama fit to the window, facts (photos, size in px, blend, time), "Download" (save dialog;
   fallback: browser download), "Back to photos" (keeps the tray). If a pair was placed roughly: heading "Rough
   panorama" and a notice with the photo names, how they were placed (side by side / estimate) and what to check.
6. Saved: confirmation with the file name, "Back to main menu" (clears the tray), "Back to photos".
7. Failed (cylinder settings, canvas size, timeout, lost server): plain-language reason + hint, raw message expandable,
   "Back to photos".

## API (JSON unless stated; ids are 32 hex chars)
- `GET /` and `GET /gui/<file>`: static files from `code/gui/` only (no traversal).
- `POST /api/photos` raw image body, header `X-Filename` (URL-encoded) -> 201 `{id, name, width, height, fov}`
  (fov: degrees from the EXIF, or null);
  400 `{error}` for empty, unreadable, HEIC/HEIF (hint: JPEG / "Most Compatible"), unsupported type;
  413 over 64 MB. Stored in a per-run temp dir, decoded once with `stitch.load` to validate.
- `POST /api/jobs` `{photos: [id, ...] (2..30), blend, fov: null | number}` -> 202 `{id}`; 400 on bad input.
  One job at a time: a new job cancels the running one.
- `GET /api/jobs/<id>` -> `{state: running|done|failed|cancelled, elapsed_s, error?, info?}`;
  info = `{photos, width, height, blend, fov, approximate}`; approximate = the pairs placed roughly,
  `[{pair: [i, j], placed: 'beside' | 'estimate'}]`, empty when every pair matched.
- `DELETE /api/jobs/<id>` -> cancel (kills the subprocess).
- `GET /api/jobs/<id>/pano.jpg` -> image/jpeg (404 unless done). The page downloads it from a blob.
- Requests whose Host is not localhost / 127.0.0.1 get 403 (DNS rebinding); POST/DELETE with a foreign
  Origin get 403 (cross-site requests). Content-Length must be 1-12 ASCII digits.
- Accepted types: .png .jpg .jpeg .bmp .tif .tiff .webp (what OpenCV reads).

## Design
- Palette: own, not P5's. Warm stone neutrals + "golden hour" ember accent, OKLCH ramps 50-950, semantic
  tokens (bg, surface, text 1-3, border, accent, success, danger), light and dark from the start
  (dark derived, not inverted). Text pairs >= 4.5:1, UI parts >= 3:1, checked by a test in both modes.
- System font, size-specific tracking; icons inline SVG; motion per apple-design / emil-design-eng /
  animate (transform + opacity only, custom ease-out, < 300 ms except sheets, press scale 0.97,
  reduced-motion and hover gating). No motion on keyboard actions (Space shutter).

## Success criteria
- pytest: API tests (upload ok / rejected types / too large, job done / failed / cancelled, pano served,
  traversal, Host and Origin refused), palette contrast test, JS logic tests via `node --test`.
- Browser: `SEAMLINE_E2E=1 .venv/bin/python -m pytest P1/tests/test_gui_e2e.py -s` drives headless Chrome
  (fake camera) through every screen with assertions; needs Chrome reaching 127.0.0.1 (outside a sandbox).
- Not verifiable here (user test, guide in the vault): real camera, Finder drag and drop, save dialog.

## Out of scope
HEIC decoding, automatic photo ordering, zoom/pan on the result, a phone-specific layout (the narrow layout, touch gestures and wording are covered).
