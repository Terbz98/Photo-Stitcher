# Seamline: panorama stitcher on our own Harris detector

DSP Lab final project (P1). Feature detection, matching, RANSAC homographies, warping and blending are our own
numpy code (OpenCV only reads and writes image files). The app adds photos by drag and drop, a folder or the
camera, stitches them, previews the panorama and saves it.

**Try it in the browser:** https://terbz98.github.io/Photo-Stitcher/ (nothing to install; stitching runs on your
computer in Pyodide, photos are never uploaded; the first load takes a moment).

## Download (no Python needed)
[Releases](../../releases): `Seamline-macOS.zip` (Apple Silicon) and `Seamline-Windows.zip`. Builds of every push
are under [Actions](../../actions) → *build* → Artifacts.

- macOS: unzip, drag `Seamline.app` to Applications. First launch: right-click → Open → Open
  (the app is not signed, so macOS says "unidentified developer").
- Windows 10/11: unzip, keep the folder together, run `Seamline\Seamline.exe`. SmartScreen: More info → Run anyway.

## Run from source (Python 3.13)

    python -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt          # Windows: .venv\Scripts\python ...
    .venv/bin/python code/desktop.py      # native window (WebKit on macOS, WebView2 on Windows)
    .venv/bin/python code/app.py          # same GUI in a Chrome app window / browser at http://127.0.0.1:8765/

## Test

    .venv/bin/python -m pytest tests -q
    SEAMLINE_DESKTOP=1 .venv/bin/python -m pytest tests/test_desktop.py   # opens the real window
    SEAMLINE_E2E=1 .venv/bin/python -m pytest tests/test_gui_e2e.py -s    # headless Chrome, fake camera

## Build the app

    .venv/bin/python -m pip install -r packaging/requirements-build.txt
    .venv/bin/python -m PyInstaller packaging/seamline.spec --noconfirm   # dist/Seamline.app or dist/Seamline/
    dist/Seamline.app/Contents/MacOS/Seamline --self-test data/synth/sea/a.jpg data/synth/sea/b.jpg

CI (`.github/workflows/build.yml`) runs the tests and builds both apps on macOS and Windows for every push;
a tag `v*` attaches the zips to a GitHub Release. Specs: `SPEC.md` (pipeline), `GUI_SPEC.md` (GUI),
`NATIVE_SPEC.md` (desktop and web versions).

## Command-line tools (from `code/`)

    python eval_m1.py                 # known-homography recovery table -> results/m1_metrics.json
    python demo_m2.py                 # two-image stitch, figures -> results/m2_*
    python stitch.py A.jpg B.jpg [C.jpg ...] --name myset   # left to right -> results/myset_*
    python capture.py --set myset [--fov 69.4]  # camera: SPACE save, U undo, ENTER stitch, Q quit
    python evaluate.py [--sets synth_sea myset]     # blend/gain ablation, runtime, failures, cv2
    python eval_extensions.py                       # seam ghosting + planar vs cylinder
    python eval_robust.py [--sets myset] [--fov 69.4|auto]   # before/after: --anms, --orient, --model, --rgb-gain

`stitch.py` options: `--width 800`, `--blend feather|overwrite|pyramid|seam`, `--no-gain`, `--fov DEG|auto`
(cylindrical projection for wide turns; `auto` reads the field of view from the first photo's EXIF), `--seed 0`, `--out DIR`. Off by default (added after the proposal
review): `--anms` (spread the corners: adaptive non-maximal suppression), `--orient` (rotation-invariant
descriptor: dominant gradient orientation), `--model homography|similarity|translation` (RANSAC model; similarity
suits `--fov`), `--rgb-gain` (one gain per colour channel: white balance), `--retry` (a pair that fails is
tried again with oriented descriptors, then with the full homography), `--best-effort` (never fail on a pair:
one that cannot be matched is placed by phase correlation, a weak RANSAC match or side by side, and listed under
`approximate` in the metrics), `--budget MP` (memory bound: when photos x panorama pixels exceed MP megapixels the
blend runs at a smaller scale; matching keeps full detail; the web page sends 4 from phones and tablets, whose
browser tabs are closed when they use too much memory). The app (all three versions) runs `stitch.py` with
`--anms --rgb-gain --retry --best-effort --budget 10`, plus `--model similarity` under Wide turn (`photos.stitch_args`):
the oriented descriptor only as a retry, because it finds fewer matches on photos that are not rotated. Under Wide
turn the page fills in the field of view from the photos' EXIF when they have one.

## Files
| File | Purpose |
|---|---|
| `imfilter.py` | `my_imfilter` (from Lab 6), reflect-padded wrapper, separable Gaussian |
| `harris.py` | Harris response (from Lab 7 `find_corners`, no plotting), NMS, ANMS, sub-pixel corners |
| `features.py` | 8x8 patch descriptor from a 40x40 window (optionally oriented), SSD + ratio test + mutual check |
| `homography.py` | Normalized DLT, translation and similarity fits, RANSAC |
| `warp.py` | Bilinear sampling, canvas sizing, inverse warp, feather weight |
| `blend.py` | Gain compensation (luminance or per channel), overwrite, feather and Laplacian pyramid blends |
| `seam.py` | `findOptSeam` (from Lab 8) and `seam_labels`: minimum-difference seam through each overlap |
| `cylinder.py` | `to_cylinder`, `focal_from_fov`: cylindrical projection; `photo_fov`: field of view from EXIF |
| `capture.py` | Live capture: preview with a ghost of the last frame, saves data/SET/NN.jpg, stitches |
| `metrics.py` | Overlap misalignment, seam step; real photos: overlap photometric error, overlap sharpness, straight-line bending |
| `app.py` | GUI server: stdlib HTTP on 127.0.0.1, JSON API, runs `stitch.py` per job |
| `desktop.py` | Native window (pywebview) around `app.py`; native Save / folder dialogs; entry of the packaged app |
| `gui/` | GUI front end: `index.html`, `app.css` (OKLCH palette, light/dark), `app.js`, `logic.js` (pure helpers) |
| `stitch.py` | Pipeline + CLI + match figure |
| `synth.py` | Synthetic pairs and chains with known homographies; rotation views on a cylinder |
| `eval_m1.py`, `demo_m2.py`, `eval_chain.py`, `eval_blend.py`, `demo_chain.py`, `demo_blend.py` | Milestone scripts |
| `evaluate.py`, `eval_extensions.py`, `eval_robust.py` | Evaluation (Task 6; Tasks 7-8; proposal-review ablation) |

Convention: points are (x, y); `H_ab` maps image b coordinates into image a coordinates.

## Data
- `data/base/`: source images copied from Labs 5, 7, 8.
- `data/synth/<name>/a.jpg, b.jpg`: generated pairs.
- Real photo sets go in `data/<set>/` as 00.jpg, 01.jpg, ... (left to right): `data/PHOTO_PROTOCOL.md`.

## Known limits
- Rotation between shots up to ~10 deg (up to ~30 deg with `--orient`), scale change up to ~1.2x (single scale).
- Needs texture: on blurred or flat scenes `stitch.py` fails with a clear message. The app places such a pair roughly
  (`--best-effort`) and says so on the result screen: "Rough panorama", with the names of the photos.
- Images under ~200 px per side yield too few corners.
- Alpha channels are ignored. Canvas limited to 16 MP.

## Not done yet
Real photo sets and every number on them; capture.py with a real camera (by hand); cross-model review
(prompts: `review/make_prompts.py`).
