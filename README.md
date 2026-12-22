<p align="center">
  <img src="./assets/readme/hero.png" width="100%" alt="Seamline turns overlapping photos into one panorama. Two outlined photos overlap on a stitched view of a rocky coast.">
</p>

# Seamline

Add overlapping photos by drag and drop, from a folder or with the camera. Seamline stitches them, shows the panorama
and saves it.

**[Try it in your browser](https://terbz98.github.io/Photo-Stitcher/)**: nothing to install. Stitching runs on your
computer and photos are never uploaded. The first load takes a moment.

DSP Lab final project (P1). Feature detection, matching, RANSAC homographies, warping and blending are our own numpy
code. The stitching code uses OpenCV only to read, write and resize images.

## How it works

<p align="center">
  <img src="./assets/readme/how-it-works.png" width="100%" alt="Three steps. Match: 65 matches agree and 3 are rejected. Align: the photos form one view, but the join shows. Blend: brightness is evened and the join fades.">
</p>

1. **Match**: our Harris detector finds corners in both photos and pairs the ones that look alike. RANSAC keeps the
   pairs that agree with each other (here 65 of 68).
2. **Align**: those pairs give the homography that warps the second photo onto the first.
3. **Blend**: a gain evens out the brightness, then the overlap is blended.

The pictures on this page are real output from a test pair: two overlapping views cut from one photo, the second
rotated, distorted and made brighter (`data/synth/sea/`).

## Download (no Python needed)

Get `Seamline-macOS.zip` (Apple Silicon) or `Seamline-Windows.zip` from [Releases](../../releases). Builds of every push
are under [Actions](../../actions) → *build* → Artifacts.

- **macOS**: unzip and drag `Seamline.app` to Applications. For the first launch, right-click → Open → Open (the app is
  not signed, so macOS says "unidentified developer").
- **Windows 10/11**: unzip, keep the folder together and run `Seamline\Seamline.exe`. If SmartScreen appears, choose
  More info → Run anyway.

## Run from source (Python 3.13)

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt          # Windows: .venv\Scripts\python ...
.venv/bin/python code/desktop.py      # native window (WebKit on macOS, WebView2 on Windows)
.venv/bin/python code/app.py          # same GUI in a Chrome app window / browser at http://127.0.0.1:8765/
```

## Known limits

- Rotation between shots up to ~10 deg (up to ~30 deg with `--orient`), scale change up to ~1.2x (single scale).
- Needs texture: on blurred or flat scenes `stitch.py` fails with a clear message. The app places such a pair roughly
  (`--best-effort`) and says so on the result screen: "Rough panorama", with the names of the photos.
- Images under ~200 px per side yield too few corners.
- Alpha channels are ignored. Canvas limited to 16 MP.

## Command-line tools

Run these from `code/`:

```bash
python eval_m1.py                 # known-homography recovery table -> results/m1_metrics.json
python demo_m2.py                 # two-image stitch, figures -> results/m2_*
python stitch.py A.jpg B.jpg [C.jpg ...] --name myset   # left to right -> results/myset_*
python capture.py --set myset [--fov 69.4]  # camera: SPACE save, U undo, ENTER stitch, Q quit
python evaluate.py [--sets synth_sea myset]     # blend/gain ablation, runtime, failures, cv2
python eval_extensions.py                       # seam ghosting + planar vs cylinder
python eval_robust.py [--sets myset] [--fov 69.4|auto]   # before/after: --anms, --orient, --model, --rgb-gain
```

<details>
<summary><b><code>stitch.py</code> options</b></summary>

| Option | What it does |
|---|---|
| `--width 800` | Photos wider than this are shrunk to it |
| `--blend feather\|overwrite\|pyramid\|seam` | Blend mode |
| `--no-gain` | Turn off brightness compensation |
| `--rgb-gain` | One gain per colour channel (white balance) |
| `--fov DEG\|auto` | Cylindrical projection for wide turns; `auto` reads the field of view from the first photo's EXIF |
| `--anms` | Spread the corners (adaptive non-maximal suppression) |
| `--orient` | Rotation-invariant descriptor (dominant gradient orientation) |
| `--model homography\|similarity\|translation` | RANSAC model; similarity suits `--fov` |
| `--retry` | Try a failed pair again with oriented descriptors, then with the full homography |
| `--best-effort` | Never fail on a pair: place it by phase correlation, a weak RANSAC match or side by side, and list it under `approximate` in the metrics |
| `--budget MP` | Memory bound: when photos x panorama pixels exceed MP megapixels, the blend runs at a smaller scale; matching keeps full detail |
| `--seed 0`, `--out DIR` | Random seed and output folder |

`--anms`, `--orient`, `--model`, `--rgb-gain`, `--retry`, `--best-effort` and `--budget` were added after the proposal
review and are off by default.

All three versions of the app run `stitch.py` with `--anms --rgb-gain --retry --best-effort --budget 10`, plus
`--model similarity` under Wide turn (`photos.stitch_args`). The oriented descriptor is only a retry, because it finds
fewer matches on photos that are not rotated. Under Wide turn the page fills in the field of view from the photos' EXIF
when they have one. On phones and tablets the web page sends a budget of 4, because their browsers close tabs that use
too much memory.

</details>

## Development

Specs: `SPEC.md` (pipeline), `GUI_SPEC.md` (GUI), `NATIVE_SPEC.md` (desktop and web versions).

<details>
<summary><b>Test</b></summary>

```bash
.venv/bin/python -m pytest tests -q
SEAMLINE_DESKTOP=1 .venv/bin/python -m pytest tests/test_desktop.py   # opens the real window
SEAMLINE_E2E=1 .venv/bin/python -m pytest tests/test_gui_e2e.py -s    # headless Chrome, fake camera
```

</details>

<details>
<summary><b>Build the app</b></summary>

```bash
.venv/bin/python -m pip install -r packaging/requirements-build.txt
.venv/bin/python -m PyInstaller packaging/seamline.spec --noconfirm   # dist/Seamline.app or dist/Seamline/
dist/Seamline.app/Contents/MacOS/Seamline --self-test data/synth/sea/a.jpg data/synth/sea/b.jpg
```

CI (`.github/workflows/build.yml`) runs the tests and builds both apps on macOS and Windows for every push; a tag `v*`
attaches the zips to a GitHub Release.

</details>

<details>
<summary><b>Files</b></summary>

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

</details>

<details>
<summary><b>Data</b></summary>

- `data/base/`: source images copied from Labs 5, 7, 8.
- `data/synth/<name>/a.jpg, b.jpg`: generated pairs.
- Real photo sets go in `data/<set>/` as 00.jpg, 01.jpg, ... (left to right): `data/PHOTO_PROTOCOL.md`.

</details>

## Real photos

Tested on two handheld phone sets of one room (3 and 5 photos, 39-47° between shots; the photos are not in this repo).
With Wide turn on, both sets stitch with every photo, in 0.8 s and 2.0 s on an Apple M5. With Wide turn off, neither does.

## Not done yet

- More real photo sets: outdoors, little texture, moving people.
- `capture.py` with a real camera (by hand).
- Cross-model review.
