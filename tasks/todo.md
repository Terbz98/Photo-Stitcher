# P1 task list

Verification command for every task: `.venv/bin/python -m pytest P1/tests -q` (from Final_Project).

## Done
- [x] M1 known-homography recovery (eval_m1.py)
- [x] M2 two-image stitch, gain compensation, feather blend, CLI
- [x] Test suite + two adversarial review cycles reconciled

## Task 1: compose N images on one canvas  (S)  — DONE 2026-11-18
- Acceptance: `compose_many(imgs, Hs_to_ref, mode, gain)` returns one panorama; with 2 images it
  equals the current `compose` output; gains are chained from the reference outward.
- Verify: new tests (2-image equivalence, 3 translated images cover the union, inputs unmodified).
- Files: code/stitch.py, code/blend.py, tests/test_compose_many.py

## Task 2: chain homographies to the centre image  (S)  — DONE 2026-11-18; criteria reworded 2026-11-24 (see SPEC M3)
- Measurement: `code/eval_chain.py` -> `results/chain_metrics.json` (5 cases x 10 seeds, n = 3, 4; corner error + overlap
  misalignment). Old acceptance (< 5 px corner error per chain) not met on every seed; new M3 met. Subset pinned in
  `tests/test_eval_criteria.py`.
- Acceptance: `estimate_chain(imgs)` returns H to the centre image for each image or names the
  pair that failed; synthetic 3- and 4-image chains have mean corner error < 5 px.
- Verify: tests on synthetic chains (synth.py extended with `make_chain`).
- Files: code/stitch.py, code/synth.py, tests/test_chain.py
- Depends on: Task 1

## Checkpoint A  — DONE 2026-11-18
- [x] Suite passes; 3-image synthetic panorama figure saved and inspected (`code/demo_chain.py`,
  `results/chain3_panorama.png`: corner error 1.06/0/4.57 px, gains within 0.2%).

## Task 3: Laplacian pyramid blend  (M)  — DONE 2026-11-18; criteria reworded 2026-11-24 (see SPEC M4)
- Measurement: `code/eval_blend.py` -> `results/blend_sweep.json` (72-case gain sweep). New criterion met: pyramid <= 0.2 x
  overwrite in every case (max 0.192), median pyramid/feather 0.67 (max 1.68; re-measured 2026-11-25 with the banded seam_step). Subset pinned in `tests/test_eval_criteria.py`.
  Old acceptance below (seam less visible than feather) was not met in every case.
- Result: gain-only seam step pyramid 0.0024 vs feather 0.0032 on the demo crop, but 0.7-1.1x feather across
  crops (not asserted). Under 4 px misregistration pyramid keeps detail (0.0188 vs ref 0.0185), feather ghosts
  (0.0150): tested. Acceptance wording needs the user's decision.
- Acceptance: `blend_pyramid(imgs, weights, levels)`; identical inputs return the input; result
  within input range (small tolerance); seam on the gain-change test less visible than feather
  (max intensity step across the seam measured).
- Verify: unit tests + blend comparison figure.
- Files: code/blend.py, code/imfilter.py, tests/test_pyramid.py
- Depends on: Task 1

## Task 4: CLI for N images  (S)  — DONE 2026-11-18
- Acceptance: `stitch.py A B C [D] --blend feather|overwrite|pyramid`; first..last in left-to-right
  order; clean "FAILED:" on any failing pair, naming it.
- Verify: subprocess tests.
- Files: code/stitch.py, tests/test_stitch.py
- Depends on: Tasks 2, 3

## Checkpoint B  — DONE 2026-11-24
- [x] Suite passes; adversarial review of Tasks 1-4 (13 findings: 6 fixed test-first in `tests/test_review_cycle3.py`,
  7 accepted and listed in SPEC Known limits); review with user.

## Task 5: live capture script  (S)  — DONE 2026-11-25 with a fake camera (`tests/test_capture.py`); real camera by hand
- Acceptance: `capture.py --camera N --set NAME` shows a preview, saves frames on key press to
  data/NAME/, then runs the stitcher; `--list-cameras`.
- Verify: frame-saving logic tested with a fake capture object; real camera test by hand.
- Files: code/capture.py, tests/test_capture.py
- Depends on: Task 4

## Task 6: evaluation script  (M)  — DONE 2026-11-24 on synthetic sets (`tests/test_evaluate.py`); final numbers need real photos
- Acceptance: `evaluate.py` writes results/eval_metrics.json and figures: blend ablation, gain
  ablation, runtime per stage, failure cases, cv2.Stitcher reference panoramas.
- Verify: runs end to end on synthetic sets; JSON is strict.
- Files: code/evaluate.py
- Depends on: Tasks 2, 3

## Task 7: optimal seam  (M)  — DONE 2026-11-25
- `seam.py` (findOptSeam from Lab 8 + seam_labels), `--blend seam`; `tests/test_seam.py` (mutants checked: 6/6
  plus outside-cost mutant killed).

## Task 8: cylindrical projection  (M)  — DONE 2026-11-25
- `cylinder.py`, `--fov DEG`, `synth.make_rotation_views`; `tests/test_cylinder.py` (4/4 mutants killed).
- `eval_extensions.py` -> `results/ext_metrics.json`, `ext_ghost.png`, `ext_cylinder.png`; `tests/test_eval_extensions.py`.

## Checkpoint D
- [x] Adversarial review of Tasks 5, 7, 8 (2026-11-25, 13 findings). Fixed test-first: seam mode was a hard cut
  (one-hot weights made blend_pyramid reproduce the label overwrite) -> full-footprint weights, 16 px edge margin,
  16 px difference dilation, tie to the middle; ghost metric rewarded hard cuts -> added seam visibility + gain
  case; capture deleted old frames before the camera opened -> deferred deletion, data/capture/SET, --fov checked
  first, 30 failed reads tolerated, cv2.error caught, stitch timeout, panorama scaled to the screen; --fov > 120
  refused; seam input checks (3 channels, finite); docstrings (cylinder parity/long focal, 2-image metrics key);
  tighter cylinder test; brute-force DP test; 3-way overlap test. Accepted: evaluation circularity (real lens open).
- [ ] Cross-model review: `.venv/bin/python P1/review/make_prompts.py`, paste `review/cross_model_*.md` into another
  model, answers into `review/output.md`.

## Task 9: GUI (Seamline)  (M)  — DONE 2026-11-26 in headless Chrome (fake camera); real camera / Finder / save dialog by hand
- [x] `GUI_SPEC.md`; `code/app.py` + `tests/test_app.py` (API); `code/gui/*` + `tests/test_gui.py` (palette contrast
  light/dark, JS logic via node, page wiring); every screen driven end to end in headless Chrome, no console errors.
- [x] Adversarial review 2026-11-26 (17 front-end, 8 server findings): fixed test-first. Front end via the
  headless-Chrome test `tests/gui/e2e.mjs` (double-click Stitch/Download, Undo of Clear all with queued
  uploads or re-added photos, pointer cancel, Space on focused buttons, camera stream left on) and
  `logic.test.mjs`; server in `tests/test_app.py` (Content-Length, uint8 decode, busy port, SIGTERM cleanup,
  Host/Origin, socket timeout, route). Not fixed: thumbnails are full-size blobs; autoscroll only while moving.
- [ ] Hand test: vault note "DSP Lab Final Project — P1 GUI Test Guide".

## Checkpoint C
- [ ] Demo criterion measured on real photos; report figures ready.
