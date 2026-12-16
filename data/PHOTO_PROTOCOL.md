# P1 photo sets: how to shoot them

All numbers so far come from synthetic images. The report and the demo need real sets.
One phone is enough. Budget: about 30 minutes for all sets.

## Camera settings
- Main camera (1x). Not the ultra-wide (0.5x): its lens distortion breaks the homography model.
- JPEG, not HEIC (OpenCV cannot read HEIC). iPhone: Settings > Camera > Formats > Most Compatible.
- Landscape, the same orientation for every photo of a set.
- Lock exposure and focus for the "locked" sets (iPhone: long-press the subject until "AE/AF LOCK").
  Leave it on auto for the "auto" sets: they test gain compensation.
- No zoom, no Live Photo, no portrait mode.

## How to shoot a set
1. Stand still. Turn the phone about itself (pivot at the phone, not your body; do not walk).
2. Keep the phone level (use the grid / level in the camera app).
3. Shoot left to right, about 1/3 overlap between neighbours (an object at the right third of one photo
   should be at the left third of the next).
4. 3 or 4 photos per set.

## Sets (folder names)
| Folder | Scene | Photos | Exposure | Tests |
|---|---|---|---|---|
| `indoor_locked` | lab or classroom, furniture and posters | 3 | locked | baseline indoor |
| `indoor_auto` | same spot as above | 3 | auto | gain compensation |
| `outdoor_locked` | campus, buildings with texture | 3 | locked | baseline outdoor |
| `outdoor_wide` | open view, turn about 150 deg in total | 4-5 | locked | cylinder (`--fov`) vs planar |
| `people` | corridor or plaza with people walking through the overlap | 3 | locked | optimal seam vs feather (ghosts) |
| `low_texture` | white wall or sky | 2-3 | locked | expected failure (report the message) |
| `demo_room` | Delta 209 if possible (demo room) | 3 | locked | rehearsal for the demo |

For `people`, take the photos a second or two apart so people move between shots.

## Field of view for `--fov`
`--fov auto` reads it from the 35 mm-equivalent focal length f35 in the first photo's info (EXIF); the app fills
it in under Wide turn. By hand: FOV = 2 atan(w35 / (2 f35)), where w35 = 43.3 mm x photo width / photo diagonal
(36 mm for a 3:2 landscape photo, 34.6 mm for 4:3). Example: f35 = 26 mm gives 67.3 deg for 4:3 (69.4 deg for 3:2).
Write f35 in `data/<set>/NOTES.txt` with the phone model.

## Files
Copy to `P1/data/<folder>/` and rename to `00.jpg, 01.jpg, ...` in left-to-right order
(stitch.py and evaluate.py take file-name order as left to right).

## Run (from `P1/code`)
    ../../.venv/bin/python stitch.py ../data/indoor_locked/*.jpg --name indoor_locked --blend seam
    ../../.venv/bin/python stitch.py ../data/outdoor_wide/*.jpg --name wide_planar
    ../../.venv/bin/python stitch.py ../data/outdoor_wide/*.jpg --name wide_cyl --fov auto
    ../../.venv/bin/python evaluate.py --sets indoor_locked indoor_auto outdoor_locked people
    ../../.venv/bin/python eval_robust.py --sets indoor_locked outdoor_locked outdoor_wide --fov auto

Results go to `P1/results/<name>_*`. The loader applies the EXIF rotation of phone photos
(checked with OpenCV 5.0); still check each photo is upright in `<name>_matches.png`.
