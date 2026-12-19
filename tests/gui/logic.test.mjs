// Run: node --test P1/tests/gui/   (also run by P1/tests/test_gui.py)
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  isAccepted, isHeic, naturalSort, move, formatBytes, explainError, canStitch, stitchLabel,
  downloadName, blendHelp, countLabel, dropIndex, restoreCleared, MAX_PHOTOS, roughNotice,
} from '../../code/gui/logic.js';

test('accepted types are the ones OpenCV reads, any case', () => {
  for (const n of ['a.jpg', 'B.JPEG', 'c.png', 'd.bmp', 'e.tif', 'f.TIFF', 'g.webp']) assert.equal(isAccepted(n), true, n);
  for (const n of ['a.gif', 'b.heic', 'c', 'jpg', 'd.jpg.txt', '.DS_Store']) assert.equal(isAccepted(n), false, n);
});

test('heic is recognised by name', () => {
  assert.equal(isHeic('IMG_1.HEIC'), true);
  assert.equal(isHeic('x.heif'), true);
  assert.equal(isHeic('x.jpg'), false);
});

test('natural sort puts IMG_2 before IMG_10 and is stable for equal names', () => {
  const items = [{ name: 'IMG_10.jpg', k: 1 }, { name: 'img_2.jpg', k: 2 }, { name: 'IMG_9.jpg', k: 3 }, { name: 'IMG_9.jpg', k: 4 }];
  assert.deepEqual(naturalSort(items).map((i) => i.k), [2, 3, 4, 1]);
  assert.deepEqual(items.map((i) => i.k), [1, 2, 3, 4], 'input not modified');
});

test('move returns a new array with one element moved', () => {
  const a = ['a', 'b', 'c', 'd'];
  assert.deepEqual(move(a, 0, 2), ['b', 'c', 'a', 'd']);
  assert.deepEqual(move(a, 3, 0), ['d', 'a', 'b', 'c']);
  assert.deepEqual(move(a, 1, 1), a);
  assert.deepEqual(move(a, 1, 99), ['a', 'c', 'd', 'b'], 'clamped');
  assert.deepEqual(a, ['a', 'b', 'c', 'd']);
});

test('formatBytes', () => {
  assert.equal(formatBytes(512), '512 B');
  assert.equal(formatBytes(2048), '2 KB');
  assert.equal(formatBytes(3.4 * 1024 * 1024), '3.4 MB');
});

test('stitch is allowed only with 2+ ready photos and none pending or failed', () => {
  const r = (state) => ({ state });
  assert.deepEqual(canStitch([]), { ok: false, reason: 'Add at least 2 photos' });
  assert.deepEqual(canStitch([r('ready')]), { ok: false, reason: 'Add at least 2 photos' });
  assert.equal(canStitch([r('ready'), r('ready')]).ok, true);
  assert.deepEqual(canStitch([r('ready'), r('uploading')]), { ok: false, reason: 'Waiting for 1 photo to load' });
  assert.deepEqual(canStitch([r('ready'), r('ready'), r('error')]), { ok: false, reason: 'Remove the photo that could not be read' });
  assert.equal(canStitch(new Array(31).fill(r('ready'))).ok, false);
});

test('labels', () => {
  assert.equal(stitchLabel(1), 'Stitch photos');
  assert.equal(stitchLabel(4), 'Stitch 4 photos');
  assert.equal(countLabel(1), '1 photo');
  assert.equal(countLabel(3), '3 photos');
  assert.match(blendHelp('seam'), /cuts around/i);
  for (const b of ['pyramid', 'feather', 'overwrite']) assert.ok(blendHelp(b).length > 10, b);
});

test('download name carries a sortable timestamp', () => {
  assert.equal(downloadName(new Date(2026, 10, 5, 9, 7)), 'panorama_20261105_0907.jpg');
});

test('explainError: no overlap names both photos and suggests order and overlap', () => {
  const e = explainError('pair (1, 2) IMG_2.jpg -> IMG_3.jpg: only 5 inliers (need 12); images may not overlap enough');
  assert.match(e.title, /IMG_2\.jpg.*IMG_3\.jpg/);
  assert.match(e.hint, /order/i);
  assert.match(e.hint, /overlap/i);
});

test('explainError: too few corners names the plain photo', () => {
  const e = explainError('pair (0, 1) wall.jpg -> b.jpg: too few corners in wall.jpg (3 found)');
  assert.match(e.title, /wall\.jpg/);
  assert.match(e.hint, /plain|blur/i);
});

test('explainError: too few corners in both photos names both', () => {
  const e = explainError('pair (0, 1) wall_0.png -> wall_1.png: too few corners in wall_0.png (0 found) and wall_1.png (0 found)');
  assert.match(e.title, /wall_0\.png and wall_1\.png/);
});

test('explainError: cylinder field of view too wide, horizon and canvas, timeout, fallback', () => {
  assert.match(explainError('--fov 150 is too wide for the cylinder: only ...').hint, /field of view/i);
  assert.match(explainError('homography sends part of an image to infinity').hint, /Wide turn/);
  assert.match(explainError('canvas 9000 x 9000 too large; homography is probably wrong').hint, /Wide turn/);
  assert.match(explainError('pair (0, 1) a.jpg -> b.jpg: implausible homography').hint, /order/i);
  assert.match(explainError('stitch took over 300 s').title, /too long/i);
  const f = explainError('something odd');
  assert.ok(f.title.length > 0 && f.hint.length > 0);
});

// --- GUI review 2026-11-26 ---
test('explainError: lost server, restarted server, mixed widths', () => {
  assert.match(explainError('Lost connection to Seamline (is app.py still running?)').title, /lost connection/i);
  assert.match(explainError('Lost connection to Seamline (is app.py still running?)').hint, /app\.py/);
  assert.match(explainError('unknown photo id: 0123').hint, /add the photos again/i);
  assert.match(explainError('--fov needs images of one width (one camera); got widths [640, 800]').hint, /one camera/i);
});

test('dropIndex maps the dragged left edge to the nearest slot, clamped', () => {
  assert.equal(dropIndex(0, 0, 144, 4), 0);
  assert.equal(dropIndex(80, 0, 144, 4), 1);
  assert.equal(dropIndex(60, 0, 144, 4), 0);
  assert.equal(dropIndex(9999, 0, 144, 4), 3);
  assert.equal(dropIndex(-500, 0, 144, 4), 0);
  assert.equal(dropIndex(300, 20, 144, 1), 0);
});

test('restoreCleared puts cleared photos back first, skips ones added again, respects the cap', () => {
  const p = (name, size = 1, modified = 1) => ({ name, size, modified });
  const gone = [p('a'), p('b'), p('c')];
  const now = [p('b'), p('d')];
  assert.deepEqual(restoreCleared(now, gone).map((i) => i.name), ['a', 'c', 'b', 'd']);
  const many = Array.from({ length: MAX_PHOTOS }, (_, i) => p('n' + i));
  assert.equal(restoreCleared(many, gone).length, MAX_PHOTOS);
});

// --- audit 2026-12-19: rough placement (stitch.py --best-effort) is said on the result screen ---
test('roughNotice: nothing to say when every pair matched', () => {
  assert.equal(roughNotice([], ['a.jpg', 'b.jpg']), null);
  assert.equal(roughNotice(undefined, ['a.jpg', 'b.jpg']), null);
});

test('roughNotice: names the two photos and says what to check', () => {
  const n = roughNotice([{ pair: [0, 1], placed: 'beside' }], ['a.jpg', 'b.jpg']);
  assert.equal(n.title, "a.jpg and b.jpg don't line up");
  assert.match(n.text, /side by side/);
  assert.match(n.text, /left to right/);
});

test('roughNotice: an estimated position is worded as a guess, not as a failure', () => {
  const n = roughNotice([{ pair: [1, 2], placed: 'estimate' }], ['a.jpg', 'b.jpg', 'c.jpg']);
  assert.equal(n.title, 'b.jpg and c.jpg may not line up');
  assert.match(n.text, /estimate/);
  assert.doesNotMatch(n.text, /side by side/);
});

test('roughNotice: several pairs are counted and listed, at most three', () => {
  const names = ['a', 'b', 'c', 'd', 'e', 'f'];
  const n = roughNotice([0, 1, 2, 3, 4].map((i) => ({ pair: [i, i + 1], placed: 'beside' })), names);
  assert.equal(n.title, "5 of 5 neighbouring pairs don't line up");
  assert.match(n.text, /^a and b, b and c, c and d and 2 more\. /);
});
