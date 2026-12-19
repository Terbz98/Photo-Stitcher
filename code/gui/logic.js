// Pure helpers for the GUI (no DOM), tested by P1/tests/gui/logic.test.mjs.

export const ACCEPTED_EXT = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'];
export const MAX_PHOTOS = 30;               // the server refuses more in one job

const ext = (name) => {
  const i = name.lastIndexOf('.');
  return i > 0 ? name.slice(i).toLowerCase() : '';
};
export const isAccepted = (name) => ACCEPTED_EXT.includes(ext(name));
export const isHeic = (name) => ['.heic', '.heif'].includes(ext(name));

const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });
export const naturalSort = (items) => [...items].sort((a, b) => collator.compare(a.name, b.name));

export function move(arr, from, to) {
  const out = [...arr];
  const [x] = out.splice(from, 1);
  out.splice(Math.max(0, Math.min(to, out.length)), 0, x);
  return out;
}

// slot under the dragged tile: its left edge snapped to the nearest slot, clamped to the list
export const dropIndex = (left, left0, step, n) => Math.max(0, Math.min(n - 1, Math.round((left - left0) / step)));

// Undo of Clear all: cleared photos go back in front, except ones added again since; never above the cap
const sig = (i) => `${i.name}|${i.size}|${i.modified}`;
export function restoreCleared(current, gone) {
  const have = new Set(current.map(sig));
  const room = Math.max(0, MAX_PHOTOS - current.length);
  return gone.filter((i) => !have.has(sig(i))).slice(0, room).concat(current);
}

export function formatBytes(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${Math.round(n / 1024)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

export const countLabel = (n) => `${n} photo${n === 1 ? '' : 's'}`;
export const stitchLabel = (n) => (n >= 2 ? `Stitch ${n} photos` : 'Stitch photos');

export function canStitch(items) {
  const pending = items.filter((i) => i.state === 'uploading').length;
  if (items.some((i) => i.state === 'error')) return { ok: false, reason: 'Remove the photo that could not be read' };
  if (pending) return { ok: false, reason: `Waiting for ${countLabel(pending)} to load` };
  if (items.length < 2) return { ok: false, reason: 'Add at least 2 photos' };
  if (items.length > MAX_PHOTOS) return { ok: false, reason: `At most ${MAX_PHOTOS} photos at once` };
  return { ok: true, reason: '' };
}

const BLEND_HELP = {
  seam: 'Cuts around moving people and small misalignments, then smooths the brightness. Best default.',
  pyramid: 'Blends coarse brightness widely and fine detail narrowly. No hard edge, can ghost movers.',
  feather: 'Fades one photo into the next across the overlap. Soft, but moving things turn see-through.',
  overwrite: 'Each photo simply covers the previous one. Fast, shows hard edges.',
};
export const blendHelp = (b) => BLEND_HELP[b] ?? '';

const pad = (n) => String(n).padStart(2, '0');
export const downloadName = (d) =>
  `panorama_${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_${pad(d.getHours())}${pad(d.getMinutes())}.jpg`;

// stitch.py failure text -> what to tell the person and what to try
export function explainError(msg) {
  const pair = /pair \(\d+, \d+\) (.+?) -> (.+?): /.exec(msg);
  const both = pair ? `${pair[1]} and ${pair[2]}` : 'Two neighbouring photos';
  if (/too few corners in (.+?) \(/.test(msg)) {
    const who = [...msg.matchAll(/(?:too few corners in| and) (.+?) \(\d+ found\)/g)].map((m) => m[1]).join(' and ');
    return { title: `Not enough detail in ${who}`,
      hint: 'Plain walls, sky or blur give nothing to match. Include more texture, or hold the camera steadier.' };
  }
  if (/inliers|implausible homography|chain index/.test(msg)) {
    return { title: `${both} don't line up`,
      hint: 'Check the order (left to right) and that neighbours overlap by about a third.' };
  }
  if (/too wide for the cylinder|field of view/.test(msg)) {
    return { title: 'Field of view too wide', hint: 'Use the main camera and a field of view of 120° or less.' };
  }
  if (/infinity|too large; homography/.test(msg)) {
    return { title: 'The view turns too far for a flat panorama', hint: 'Turn on Wide turn and stitch again.' };
  }
  if (/took over|timed out|timeout/.test(msg)) {
    return { title: 'Stitching took too long', hint: 'Try fewer photos at once.' };
  }
  if (/Lost connection/.test(msg)) {
    return { title: 'Lost connection to Seamline', hint: 'Start it again (python P1/code/app.py), then add the photos again.' };
  }
  if (/unknown photo id/.test(msg)) {
    return { title: 'Seamline was restarted', hint: 'Clear the photos and add the photos again.' };
  }
  if (/one width/.test(msg)) {
    return { title: 'Photos of different sizes', hint: 'Wide turn needs photos from one camera at one size.' };
  }
  if (/not a readable image/.test(msg)) {
    return { title: 'A photo could not be read', hint: 'Remove it and add a JPG or PNG copy.' };
  }
  return { title: "Couldn't stitch these photos", hint: 'Check the order and overlap, then try again.' };
}

// stitch.py --best-effort places pairs it could not match; info.approximate lists them (photos.approximate_pairs).
// What the result screen says about them, or null when every pair matched
export function roughNotice(pairs, names) {
  if (!pairs?.length) return null;
  const both = pairs.map(({ pair: [i, j] }) => `${names[i]} and ${names[j]}`);
  const beside = pairs.some((p) => p.placed === 'beside');
  const verb = beside ? "don't line up" : 'may not line up';
  const more = both.length > 3 ? ` and ${both.length - 3} more` : '';
  return {
    title: both.length === 1 ? `${both[0]} ${verb}` : `${both.length} of ${names.length - 1} neighbouring pairs ${verb}`,
    text: (both.length > 1 ? `${both.slice(0, 3).join(', ')}${more}. ` : '')
      + (beside
        ? 'Photos without a match are placed side by side. Check the order (left to right), and that neighbours overlap by about a third and show some detail there.'
        : 'The position is an estimate from a weak match. Check the join before you use this.'),
  };
}
