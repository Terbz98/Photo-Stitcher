"""GUI static checks: palette contrast in light and dark (WCAG 2), the JS logic tests (node), page wiring."""
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

GUI = Path(__file__).resolve().parent.parent / 'code' / 'gui'
CSS = (GUI / 'app.css').read_text()

# (foreground, background, minimum ratio): 4.5 body text, 3.0 large text / UI parts
PAIRS = [('text-1', 'bg', 4.5), ('text-1', 'surface', 4.5), ('text-2', 'bg', 4.5), ('text-2', 'surface', 4.5),
         ('text-3', 'bg', 4.5), ('text-3', 'surface', 4.5), ('accent-text', 'bg', 4.5),
         ('accent-text', 'surface', 4.5), ('accent-text', 'accent-subtle', 4.5), ('on-accent', 'accent', 4.5),
         ('success', 'surface', 4.5), ('danger', 'surface', 4.5), ('danger', 'danger-subtle', 4.5),
         ('success', 'success-subtle', 4.5), ('text-1', 'surface-2', 4.5), ('text-2', 'surface-2', 4.5),
         ('accent', 'surface', 3.0), ('border-strong', 'surface', 3.0), ('border-strong', 'bg', 3.0),
         ('focus', 'bg', 3.0), ('focus', 'surface', 3.0),
         # review 2026-11-26: pairs the page uses that were not checked
         ('on-accent', 'border-strong', 3.0),          # switch knob on the off track (knob = --on-accent)
         ('accent-text', 'surface-2', 4.5), ('danger', 'surface-2', 4.5), ('focus', 'surface-2', 3.0),
         ('text-2', 'accent-subtle', 4.5), ('text-3', 'accent-subtle', 4.5),   # drop zone while dragging
         ('accent', 'bg', 3.0),
         ('text-1', 'accent-subtle', 4.5)]             # notice on the result screen


def oklch_to_srgb_linear(L, C, h):
    a, b = C * np.cos(np.deg2rad(h)), C * np.sin(np.deg2rad(h))
    l_, m_, s_ = (L + 0.3963377774 * a + 0.2158037573 * b, L - 0.1055613458 * a - 0.0638541728 * b,
                  L - 0.0894841775 * a - 1.2914855480 * b)
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    return np.array([4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
                     -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
                     -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s])


def block(selector_regex):
    m = re.search(selector_regex + r'\s*\{(.*?)\n\s*\}', CSS, re.S)
    assert m, selector_regex
    return dict(re.findall(r'--([\w-]+):\s*([^;]+);', m.group(1)))


LIGHT = block(r'/\* tokens:light \*/\s*:root')
DARK = {**LIGHT, **block(r'/\* tokens:dark \*/\s*:root')}


def resolve(tokens, name):
    v = tokens[name].strip()
    m = re.fullmatch(r'var\(--([\w-]+)\)', v)
    if m:
        return resolve(tokens, m.group(1))
    m = re.fullmatch(r'oklch\(\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\)', v)
    assert m, 'token --%s must be oklch(L C H) or var(--x), got %r' % (name, v)
    return tuple(float(x) for x in m.groups())


def luminance(lch):
    lin = oklch_to_srgb_linear(*lch)
    assert np.all(lin > -1e-3) and np.all(lin < 1 + 1e-3), 'out of sRGB gamut: oklch%s' % (lch,)
    return float(np.clip(lin, 0, 1) @ [0.2126, 0.7152, 0.0722])


def ratio(tokens, fg, bg):
    a, b = luminance(resolve(tokens, fg)), luminance(resolve(tokens, bg))
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


@pytest.mark.parametrize('mode', ['light', 'dark'])
@pytest.mark.parametrize('fg,bg,need', PAIRS)
def test_contrast(mode, fg, bg, need):
    tokens = LIGHT if mode == 'light' else DARK
    assert ratio(tokens, fg, bg) >= need, '%s on %s (%s): %.2f < %.1f' % (fg, bg, mode, ratio(tokens, fg, bg), need)


def test_every_palette_step_is_in_srgb_gamut():
    for name in LIGHT:
        if re.fullmatch(r'(stone|ember)-\d+', name):
            luminance(resolve(LIGHT, name))


def test_ramps_get_darker_step_by_step():
    for ramp in ('stone', 'ember'):
        steps = sorted((int(k.split('-')[1]), resolve(LIGHT, k)[0]) for k in LIGHT if k.startswith(ramp + '-'))
        assert len(steps) == 11
        assert all(a[1] > b[1] for a, b in zip(steps, steps[1:])), ramp


def test_dark_mode_is_defined_for_both_schemes_and_reduced_motion():
    for media in ('prefers-color-scheme: dark', 'prefers-reduced-motion: reduce', 'prefers-reduced-transparency: reduce',
                  'prefers-contrast: more', 'hover: hover) and (pointer: fine'):
        assert '@media (%s)' % media in CSS, media


def test_no_forbidden_motion_patterns():
    assert not re.search(r'transition(-property)?\s*:\s*all\b', CSS)
    assert not re.search(r'scale\(\s*0(\.0*)?\s*[,)]', CSS)
    assert not re.search(r'\bease-in\b(?!-)', CSS)
    for m in re.finditer(r'transition:\s*([^;]+);', CSS):          # UI transitions stay under 300 ms
        for ms in re.findall(r'(\d+)ms', m.group(1)):
            assert int(ms) <= 300, m.group(0)


def test_hover_effects_are_gated():
    outside = re.sub(r'@media \(hover: hover\) and \(pointer: fine\) \{.*?\n\}', '', CSS, flags=re.S)
    assert ':hover' not in outside


def test_components_use_tokens_not_raw_colours():
    body = CSS.split('/* ---------- base ---------- */', 1)[1]
    allowed = ('.thumb .idx', '.thumb .rm', '.thumb[data-state="uploading"]', '.thumb .spin', '.viewer', '.guide',
               '.flash', '.pill', 'prefers-reduced-transparency', 'shadow', '.switch-thumb')
    for rule in re.findall(r'([^{}]+)\{([^{}]*oklch\([^{}]*)\}', body):
        assert any(a in rule[0] or a in rule[1].split('oklch')[0] for a in allowed), rule[0].strip()


@pytest.mark.skipif(shutil.which('node') is None, reason='node not installed')
def test_js_logic():
    js = Path(__file__).parent / 'gui'
    r = subprocess.run(['node', '--test', str(js / 'logic.test.mjs'), str(js / 'webapi.test.mjs')],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]


def test_every_id_the_script_uses_exists_in_the_page():
    html = (GUI / 'index.html').read_text()
    ids = set(re.findall(r'id="([\w-]+)"', html))
    used = set(re.findall(r"\$\('#([\w-]+)'\)", (GUI / 'app.js').read_text()))
    assert used and used <= ids, sorted(used - ids)
