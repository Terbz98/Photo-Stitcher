"""Builds the web version (GitHub Pages) into site/: build_site.py [OUT_DIR]
site/index.html + site/gui/ (the page, unchanged) + site/py/ (the Python modules gui/worker.js loads)."""
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / 'code'


def modules():
    """The module list of gui/worker.js (the single source of which .py files the page needs)."""
    m = re.search(r'const MODULES = \[([^\]]*)\]', (CODE / 'gui' / 'worker.js').read_text())
    return [x.strip().strip("'") for x in m.group(1).split(',') if x.strip()]


def build(out):
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(CODE / 'gui', out / 'gui')
    shutil.copy(CODE / 'gui' / 'index.html', out / 'index.html')
    (out / 'py').mkdir()
    for m in modules():
        shutil.copy(CODE / (m + '.py'), out / 'py' / (m + '.py'))
    (out / '.nojekyll').write_text('')        # serve files as they are
    return out


if __name__ == '__main__':
    print(build(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'site'))
