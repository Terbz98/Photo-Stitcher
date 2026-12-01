# PyInstaller spec for the desktop app. From P1_native/ (or the repo root of Photo-Stitcher):
#   python -m PyInstaller packaging/seamline.spec --noconfirm
# macOS -> dist/Seamline.app ; Windows -> dist/Seamline/Seamline.exe (keep the folder together).
import sys
from pathlib import Path

ROOT = Path(SPECPATH).parent
CODE = ROOT / 'code'
HERE = Path(SPECPATH)
VERSION = '1.0.0'

a = Analysis([str(CODE / 'desktop.py')], pathex=[str(CODE)], datas=[(str(CODE / 'gui'), 'gui')],
             hiddenimports=['stitch'], excludes=['tkinter', 'pytest', 'IPython', 'pygame'])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='Seamline', console=False,
          icon=str(HERE / ('icon.icns' if sys.platform == 'darwin' else 'icon.ico')))
coll = COLLECT(exe, a.binaries, a.datas, name='Seamline')

if sys.platform == 'darwin':
    app = BUNDLE(coll, name='Seamline.app', icon=str(HERE / 'icon.icns'), bundle_identifier='io.github.photostitcher.seamline',
                 version=VERSION,
                 info_plist={'NSCameraUsageDescription': 'Seamline uses the camera to take the photos you stitch.',
                             'NSHighResolutionCapable': True, 'CFBundleDisplayName': 'Seamline',
                             'LSApplicationCategoryType': 'public.app-category.photography'})
