"""Draws the app icon (icon.png 1024 px, icon.icns, icon.ico, and code/gui/icon-192/512.png for the web app)
from the favicon's three-card mark.
macOS shape: rounded square, 824 px body centred on a 1024 px canvas, with a soft drop shadow."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
S = 4                                        # supersampling
N, BODY = 1024 * S, 824 * S
OFF = (N - BODY) // 2
CARDS = [((2, 9, 16, 23), '#e3a27a'), ((9, 7, 23, 25), '#d4733f'), ((16, 9, 30, 23), '#a64012')]   # 32-unit grid


def draw():
    img = Image.new('RGBA', (N, N), (0, 0, 0, 0))
    shadow = Image.new('RGBA', (N, N), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle((OFF, OFF + 12 * S, OFF + BODY, OFF + BODY + 12 * S),
                                             radius=int(BODY * 0.225), fill=(40, 25, 10, 90))
    img.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(14 * S)))
    body = Image.new('RGBA', (N, N), (0, 0, 0, 0))
    d = ImageDraw.Draw(body)
    d.rounded_rectangle((OFF, OFF, OFF + BODY, OFF + BODY), radius=int(BODY * 0.225), fill='#f6f3ef')
    unit, pad = BODY * 0.78 / 28, BODY * 0.11           # cards span x 2..30 of the grid
    x0, y0 = OFF + pad - 2 * unit, OFF + BODY / 2 - 16 * unit
    for (a, b, c, e), colour in CARDS:
        d.rounded_rectangle((x0 + a * unit, y0 + b * unit, x0 + c * unit, y0 + e * unit), radius=3 * unit,
                            fill=colour, outline='#f6f3ef', width=int(0.6 * unit))
    img.alpha_composite(body)
    return img.resize((1024, 1024), Image.LANCZOS)


if __name__ == '__main__':
    icon = draw()
    icon.save(HERE / 'icon.png')
    icon.save(HERE / 'icon.icns')
    icon.save(HERE / 'icon.ico', sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    for n in (192, 512):
        icon.resize((n, n), Image.LANCZOS).save(HERE.parent / 'code' / 'gui' / ('icon-%d.png' % n))
