"""Draws the app's icon (tubetracker/app/icon.svg) as packaging/icon.icns and packaging/icon.ico."""
import subprocess
import tempfile
from pathlib import Path

import wx
import wx.svg
from PIL import Image

HERE = Path(__file__).resolve().parent
app = wx.App(False)
svg = wx.svg.SVGimage.CreateFromFile(str(HERE.parent / "tubetracker" / "app" / "icon.svg"))


def png(size: int, margin: float = 0.0) -> Image.Image:
    inner = int(round(size * (1 - 2 * margin)))
    bmp = svg.ConvertToBitmap(width=inner, height=inner)
    im = bmp.ConvertToImage()
    rgb = Image.frombytes("RGB", (inner, inner), bytes(im.GetData()))
    rgb.putalpha(Image.frombytes("L", (inner, inner), bytes(im.GetAlpha())) if im.HasAlpha() else 255)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(rgb, ((size - inner) // 2,) * 2)
    return out


with tempfile.TemporaryDirectory() as tmp:
    iconset = Path(tmp) / "icon.iconset"
    iconset.mkdir()
    for s in (16, 32, 128, 256, 512):
        png(s, 0.09).save(iconset / f"icon_{s}x{s}.png")  # a Mac icon leaves a margin round its tile
        png(2 * s, 0.09).save(iconset / f"icon_{s}x{s}@2x.png")
    subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(HERE / "icon.icns")], check=True)
png(256).save(HERE / "icon.ico", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
