"""Tile rendered PDF pages into contact sheets: contact_sheet.py <dir> <cols> <pages-per-sheet>"""
import sys
from pathlib import Path
from PIL import Image
d = Path(sys.argv[1]); cols = int(sys.argv[2]); per = int(sys.argv[3])
pages = sorted(d.glob("p-*.png"))
for s in range(0, len(pages), per):
    imgs = [Image.open(p) for p in pages[s:s + per]]
    w, h = imgs[0].size
    rows = (len(imgs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w + (cols - 1) * 8, rows * h + (rows - 1) * 8), "#888")
    for k, im in enumerate(imgs):
        sheet.paste(im, ((k % cols) * (w + 8), (k // cols) * (h + 8)))
    sheet.save(d / f"sheet_{s // per + 1}.png")
    print(d / f"sheet_{s // per + 1}.png", sheet.size)
