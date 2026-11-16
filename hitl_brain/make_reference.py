"""make_reference.py — reference figure (full slice + zoom) of high-Dice brain masks
for the HITL annotators. Slice names are <series>_<z> without .png.

  python hitl_brain/make_reference.py --data ../MRI_TOM/brain_seg_dataset \
      --cv runs/cv_unet_brain --out ../MRI_TOM/brain_hitl/reference_cavernous.png \
      --title "..." --zoom sella <patient>_<date>_<slice> ...
--zoom sella: crop around the lower midline of the mask (sella / cavernous sinus).
--zoom none : full slice only.
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.family"] = "Meiryo"
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--cv", default="runs/cv_unet_brain")
ap.add_argument("--out", required=True)
ap.add_argument("--title", default="")
ap.add_argument("--zoom", choices=["sella", "none"], default="sella")
ap.add_argument("slices", nargs="+")
a = ap.parse_args()
R = Path(a.data)
dice = pd.read_csv(Path(a.cv) / "cv_per_image.csv").set_index("image").dice


def ip(n):
    for s in ("train", "val"):
        p = R / "images" / s / n
        if p.exists():
            return p, R / "masks" / s / n
    raise FileNotFoundError(n)


def contour(ax, msk, off=(0, 0)):
    for k in cv2.findContours(msk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        p = np.vstack([k[:, 0], k[:1, 0]]) - off
        ax.plot(p[:, 0], p[:, 1], color="#ff9f0a", lw=1.3)


n = len(a.slices)
cols = 4
rows = int(np.ceil(2 * n / cols))
fig, ax = plt.subplots(rows, cols, figsize=(4 * cols, 4.2 * rows + 1.2),
                       gridspec_kw=dict(hspace=0.12, wspace=0.04))
for k, s in enumerate(a.slices):
    i, m = ip(s + ".png")
    img = cv2.imread(str(i), 0)
    msk = cv2.imread(str(m), 0) > 127
    h, w = img.shape
    a0, a1 = ax.ravel()[2 * k], ax.ravel()[2 * k + 1]
    rgb = np.dstack([img] * 3) / 255.0
    ov = rgb.copy()
    ov[msk] = [1, 0.62, 0.04]
    a0.imshow(0.7 * rgb + 0.3 * ov)
    contour(a0, msk)
    a0.set_title(f"{s}（CV Dice {dice[s + '.png']:.3f}）", fontsize=11)
    ys, xs = np.nonzero(msk)
    cx, yb = int(xs.mean()), ys.max()
    x0, x1 = max(0, cx - int(0.22 * w)), min(w, cx + int(0.22 * w))
    y0, y1 = max(0, yb - int(0.28 * h)), min(h, yb + int(0.1 * h))
    a0.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#64d2ff", lw=1, ls="--"))
    a1.imshow(img[y0:y1, x0:x1], cmap="gray")
    contour(a1, msk, (x0, y0))
    a1.set_xlim(-0.5, x1 - x0 - 0.5)
    a1.set_ylim(y1 - y0 - 0.5, -0.5)
    a1.set_title("拡大（水色の枠）", fontsize=11)
    for x in (a0, a1):
        x.axis("off")
for x in ax.ravel()[2 * n:]:
    x.axis("off")
fig.suptitle(a.title, fontsize=14, y=0.995)
fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=1 - 1.3 / (4.2 * rows + 1.2))
fig.savefig(a.out, dpi=90)
print(a.out)
