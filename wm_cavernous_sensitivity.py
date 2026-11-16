"""wm_cavernous_sensitivity.py — does including the parasellar / cavernous-sinus
region in the brain mask change the white-matter value?

Slices: held-out CV slices (runs/cv_unet_brain/cv_per_image.csv) with Dice >= 0.975
whose mask lower edge is M-shaped (temporal lobes reach >= 12% of the mask height
below the midline floor; mask height > 40% of the image) = sella / cavernous level.

For each slice, on the RAW STIR signal (DICOM, same z as the dataset PNG):
  incl  the label mask as is
  excl  the label mask minus the parasellar strip:
        |x - cx| < --half-width * W  and  y > (midline floor) - --depth * H
        (cx = mask centroid x, midline floor = lowest mask row within +-4% W of cx)
wm_reference_hybrid (wm_gmm.py) is run on both; reported: % change of the WM
value, pixels removed, and how many of them were actually used by the estimate
(the mask is eroded 3 px and MAD-trimmed first).

  python wm_cavernous_sensitivity.py --dicom ../MRI_TOM/HANDAI_STIR_Coronal \
      --data ../MRI_TOM/brain_seg_dataset --out runs/cv_unet_brain/cavernous_wm
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import sir_analysis as S
from wm_gmm import wm_reference_hybrid

ap = argparse.ArgumentParser()
ap.add_argument("--dicom", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--cv", default="runs/cv_unet_brain")
ap.add_argument("--out", default="runs/cv_unet_brain/cavernous_wm")
ap.add_argument("--half-width", type=float, default=0.12)
ap.add_argument("--depth", type=float, default=0.06)
ap.add_argument("--show", nargs="*", default=[],
                help="image stems (<patient>_<date>_<slice>) to draw and print")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
R = Path(a.data)


def paths(n):
    for s in ("train", "val"):
        p = R / "images" / s / n
        if p.exists():
            return p, R / "masks" / s / n
    raise FileNotFoundError(n)


def shape_feats(m):
    h, w = m.shape
    ys, xs = np.nonzero(m)
    H, cx = ys.max() - ys.min(), xs.mean()

    def bottom(x0, x1):
        yy = np.nonzero(m[:, max(0, int(x0)):int(x1)].any(1))[0]
        return yy.max() if len(yy) else np.nan
    mid = bottom(cx - 0.04 * w, cx + 0.04 * w)
    lat = max(bottom(cx - 0.32 * w, cx - 0.14 * w), bottom(cx + 0.14 * w, cx + 0.32 * w))
    return dict(H=H, cx=cx, mid=mid, notch=(lat - mid) / H, Hrel=H / h)


cv = pd.read_csv(Path(a.cv) / "cv_per_image.csv")
rows, vols, shows = [], {}, {}
for _, r in cv[cv.dice >= 0.975].iterrows():
    m = cv2.imread(str(paths(r.image)[1]), 0) > 127
    f = shape_feats(m)
    if not (f["notch"] > 0.12 and f["Hrel"] > 0.4):
        continue
    stem = r.image[:-4]
    series, z = stem.rsplit("_", 1)
    if series not in vols:
        vols = {series: S.load_dicom_series(a.dicom, f"{series}_STIR_Coronal")[0]}
    vol = vols[series]
    sl = vol[:, :, int(z)].astype(float)
    if sl.shape != m.shape:
        print("shape mismatch", stem, sl.shape, m.shape)
        continue
    h, w = m.shape
    yy, xx = np.mgrid[:h, :w]
    strip = (np.abs(xx - f["cx"]) < a.half_width * w) & (yy > f["mid"] - a.depth * f["H"])
    excl = m & ~strip
    ri = wm_reference_hybrid(sl, m)
    re = wm_reference_hybrid(sl, excl)
    removed = m & strip
    rows.append(dict(image=stem, dice=r.dice, wm_incl=ri["wm"], wm_excl=re["wm"],
                     pct=100 * (ri["wm"] / re["wm"] - 1),
                     removed_pct_of_mask=100 * removed.sum() / m.sum(),
                     removed_used_px=int((removed & ri["used_mask"]).sum()),
                     used_px_incl=int(ri["used_mask"].sum()),
                     fallback_incl=ri["fallback"], fallback_excl=re["fallback"],
                     cont_incl=ri["contaminated"], cont_excl=re["contaminated"],
                     dark_incl=ri["dark_pct"], dark_excl=re["dark_pct"]))
    if stem in a.show:
        shows[stem] = (sl, m, removed, ri, re)

d = pd.DataFrame(rows)
d.to_csv(out / "per_slice.csv", index=False)
print(f"{len(d)} slices")
print("WM incl vs excl (%):", d.pct.describe().round(2).to_dict())
print("|diff| > 1%:", int((d.pct.abs() > 1).sum()), " > 2%:", int((d.pct.abs() > 2).sum()))
print("removed % of mask:", d.removed_pct_of_mask.describe().round(2).to_dict())
print("removed px used by the estimate (after erosion+MAD), % of used:",
      (100 * d.removed_used_px / d.used_px_incl).describe().round(2).to_dict())
print("fallback incl/excl:", int(d.fallback_incl.sum()), int(d.fallback_excl.sum()),
      " contaminated incl/excl:", int(d.cont_incl.sum()), int(d.cont_excl.sum()))
print(d.reindex(d.pct.abs().sort_values(ascending=False).index).head(8).round(3).to_string(index=False))
print(d[d.image.isin(a.show)].round(3).to_string(index=False))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams["font.family"] = "Meiryo"
fig, ax = plt.subplots(2, 3, figsize=(15, 10))
for x, (stem, (sl, m, rem, ri, re)) in zip(ax.ravel(), shows.items()):
    v = np.clip(sl / np.percentile(sl, 99.5), 0, 1)
    rgb = np.dstack([v] * 3)
    ov = rgb.copy()
    ov[m & ~rem] = [1, 0.62, 0.04]
    ov[rem] = [1, 0.2, 0.6]
    x.imshow(0.6 * rgb + 0.4 * ov)
    ys, xs = np.nonzero(m)
    x.set_xlim(xs.mean() - 0.3 * m.shape[1], xs.mean() + 0.3 * m.shape[1])
    x.set_ylim(ys.max() + 0.1 * m.shape[0], ys.max() - 0.45 * m.shape[0])
    x.set_title(f"{stem}\n含める {ri['wm']:.0f} / 除く {re['wm']:.0f}（{100 * (ri['wm'] / re['wm'] - 1):+.2f}%）",
                fontsize=10)
    x.axis("off")
fig.suptitle("海綿静脈洞（傍鞍部）を含める vs 除く：白質値（ピンク＝除外した帯、オレンジ＝残り）", fontsize=13)
fig.tight_layout()
fig.savefig(out / "examples.png", dpi=80)
