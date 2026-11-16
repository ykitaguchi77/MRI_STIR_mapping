"""make_main_only_dataset.py — copy a brain_seg dataset keeping only the largest connected
component of every mask (the main cerebrum); islands (temporal-pole tips, specks) are removed.
Holes are not filled. The source dataset is left untouched.

  python hitl_brain/make_main_only_dataset.py --data ../MRI_TOM/brain_seg_dataset_hitl_r8 \
      --out ../MRI_TOM/brain_seg_dataset_hitl_r8_main
"""
import argparse, json, shutil
from pathlib import Path
import cv2, numpy as np
from scipy import ndimage

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
data, out = Path(a.data), Path(a.out)
if out.exists():
    raise SystemExit(f"{out} exists; remove it first")
shutil.copytree(data / "images", out / "images")
shutil.copytree(data / "masks", out / "masks")
rows = []
for p in sorted((out / "masks").glob("*/*.png")):
    m = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE) > 127
    lbl, n = ndimage.label(m)
    if n < 2:
        continue
    sz = np.bincount(lbl.ravel())[1:]
    keep = lbl == int(np.argmax(sz)) + 1
    cv2.imencode(".png", keep.astype(np.uint8) * 255)[1].tofile(str(p))
    k = (m.shape[0] / 256) ** 2
    rows.append(dict(image=p.name, split=p.parent.name, n_removed=n - 1,
                     removed_px256=float((sz.sum() - sz.max()) / k), main_px256=float(sz.max() / k)))
meta = dict(source=str(data), rule="largest connected component only, holes not filled",
            n_masks=len(list((out / "masks").glob("*/*.png"))), n_changed=len(rows),
            max_removed_over_main=max((r["removed_px256"] / r["main_px256"] for r in rows), default=0), changed=rows)
(out / "main_only_build.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
print({k: v for k, v in meta.items() if k != "changed"})
