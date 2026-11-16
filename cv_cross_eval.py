"""cv_cross_eval.py — separate the model effect from the label effect of the HITL
correction. Re-evaluates the out-of-fold predictions of two CV runs (same patient
folds) against two label sets: 2 models x 2 labels.

  python cv_cross_eval.py --runs runs/cv_unet_brain runs/cv_unet_brain_hitl \
      --labels ../MRI_TOM/brain_seg_dataset ../MRI_TOM/brain_seg_dataset_hitl \
      --names sam2 hitl --out runs/cv_cross_eval
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from cv_brain_seg import ListDS, metrics, postprocess
from unet import UNet

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs=2, required=True)
ap.add_argument("--labels", nargs=2, required=True)
ap.add_argument("--names", nargs=2, default=["sam2", "hitl"])
ap.add_argument("--out", default="runs/cv_cross_eval")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
ref = pd.read_csv(Path(a.runs[0]) / "cv_per_image.csv")
hitl_imgs = set(pd.read_csv(Path(a.runs[0]) / "cv_per_image.csv").query("dice < 0.95").image)

def find(root, name):
    for s in ("train", "val"):
        p = Path(root) / "images" / s / name
        if p.exists():
            return str(p)

rows = []
for mname, run in zip(a.names, a.runs):
    for k in sorted(ref.fold.unique()):
        ck = torch.load(Path(run) / f"fold{k}.pt", map_location=dev, weights_only=False)
        m = UNet().to(dev)
        m.load_state_dict(ck["model"])
        m.eval()
        te = ref[ref.fold == k]
        for lname, root in zip(a.names, a.labels):
            ds = ListDS([find(root, n) for n in te.image], 256, False)
            with torch.no_grad():
                for i, (n, pt) in enumerate(zip(te.image, te.patient)):
                    x, y = ds[i]
                    prob = torch.sigmoid(m(x[None].to(dev)))[0, 0].float().cpu().numpy()
                    rows.append(dict(model=mname, label=lname, fold=k, patient=pt, image=n,
                                     hitl_item=n in hitl_imgs,
                                     **metrics(postprocess(prob > 0.5), y[0].numpy() > 0.5)))
        print(mname, "fold", k, flush=True)
d = pd.DataFrame(rows)
d.to_csv(out / "per_image.csv", index=False)
mets = ["dice", "iou", "sensitivity", "precision", "hd95_px"]
for sub, dd in (("all", d), ("hitl_items", d[d.hitl_item]), ("other", d[~d.hitl_item])):
    s = dd.groupby(["model", "label"])[mets].agg(["mean", "std", "median"]).round(4)
    s.to_csv(out / f"summary_{sub}.csv")
    print(f"\n== {sub} (n={dd.image.nunique()}) ==\n{s.to_string()}")
