"""prepare_items.py — build the HITL work list for correcting SAM2 brain labels.

Selects the held-out slices of the 5-fold CV (runs/cv_unet_brain/cv_per_image.csv)
whose Dice vs the SAM2 label is below --max-dice, and precomputes for each:
  initial    U-Net prediction of the fold that did NOT train on this slice
             (out-of-fold), as polygons; holes are filled. Only the LARGEST
             polygon is kept (user decision 2026-11-07: small islands are deleted),
             except slices listed in --keep-all (e.g. both hemispheres separated
             on a frontal-pole slice).
  reference  the current SAM2 label as polygons (same largest-only rule).
Writes <out>/items.json; the webapp (server.py) serves it. Run with the MRI_TOM venv.

  python hitl_brain/prepare_items.py --data ../MRI_TOM/brain_seg_dataset \
      --cv runs/cv_unet_brain --out ../MRI_TOM/brain_hitl --max-dice 0.95
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unet import UNet  # noqa: E402


def mask_to_polygons(mask: np.ndarray, min_area: float, spacing: float = 3.0,
                     max_points: int = 160) -> list[list[list[float]]]:
    """External contours (area >= min_area) -> evenly spaced polygons, largest first.
    `spacing` is in pixels of the mask grid (slices are 256-512 px, so a few px)."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts = sorted([c for c in cnts if cv2.contourArea(c) >= min_area], key=cv2.contourArea,
                  reverse=True)
    out = []
    for c in cnts:
        pts = c.reshape(-1, 2).astype(float)
        closed = np.vstack([pts, pts[:1]])
        seg = np.sqrt((np.diff(closed, axis=0) ** 2).sum(1))
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        n = int(np.clip(round(cum[-1] / spacing), 12, max_points))
        t = np.linspace(0.0, cum[-1], n, endpoint=False)
        i = np.clip(np.searchsorted(cum, t, side="right") - 1, 0, len(seg) - 1)
        f = (t - cum[i]) / np.where(seg[i] > 0, seg[i], 1.0)
        p = closed[i] * (1 - f)[:, None] + closed[i + 1] * f[:, None]
        out.append((p + 0.5).round(2).tolist())     # pixel centres -> image coords
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cv", default="runs/cv_unet_brain")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-dice", type=float, default=0.95)
    ap.add_argument("--min-area", type=float, default=30.0, help="px on the 256 grid")
    ap.add_argument("--keep-all", nargs="*", default=[],
                    help="slices whose islands are all kept (not only the largest)")
    ap.add_argument("--ref-keep-all-from",
                    help="records dir of a previous HITL round: for those slices keep every polygon "
                         "of the reference (islands were drawn on purpose); others: largest only")
    ap.add_argument("--lora-run", help="sam2_lora_brain.py rank output (rank.csv + pred/): select by "
                    "its Dice and use its predictions as the initial polygons instead of the U-Net CV")
    ap.add_argument("--rank-csv", default="rank.csv", help="file name inside --lora-run")
    ap.add_argument("--min-blob", type=float, help="select by the largest disagreement blob (px, 256 grid; "
                    "rank_blob.csv) instead of --max-dice, largest first")
    ap.add_argument("--max-items", type=int, help="keep only the N lowest-Dice slices")
    a = ap.parse_args()
    prev = ({p.stem + ".png" for p in Path(a.ref_keep_all_from).glob("*.json")}
            if a.ref_keep_all_from else set())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    if a.lora_run:
        d = pd.read_csv(Path(a.lora_run) / a.rank_csv).assign(fold=-1)
    else:
        d = pd.read_csv(Path(a.cv) / "cv_per_image.csv")
    if a.min_blob is not None:
        sel = d[d.blob >= a.min_blob].sort_values("blob", ascending=False).reset_index(drop=True)
    else:
        sel = d[d.dice < a.max_dice].sort_values("dice").reset_index(drop=True)
    if a.max_items:
        sel = sel.head(a.max_items)
    models = {}
    items = []
    for _, r in sel.iterrows():
        split = next(s for s in ("train", "val") if (Path(a.data) / "images" / s / r.image).exists())
        ip = Path(a.data) / "images" / split / r.image
        mp = Path(a.data) / "masks" / split / r.image
        audit = "label" in r and isinstance(r.label, str) and "corrected" in r.label
        if audit:              # --audit-latest rank: reference = the earlier HITL correction
            mp = Path(r.label)
        img = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
        lab = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 127
        h, w = img.shape
        if a.lora_run:
            pred = cv2.imread(str(Path(a.lora_run) / "pred" / r.image), cv2.IMREAD_GRAYSCALE) > 127
            n_keep = None          # LoRA predictions may contain islands (temporal lobes)
        elif r.fold not in models:
            ck = torch.load(Path(a.cv) / f"fold{r.fold}.pt", map_location=dev, weights_only=False)
            m = UNet().to(dev)
            m.load_state_dict(ck["model"])
            m.eval()
            models[r.fold] = m
        if not a.lora_run:
            x = cv2.resize(img, (256, 256), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
            with torch.no_grad():
                prob = torch.sigmoid(models[r.fold](torch.from_numpy(x)[None, None].to(dev)))[0, 0]
            pred = cv2.resize((prob.cpu().numpy() > 0.5).astype(np.uint8), (w, h),
                              interpolation=cv2.INTER_NEAREST) > 0
            pred = ndimage.binary_fill_holes(pred)
            n_keep = None if r.image in a.keep_all else 1
        min_area = a.min_area * (h * w) / (256 * 256)
        items.append(dict(
            idx=len(items), image=r.image, split=split, fold=int(r.fold), patient=str(r.patient),
            width=w, height=h, cv_dice=round(float(r.dice), 4),
            initial={"brain": mask_to_polygons(pred, min_area)[:n_keep]},
            reference={"brain": mask_to_polygons(lab, min_area)[:None if (audit or r.image in prev) else 1]}))
        print(f"{len(items):3d} {r.image} dice {r.dice:.3f} "
              f"-> {len(items[-1]['initial']['brain'])} polygon(s)", flush=True)
    meta = dict(source_cv=str(a.lora_run or a.cv), data=str(a.data), max_dice=a.max_dice,
                n_items=len(items), initial="out-of-fold U-Net (cv_brain_seg.py), all components",
                reference="label in --data (SAM2, or the round-1 HITL correction)")
    (out / "items.json").write_text(json.dumps(dict(meta=meta, items=items)), encoding="utf-8")
    print(f"wrote {out / 'items.json'} ({len(items)} items)")


if __name__ == "__main__":
    main()
