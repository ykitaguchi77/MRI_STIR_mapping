"""cv_brain_seg.py — patient-level k-fold cross-validation of the brain segmenter
(for reporting). Pools images/{train,val} of the SAM2-distilled dataset, drops
the excluded (TED validation) patients, splits PATIENTS into k folds with a fixed
seed, trains on k-1 folds and evaluates on the held-out fold.

No early stopping and no model selection on the held-out fold: every fold trains
for a fixed number of epochs (cosine LR to 0) and the final weights are evaluated,
so the held-out fold is never seen during training or selection.

Metrics per held-out image (prediction post-processed exactly as in production:
threshold 0.5, largest connected component, hole filling): Dice, IoU,
sensitivity, precision, HD95 (pixels, 256 x 256 grid). Reported as mean +- SD over
images, per fold and pooled, plus the mean of per-patient means.

Seeds (all recorded in cv_config.json):
  --split-seed  patient permutation for the folds
  --seed        torch / numpy / python RNG for training (same for every fold),
                cuDNN deterministic mode on.

  python cv_brain_seg.py --data ../MRI_TOM/brain_seg_dataset --arch unet \
      --exclude-ids ../MRI_TOM/ted_exclude_patient_ids.txt --out runs/cv_unet_brain
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import ndimage
from torch.utils.data import DataLoader

from train_lwbna_brain import ARCHS, BrainSegDS, dice_loss


class ListDS(BrainSegDS):
    """BrainSegDS over an explicit list of image paths (mask = masks/<split>/<name>)."""

    def __init__(self, paths, imgsz=256, augment=False):
        self.imgs, self.imgsz, self.augment = list(paths), imgsz, augment

    def __getitem__(self, i):
        ip = Path(self.imgs[i])
        self.root, self.split = ip.parents[2], ip.parent.name
        return super().__getitem__(i)


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class WorkerSeed:
    """Picklable worker_init_fn (Windows spawns workers): numpy seed per worker."""

    def __init__(self, base):
        self.base = base

    def __call__(self, w):
        np.random.seed(self.base * 100 + w)
        random.seed(self.base * 100 + w)


def postprocess(m):
    """Same as production (lwbna_brain.brain_mask): largest component + hole fill."""
    lbl, n = ndimage.label(m)
    if n > 1:
        m = lbl == int(np.argmax(ndimage.sum(np.ones_like(lbl), lbl, range(1, n + 1)))) + 1
    return ndimage.binary_fill_holes(m)


def hd95(a, b):
    if not a.any() or not b.any():
        return np.nan
    ea, eb = a ^ ndimage.binary_erosion(a), b ^ ndimage.binary_erosion(b)
    da, db = ndimage.distance_transform_edt(~b), ndimage.distance_transform_edt(~a)
    return float(np.percentile(np.concatenate([da[ea], db[eb]]), 95))


def metrics(p, g):
    tp, fp, fn = (p & g).sum(), (p & ~g).sum(), (~p & g).sum()
    return dict(dice=2 * tp / max(2 * tp + fp + fn, 1), iou=tp / max(tp + fp + fn, 1),
                sensitivity=tp / max(tp + fn, 1), precision=tp / max(tp + fp, 1),
                hd95_px=hd95(p, g))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", choices=sorted(ARCHS), default="unet")
    ap.add_argument("--exclude-ids")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--imgsz", type=int, default=256)
    ap.add_argument("--only-fold", type=int, help="run one fold (0-based) only")
    ap.add_argument("--out", default="runs/cv_unet_brain")
    ap.add_argument("--clean-records", nargs="*", default=[],
                    help="HITL records dirs; slices saved as 'corrected' there = verified labels")
    ap.add_argument("--clean-weight", type=float, default=1.0,
                    help="sampling weight of verified slices from --clean-from-epoch on")
    ap.add_argument("--clean-from-epoch", type=int, default=0,
                    help="first epoch (1-based) of the oversampling phase; 0 = never")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    exclude = set()
    if a.exclude_ids:
        exclude = {l.strip() for l in open(a.exclude_ids) if l.strip() and not l.startswith("#")}

    def pid(p):
        return Path(p).name.split("_")[0]

    paths = sorted(p for sp in ("train", "val") for p in glob.glob(f"{a.data}/images/{sp}/*.png")
                   if pid(p) not in exclude)
    patients = sorted({pid(p) for p in paths}, key=int)
    perm = np.random.RandomState(a.split_seed).permutation(len(patients))
    fold_of = {patients[j]: k % a.folds for k, j in enumerate(perm)}
    cfg = dict(vars(a), n_images=len(paths), n_patients=len(patients), n_excluded_ids=len(exclude),
               torch=torch.__version__, cuda=torch.version.cuda,
               device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
               n_params=sum(p.numel() for p in ARCHS[a.arch]().parameters()),
               folds_patients={k: sorted([p for p, f in fold_of.items() if f == k], key=int)
                               for k in range(a.folds)},
               augmentation="hflip p=0.5; brightness x U(0.85,1.15) + U(-0.05,0.05) p=0.5",
               training="AdamW wd 1e-4, cosine LR to 0, AMP, loss BCE + soft Dice, "
                        "no early stopping, final-epoch weights evaluated",
               postprocess="threshold 0.5, largest connected component, binary hole fill")
    (out / "cv_config.json").write_text(json.dumps(cfg, indent=1))
    print(f"{len(paths)} images / {len(patients)} patients, {len(exclude)} IDs excluded, "
          f"device {dev}", flush=True)

    clean = set()
    for rd in a.clean_records:
        for rp in Path(rd).glob("*.json"):
            r = json.loads(rp.read_text(encoding="utf-8"))
            if r["status"] == "corrected":
                clean.add(r["image"])
    print(f"{len(clean)} verified (HITL-corrected) slices", flush=True)

    rows = []
    for k in range(a.folds):
        if a.only_fold is not None and k != a.only_fold:
            continue
        tr = [p for p in paths if fold_of[pid(p)] != k]
        te = [p for p in paths if fold_of[pid(p)] == k]
        print(f"fold {k}: train {len(tr)} imgs, test {len(te)} imgs / "
              f"{len({pid(p) for p in te})} pts", flush=True)
        seed_all(a.seed)
        g = torch.Generator()
        g.manual_seed(a.seed)
        tl = DataLoader(ListDS(tr, a.imgsz, True), batch_size=a.batch, shuffle=True,
                        drop_last=True, num_workers=4, generator=g,
                        worker_init_fn=WorkerSeed(a.seed), persistent_workers=True)
        tl_clean = None
        if a.clean_from_epoch and a.clean_weight != 1.0:
            w = torch.tensor([a.clean_weight if Path(p).name in clean else 1.0 for p in tr])
            g2 = torch.Generator()
            g2.manual_seed(a.seed + 1)
            tl_clean = DataLoader(ListDS(tr, a.imgsz, True), batch_size=a.batch, drop_last=True,
                                  num_workers=4, worker_init_fn=WorkerSeed(a.seed + 1),
                                  sampler=torch.utils.data.WeightedRandomSampler(
                                      w, len(tr), replacement=True, generator=g2))
            nc = sum(Path(p).name in clean for p in tr)
            print(f"  fold {k}: {nc} verified train slices, weight {a.clean_weight} "
                  f"from epoch {a.clean_from_epoch} (expected share "
                  f"{nc * a.clean_weight / float(w.sum()):.1%})", flush=True)
        model = ARCHS[a.arch](in_channels=1, num_classes=1).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
        scaler, bce, t0 = torch.amp.GradScaler(dev), nn.BCEWithLogitsLoss(), time.time()
        for ep in range(1, a.epochs + 1):
            model.train()
            tot = 0.0
            loader = tl_clean if tl_clean is not None and ep >= a.clean_from_epoch else tl
            for x, y in loader:
                x, y = x.to(dev), y.to(dev)
                opt.zero_grad()
                with torch.amp.autocast(dev):
                    lo = model(x)
                    loss = bce(lo, y) + dice_loss(lo, y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                tot += loss.item()
            sched.step()
            if ep % 10 == 0 or ep == 1:
                print(f"  fold {k} epoch {ep}/{a.epochs} loss {tot / len(loader):.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        torch.save({"model": model.state_dict(), "arch": a.arch, "in_channels": 1,
                    "num_classes": 1, "fold": k, "seed": a.seed, "split_seed": a.split_seed,
                    "epochs": a.epochs}, out / f"fold{k}.pt")
        model.eval()
        ds = ListDS(te, a.imgsz, False)
        with torch.no_grad():
            for i, p in enumerate(te):
                x, y = ds[i]
                prob = torch.sigmoid(model(x[None].to(dev)))[0, 0].float().cpu().numpy()
                m, gt = postprocess(prob > 0.5), y[0].numpy() > 0.5
                rows.append(dict(fold=k, patient=pid(p), image=Path(p).name,
                                 verified=Path(p).name in clean, **metrics(m, gt)))
        f = pd.DataFrame([r for r in rows if r["fold"] == k])
        print(f"fold {k}: Dice {f.dice.mean():.4f} +- {f.dice.std():.4f}  IoU {f.iou.mean():.4f}  "
              f"HD95 {f.hd95_px.mean():.2f}px", flush=True)
        pd.DataFrame(rows).to_csv(out / "cv_per_image.csv", index=False)

    d = pd.DataFrame(rows)
    mets = ["dice", "iou", "sensitivity", "precision", "hd95_px"]
    d.groupby("fold")[mets].agg(["mean", "std"]).to_csv(out / "cv_per_fold.csv")
    summ = pd.DataFrame({m: {"pooled_mean": d[m].mean(), "pooled_sd": d[m].std(),
                             "median": d[m].median(),
                             "fold_mean_of_means": d.groupby("fold")[m].mean().mean(),
                             "fold_sd_of_means": d.groupby("fold")[m].mean().std(),
                             "patient_mean": d.groupby("patient")[m].mean().mean(),
                             "patient_sd": d.groupby("patient")[m].mean().std()}
                         for m in mets}).T
    summ.to_csv(out / "cv_summary.csv")
    print(summ.round(4).to_string())


if __name__ == "__main__":
    main()
