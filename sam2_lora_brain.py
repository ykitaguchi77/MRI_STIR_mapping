"""sam2_lora_brain.py — SAM2.1 mask-decoder LoRA for the brain mask, trained only on
HITL-verified slices; used to pick the next slices for HITL (active label cleaning).

Recipe follows Eyelid_few_shot_HITL (scripts/eyelid_matting/sam2_decoder_head.py):
SAM2.1 Hiera-L (HF `facebook/sam2.1-hiera-large`), image / prompt encoders frozen,
no prompt, LoRA (r=8, alpha=16) on every nn.Linear of the mask decoder, single
mask token -> 256x256 logits; AdamW lr 1e-3 wd 1e-4, batch 8, BCE + soft Dice,
feature noise 0.05, fixed epochs (no val / best-epoch selection), last weights.
Difference: hflip augmentation flips the cached FPN features (only the original
view is cached, to halve the cache) instead of re-encoding the flipped image.

  encode  cache FPN features of every dataset slice (fp16 npz, <cache>/<stem>.npz)
  cv      patient-grouped k-fold over the verified slices: LoRA vs the U-Net CV
          (out-of-fold) on the same held-out verified labels
  rank    train on all verified slices, predict every unverified slice, rank by
          Dice vs its current label (low = likely label error) -> rank.csv, lora.pt,
          pred/<image>.png (0/255 predicted masks, used as HITL initial polygons)

Labels: <data>/masks (round-1 corrections already applied, build_corrected_dataset.py)
overridden by the masks of later --records dirs. Verified = status "corrected" in
any --records dir. Run with the MRI_TOM venv and HF_HUB_OFFLINE=1.

  python sam2_lora_brain.py encode --data ../MRI_TOM/brain_seg_dataset_hitl \
      --cache ../MRI_TOM/sam2_feat_cache
  python sam2_lora_brain.py rank --data ../MRI_TOM/brain_seg_dataset_hitl \
      --cache ../MRI_TOM/sam2_feat_cache --records ../MRI_TOM/brain_hitl/corrected \
      ../MRI_TOM/brain_hitl_r2/corrected --out runs/sam2_lora_r2
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import ndimage

MODEL_ID = "facebook/sam2.1-hiera-large"
RES = 256
SMOOTH = 2.0      # sigma (px on the 256 grid) of the probability smoothing; --smooth


# ---------------- LoRA decoder head ----------------

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: int):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.lora_a.T @ self.lora_b.T) * self.scale


def inject_lora(module, r=8, alpha=16) -> int:
    n = 0
    for name, ch in list(module.named_children()):
        if isinstance(ch, nn.Linear):
            setattr(module, name, LoRALinear(ch, r, alpha))
            n += 1
        else:
            n += inject_lora(ch, r, alpha)
    return n


class DecoderHead(nn.Module):
    """mode "lora": LoRA (rank r) on every decoder Linear; "full": the whole mask decoder
    (~4.2M params) is trained (Eyelid recipe: lr 1e-4 for full, 1e-3 for LoRA)."""

    def __init__(self, r=8, mode="lora"):
        super().__init__()
        from transformers import Sam2Model
        self.sam = Sam2Model.from_pretrained(MODEL_ID)
        self.sam.vision_encoder = None
        for p in self.sam.parameters():
            p.requires_grad_(False)
        self.sam.mask_decoder.dynamic_multimask_via_stability = False
        if mode == "full":
            for p in self.sam.mask_decoder.parameters():
                p.requires_grad_(True)
            self.n_lora = 0
        else:
            self.n_lora = inject_lora(self.sam.mask_decoder, r, 2 * r)

    def forward(self, levels):
        return self.sam(image_embeddings=list(levels), multimask_output=False).pred_masks[:, 0]

    def trainable_state(self):
        return {k: v.detach().cpu().clone() for k, v in self.named_parameters() if v.requires_grad}


# ---------------- data ----------------

def pid(name):
    return name.split("_")[0]


def dataset_images(data: Path, exclude: set[str]):
    out = {}
    for sp in ("train", "val"):
        for p in sorted((data / "images" / sp).glob("*.png")):
            if pid(p.name) not in exclude:
                out[p.name] = sp
    return out


SAVED_AT = {}   # verified image -> saved_at of its latest correction (filled by load_labels)


def load_labels(data: Path, images: dict, records: list[Path]):
    """name -> (mask path, verified?). Later records dirs override earlier ones."""
    lab = {n: (data / "masks" / sp / n, False) for n, sp in images.items()}
    for rd in records:
        for rp in sorted((rd / "records").glob("*.json")):
            r = json.loads(rp.read_text(encoding="utf-8"))
            if r["image"] not in lab:
                continue
            if r["status"] == "corrected":
                lab[r["image"]] = (rd / "masks" / r["image"], True)
                SAVED_AT[r["image"]] = r.get("saved_at", "")
            elif r["status"] == "excluded":
                lab.pop(r["image"])
    return lab


def read_mask(p):
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 127


def load_feat(cache: Path, name: str):
    d = np.load(cache / (Path(name).stem + ".npz"))
    return [torch.from_numpy(d[f"f{i}"]) for i in range(3)]       # fp16 (C,h,w)


def target256(mask):
    return torch.from_numpy(cv2.resize(mask.astype(np.float32), (RES, RES),
                                       interpolation=cv2.INTER_AREA))[None]


# ---------------- train / predict ----------------

def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def train(names, labels, cache, a, dev):
    seed_all(a.seed)
    model = DecoderHead(a.lora_r, a.mode).to(dev)
    xs = [[t.to(dev) for t in load_feat(cache, n)] for n in names]
    ys = torch.stack([target256(read_mask(labels[n][0])) for n in names]).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(a.seed)
    N = len(names)
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(N, generator=gen).tolist()
        tot = 0.0
        for i in range(0, N, a.batch):
            idx = perm[i:i + a.batch]
            flip = torch.rand(len(idx), generator=gen) < 0.5
            lv = [torch.stack([xs[j][k] for j in idx]).float() for k in range(3)]
            y = ys[idx]
            fl = flip.to(dev)
            lv = [torch.where(fl[:, None, None, None], t.flip(-1), t) for t in lv]
            y = torch.where(fl[:, None, None, None], y.flip(-1), y)
            lv = [t + a.noise * torch.randn_like(t) for t in lv]
            lo = model(lv)
            p = torch.sigmoid(lo)
            dice = 1 - (2 * (p * y).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
            loss = bce(lo, y) + dice.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"    epoch {ep + 1}/{a.epochs} loss {tot / N:.4f}", flush=True)
    return model


def postprocess(m, min_frac=0.02):
    """Keep every component >= min_frac of the total area (islands allowed), fill holes."""
    lbl, n = ndimage.label(m)
    if n > 1:
        sz = ndimage.sum(np.ones_like(lbl), lbl, range(1, n + 1))
        m = np.isin(lbl, 1 + np.nonzero(sz >= min_frac * sz.sum())[0])
    return ndimage.binary_fill_holes(m)


@torch.no_grad()
def predict_prob(model, cache, name, hw, dev, smooth=None):
    """Probability at the slice's size. The decoder's 256x256 logits give jagged
    edges (user feedback 2026-11-09, boundary/smoothed-perimeter 1.11 vs 1.03 for
    U-Net), so the probability is Gaussian-smoothed on the 256 grid (sigma `smooth`)
    and upsampled bicubically."""
    model.eval()
    lv = [t[None].to(dev).float() for t in load_feat(cache, name)]
    prob = torch.sigmoid(model(lv))[0, 0].float().cpu().numpy()
    smooth = SMOOTH if smooth is None else smooth
    if smooth > 0:
        prob = cv2.GaussianBlur(prob, (0, 0), smooth)
    return np.clip(cv2.resize(prob, (hw[1], hw[0]), interpolation=cv2.INTER_CUBIC), 0, 1)


def predict(model, cache, name, hw, dev):
    return postprocess(predict_prob(model, cache, name, hw, dev) > 0.5)


def hd95(a, b):
    if not a.any() or not b.any():
        return np.nan
    ea, eb = a ^ ndimage.binary_erosion(a), b ^ ndimage.binary_erosion(b)
    da, db = ndimage.distance_transform_edt(~b), ndimage.distance_transform_edt(~a)
    return float(np.percentile(np.concatenate([da[ea], db[eb]]), 95))


def mets(p, g):
    tp, s = (p & g).sum(), p.sum() + g.sum()
    return dict(dice=float(2 * tp / s) if s else 1.0, hd95_px=hd95(p, g))


# ---------------- commands ----------------

def cmd_encode(a, images):
    from transformers import Sam2Model, Sam2Processor
    dev = "cuda"
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    proc = Sam2Processor.from_pretrained(MODEL_ID)
    m = Sam2Model.from_pretrained(MODEL_ID).to(dev).eval()
    t0, n = time.time(), 0
    for name, sp in images.items():
        out = cache / (Path(name).stem + ".npz")
        if out.exists():
            continue
        im = cv2.imread(str(Path(a.data) / "images" / sp / name), cv2.IMREAD_GRAYSCALE)
        x = proc(images=np.dstack([im] * 3), return_tensors="pt").to(dev)
        with torch.no_grad():
            e = m.get_image_embeddings(x["pixel_values"])
        np.savez(out, **{f"f{i}": t[0].half().cpu().numpy() for i, t in enumerate(e)})
        n += 1
        if n % 100 == 0:
            print(f"  {n} encoded ({time.time() - t0:.0f}s)", flush=True)
    print(f"encoded {n} new slices -> {cache}")


def cmd_cv(a, images, labels, dev):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ver = sorted(n for n, (_, v) in labels.items() if v)
    pts = sorted({pid(n) for n in ver}, key=int)
    perm = np.random.RandomState(a.split_seed).permutation(len(pts))
    fold_of = {pts[j]: k % a.folds for k, j in enumerate(perm)}
    # U-Net out-of-fold predictions of the HITL CV, re-scored on the same (latest) labels
    from unet import UNet
    from cv_brain_seg import postprocess as unet_post
    ucv = pd.read_csv(Path(a.unet_cv) / "cv_per_image.csv").set_index("image")
    unets = {}
    rows = []
    for k in range(a.folds):
        tr = [n for n in ver if fold_of[pid(n)] != k]
        te = [n for n in ver if fold_of[pid(n)] == k]
        print(f"fold {k}: train {len(tr)} / test {len(te)} verified slices", flush=True)
        model = train(tr, labels, Path(a.cache), a, dev)
        for n in te:
            g = read_mask(labels[n][0])
            p = predict(model, Path(a.cache), n, g.shape, dev)
            r = dict(fold=k, image=n, patient=pid(n), **{f"lora_{m}": v for m, v in mets(p, g).items()})
            if n in ucv.index:
                uf = int(ucv.loc[n, "fold"])
                if uf not in unets:
                    ck = torch.load(Path(a.unet_cv) / f"fold{uf}.pt", map_location=dev, weights_only=False)
                    unets[uf] = UNet().to(dev).eval()
                    unets[uf].load_state_dict(ck["model"])
                im = cv2.imread(str(Path(a.data) / "images" / images[n] / n), cv2.IMREAD_GRAYSCALE)
                x = torch.from_numpy(cv2.resize(im, (256, 256)).astype(np.float32) / 255)[None, None]
                with torch.no_grad():
                    pr = torch.sigmoid(unets[uf](x.to(dev)))[0, 0].cpu().numpy()
                pu = unet_post(cv2.resize((pr > 0.5).astype(np.uint8), g.shape[::-1],
                                          interpolation=cv2.INTER_NEAREST) > 0)
                r.update({f"unet_{m}": v for m, v in mets(pu, g).items()})
            rows.append(r)
        del model
        torch.cuda.empty_cache()
    d = pd.DataFrame(rows)
    d.to_csv(out / "cv_verified.csv", index=False)
    cfg = dict(vars(a), n_verified=len(ver), n_patients=len(pts))
    (out / "cv_config.json").write_text(json.dumps(cfg, indent=1))
    print(d[[c for c in d.columns if c.startswith(("lora_", "unet_"))]].describe().round(4).to_string())


def cmd_rank(a, images, labels, dev):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ver = sorted(n for n, (_, v) in labels.items() if v)
    todo = [n for n, (_, v) in labels.items() if not v]
    if a.audit_latest:   # re-check old corrections: train on the newest N, rank the older verified ones
        by_time = sorted(ver, key=lambda n: SAVED_AT[n])
        ver, todo = sorted(by_time[-a.audit_latest:]), by_time[:-a.audit_latest]
        print(f"audit: train on newest {len(ver)} (from {SAVED_AT[by_time[-a.audit_latest]]}), "
              f"rank {len(todo)} older corrections", flush=True)
    shapes = {n: read_mask(labels[n][0]).shape for n in todo}
    probs = {n: 0.0 for n in todo}
    seeds = a.ensemble_seeds or [a.seed]
    if a.audit_latest and a.audit_crossfit:
        # The newest-only model never saw the anterior (orbit-level) slices and labelled the
        # orbits as brain (user, 2026-11-11). Cross-fit instead: for each patient fold of the
        # older corrections, train on the new-rule slices (x new_weight) + the other folds of
        # the older ones, predict the held-out fold.
        pts = sorted({pid(n) for n in todo})
        rng = np.random.default_rng(a.split_seed)
        fold_of = {p_: i % a.audit_crossfit for i, p_ in enumerate(rng.permutation(pts))}
        for s in seeds:
            a.seed = s
            for k in range(a.audit_crossfit):
                held = [n for n in todo if fold_of[pid(n)] == k]
                tr = ver * a.new_weight + [n for n in todo if fold_of[pid(n)] != k]
                print(f"crossfit fold {k}: train {len(tr)} ({len(ver)} new x{a.new_weight}), "
                      f"predict {len(held)}, seed {s}", flush=True)
                model = train(tr, labels, Path(a.cache), a, dev)
                for n in held:
                    probs[n] = probs[n] + predict_prob(model, Path(a.cache), n, shapes[n], dev) / len(seeds)
                del model
                torch.cuda.empty_cache()
        a.crossfit_seeds, seeds = seeds, []
    for s in seeds:            # several seeds averaged: single runs are not reproducible on GPU
        a.seed = s
        if a.from_run:      # reuse the models of an earlier rank/audit run (no training)
            ck = torch.load(Path(a.from_run) / f"lora_seed{s}.pt", map_location="cpu", weights_only=False)
            print(f"load {a.from_run}/lora_seed{s}.pt (trained on {len(ck['trained_on'])})", flush=True)
            model = DecoderHead(ck["lora_r"], ck["args"].get("mode", "lora")).to(dev)
            missing = set(ck["lora"]) - set(dict(model.named_parameters()))
            assert not missing, missing
            model.load_state_dict(ck["lora"], strict=False)
            ver = ck["trained_on"]
        else:
            tr = ver
            if a.new_since:   # labelling-rule change: corrections saved after this count new_weight times
                tr = ver + [n for n in ver if SAVED_AT[n] >= a.new_since] * (a.new_weight - 1)
            print(f"train on {len(ver)} verified slices ({len(tr)} with weighting), seed {s}", flush=True)
            model = train(tr, labels, Path(a.cache), a, dev)
            torch.save({"lora": model.trainable_state(), "model_id": MODEL_ID, "lora_r": a.lora_r,
                        "trained_on": ver, "args": vars(a)}, out / f"lora_seed{s}.pt")
        for n in todo:
            probs[n] = probs[n] + predict_prob(model, Path(a.cache), n, shapes[n], dev) / len(seeds)
        del model
        torch.cuda.empty_cache()
    a.seed = seeds
    rows = []
    (out / "pred").mkdir(exist_ok=True)
    (out / "prob").mkdir(exist_ok=True)
    for n in todo:
        g = read_mask(labels[n][0])
        p = postprocess(probs[n] > 0.5)
        cv2.imwrite(str(out / "prob" / n), np.round(probs[n] * 255).astype(np.uint8))
        cv2.imwrite(str(out / "pred" / n), p.astype(np.uint8) * 255)
        rows.append(dict(image=n, split=images[n], patient=pid(n), label=str(labels[n][0]),
                         saved_at=SAVED_AT.get(n, ""), **mets(p, g),
                         area_label=int(g.sum()), area_pred=int(p.sum())))
    d = pd.DataFrame(rows).sort_values("dice")
    d.to_csv(out / "rank.csv", index=False)
    (out / "rank_config.json").write_text(json.dumps(dict(vars(a), n_verified=len(ver),
                                                          n_ranked=len(d)), indent=1))
    for t in (0.9, 0.95, 0.97, 0.98):
        print(f"  Dice < {t}: {(d.dice < t).sum()} / {len(d)}")
    print(d.head(15).round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["encode", "cv", "rank"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--records", nargs="*", default=[], help="HITL corrected/ dirs, oldest first")
    ap.add_argument("--exclude-ids", default="../MRI_TOM/ted_exclude_patient_ids.txt")
    ap.add_argument("--unet-cv", default="runs/cv_unet_brain_hitl")
    ap.add_argument("--out", default="runs/sam2_lora")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, help="default 1e-3 (lora) / 1e-4 (full)")
    ap.add_argument("--mode", choices=["lora", "full"], default="lora")
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ensemble-seeds", type=int, nargs="*", help="rank: average the probability of several seeds")
    ap.add_argument("--audit-latest", type=int, help="rank: train on the N most recently corrected "
                    "slices and rank the OLDER corrected slices (labeling-rule drift)")
    ap.add_argument("--audit-crossfit", type=int, help="with --audit-latest: K patient folds of the older "
                    "slices; train on new (x --new-weight) + other folds, predict the held-out fold")
    ap.add_argument("--new-weight", type=int, default=2)
    ap.add_argument("--new-since", help="rank: ISO time; corrections saved at/after it are repeated --new-weight times")
    ap.add_argument("--from-run", help="rank: load lora_seed{s}.pt from this run instead of training "
                    "(ranks the unverified slices)")
    ap.add_argument("--smooth", type=float, default=SMOOTH, help="sigma on the 256 grid; 0 = off")
    a = ap.parse_args()
    globals()["SMOOTH"] = a.smooth
    if a.lr is None:
        a.lr = 1e-4 if a.mode == "full" else 1e-3
    exclude = {l.strip() for l in open(a.exclude_ids) if l.strip() and not l.startswith("#")}
    images = dataset_images(Path(a.data), exclude)
    if a.cmd == "encode":
        return cmd_encode(a, images)
    labels = load_labels(Path(a.data), images, [Path(r) for r in a.records])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    (cmd_cv if a.cmd == "cv" else cmd_rank)(a, images, labels, dev)


if __name__ == "__main__":
    main()
