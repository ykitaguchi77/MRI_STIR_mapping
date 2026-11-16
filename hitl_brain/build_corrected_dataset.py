"""build_corrected_dataset.py — make a copy of the brain_seg_dataset with the HITL
corrections applied (the original dataset is left untouched).

  corrected  -> masks/<split>/<image> replaced by the corrected mask
  excluded   -> image and mask dropped
  not saved  -> error (unless --allow-missing: the current label is kept)

One round (--work: every item of its items.json must be saved):
  python hitl_brain/build_corrected_dataset.py --data ../MRI_TOM/brain_seg_dataset \
      --work ../MRI_TOM/brain_hitl --out ../MRI_TOM/brain_seg_dataset_hitl

All rounds (--records: corrected/ dirs, oldest first; a later dir overrides an earlier
one for the same image — the same rule as sam2_lora_brain.py load_labels; unsaved items
of a round keep whatever the earlier rounds / the dataset have):
  python hitl_brain/build_corrected_dataset.py --data ../MRI_TOM/brain_seg_dataset \
      --records ../MRI_TOM/brain_hitl/corrected ... ../MRI_TOM/brain_hitl_r8/corrected \
      --out ../MRI_TOM/brain_seg_dataset_hitl_r8
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--work")
ap.add_argument("--records", nargs="*", default=[])
ap.add_argument("--out", required=True)
ap.add_argument("--allow-missing", action="store_true")
a = ap.parse_args()
data, out = Path(a.data), Path(a.out)
if bool(a.work) == bool(a.records):
    raise SystemExit("give either --work or --records")
if out.exists():
    raise SystemExit(f"{out} exists; remove it first")

split = {p.name: sp for sp in ("train", "val") for p in (data / "images" / sp).glob("*.png")}
final, missing, per_dir = {}, [], {}          # image -> (status, mask path, records dir, saved_at)
if a.work:
    work = Path(a.work)
    items = json.loads((work / "items.json").read_text(encoding="utf-8"))["items"]
    for it in items:
        p = work / "corrected" / "records" / (Path(it["image"]).stem + ".json")
        if p.exists():
            r = json.loads(p.read_text(encoding="utf-8"))
            final[it["image"]] = (r["status"], work / "corrected" / "masks" / it["image"], str(work), r.get("saved_at", ""))
        else:
            missing.append(it["image"])
    if missing and not a.allow_missing:
        raise SystemExit(f"not saved yet: {missing}")
else:
    for rd in map(Path, a.records):
        n = 0
        for rp in sorted((rd / "records").glob("*.json")):
            r = json.loads(rp.read_text(encoding="utf-8"))
            if r["image"] not in split:
                raise SystemExit(f"{rd}: {r['image']} is not in {data}")
            final[r["image"]] = (r["status"], rd / "masks" / r["image"], str(rd), r.get("saved_at", ""))
            n += 1
        per_dir[str(rd)] = n

for st, mk, _, _ in final.values():
    if st == "corrected" and not mk.exists():
        raise SystemExit(f"mask missing: {mk}")
shutil.copytree(data / "images", out / "images")
shutil.copytree(data / "masks", out / "masks")
n = {"corrected": 0, "excluded": 0}
for name, (st, mk, _, _) in final.items():
    im, dst = out / "images" / split[name] / name, out / "masks" / split[name] / name
    if st == "excluded":
        im.unlink()
        dst.unlink()
    else:
        shutil.copyfile(mk, dst)
    n[st] += 1
used = {}
for _, _, rd, _ in final.values():
    used[rd] = used.get(rd, 0) + 1
meta = dict(source=str(data), hitl=a.work or a.records, n_items=len(final) + len(missing),
            missing_kept_sam2=missing, records_saved_per_dir=per_dir, final_label_from=used, **n)
(out / "hitl_build.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
(out / "hitl_sources.csv").write_text("image,split,status,records_dir,saved_at\n" + "".join(
    f"{k},{split[k]},{v[0]},{v[2]},{v[3]}\n" for k, v in sorted(final.items())), encoding="utf-8")
print(json.dumps(meta, indent=1, ensure_ascii=False))
