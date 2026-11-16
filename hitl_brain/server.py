"""server.py — HITL correction webapp for the SAM2 brain labels.

Frontend (Konva canvas + polygon tools) is reused from Eyelid_HITL_experiment
(scripts/webapp/static: canvas.js, tools.js, metrics.js, style.css); the backend
here is a minimal single-user FastAPI app without blinding/sessions/scoring.

Work list: <work>/items.json from prepare_items.py (initial = out-of-fold U-Net,
reference = current SAM2 label). Each save writes
  <work>/corrected/masks/<image>.png    0/255 mask at the slice's native size
  <work>/corrected/records/<image>.json polygons, status, effort metrics, Dice
  <work>/corrected/log.jsonl            one line per save (history)
status "corrected" = use this mask; "excluded" = drop the slice from training.
Re-saving an item overwrites its mask/record (the log keeps every save).

  python hitl_brain/server.py --work ../MRI_TOM/brain_hitl --data ../MRI_TOM/brain_seg_dataset
  -> http://127.0.0.1:8010  (bound to localhost only: the slices are patient data)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

STATIC = Path(__file__).resolve().parent / "static"
CLASSES = [{"key": "brain", "name": "大脳", "kind": "polygon", "color": "#ff9f0a"}]

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True, help="dir with items.json; results go to <work>/corrected")
ap.add_argument("--data", required=True, help="brain_seg_dataset (images/<split>/<name>.png)")
ap.add_argument("--port", type=int, default=8010)
ap.add_argument("--ref-label", default="旧ラベル（SAM2）",
                help="UI name of items.json 'reference' (round 2: the current label)")
ap.add_argument("--init-label", default="U-Net（新）", help="UI name of items.json 'initial'")
ap.add_argument("--fig-dir", help="dir of the reference figures (default: --work)")
ARGS, _ = ap.parse_known_args()
WORK, DATA = Path(ARGS.work), Path(ARGS.data)
OUT = WORK / "corrected"
(OUT / "masks").mkdir(parents=True, exist_ok=True)
(OUT / "records").mkdir(parents=True, exist_ok=True)
ITEMS = json.loads((WORK / "items.json").read_text(encoding="utf-8"))["items"]

app = FastAPI()


@app.middleware("http")
async def _no_cache(request, call_next):
    r = await call_next(request)
    r.headers["Cache-Control"] = "no-store"
    return r


def _item(idx: int) -> dict:
    if not 0 <= idx < len(ITEMS):
        raise HTTPException(404, "no such item")
    return ITEMS[idx]


def _record_path(it: dict) -> Path:
    return OUT / "records" / (Path(it["image"]).stem + ".json")


def _record(it: dict) -> dict | None:
    p = _record_path(it)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def rasterize(polys: list, h: int, w: int) -> np.ndarray:
    """Polygons in image coords (pixel (i,j) spans [j, j+1) x [i, i+1)) -> 0/255 mask,
    sub-pixel accurate (fillPoly with 4 fractional bits). Overlaps are unioned."""
    m = np.zeros((h, w), np.uint8)
    for p in polys:
        pts = np.asarray(p, float)
        if len(pts) >= 3:
            cv2.fillPoly(m, [np.round((pts - 0.5) * 16).astype(np.int32).reshape(-1, 1, 2)],
                         255, lineType=cv2.LINE_8, shift=4)
    return m


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    s = a.sum() + b.sum()
    return round(float(2 * (a & b).sum() / s), 4) if s else 1.0


@app.get("/api/config")
def config():
    return {"classes": CLASSES, "ref_label": ARGS.ref_label, "init_label": ARGS.init_label}


@app.get("/api/items")
def items():
    out = []
    for it in ITEMS:
        r = _record(it)
        out.append({"idx": it["idx"], "image": it["image"], "cv_dice": it["cv_dice"],
                    "status": r["status"] if r else ""})
    return out


@app.get("/api/item/{idx}")
def item(idx: int):
    it = _item(idx)
    r = _record(it)
    return {**{k: it[k] for k in ("idx", "image", "width", "height", "cv_dice", "fold")},
            "initial": it["initial"], "reference": it["reference"],
            "saved": r["annotation"] if r else None, "status": r["status"] if r else "",
            "initial_source": r.get("initial_source", "unet") if r else "unet",
            "note": r.get("note", "") if r else ""}


@app.get("/image/{idx}")
def image(idx: int):
    it = _item(idx)
    return FileResponse(DATA / "images" / it["split"] / it["image"], media_type="image/png")


class SubmitReq(BaseModel):
    idx: int
    status: str                 # "corrected" | "excluded"
    initial_source: str = "unet"  # polygon the edit started from: "unet" | "sam2"
    annotation: dict
    metrics: dict | None = None
    note: str = ""


@app.post("/api/submit")
def submit(req: SubmitReq):
    if req.status not in ("corrected", "excluded"):
        raise HTTPException(400, "status must be corrected or excluded")
    it = _item(req.idx)
    h, w = it["height"], it["width"]
    polys = req.annotation.get("brain", [])
    if req.status == "corrected" and not polys:
        raise HTTPException(400, "no brain polygon (use 除外 to drop the slice)")
    mask = rasterize(polys, h, w)
    init = rasterize(it["initial"]["brain"], h, w)
    ref = rasterize(it["reference"]["brain"], h, w)
    rec = {"idx": req.idx, "image": it["image"], "split": it["split"], "status": req.status,
           "initial_source": req.initial_source,
           "note": req.note, "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "annotation": {"brain": polys}, "metrics": req.metrics,
           "dice_final_vs_initial": dice(mask, init), "dice_final_vs_sam2": dice(mask, ref),
           "cv_dice": it["cv_dice"], "area_px": int((mask > 0).sum())}
    mp = OUT / "masks" / it["image"]
    if req.status == "corrected":
        cv2.imwrite(str(mp), mask)
    elif mp.exists():
        mp.unlink()
    _record_path(it).write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    with open(OUT / "log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {"ok": True, "dice_final_vs_initial": rec["dice_final_vs_initial"],
            "dice_final_vs_sam2": rec["dice_final_vs_sam2"]}


@app.get("/reference/{name}")
def reference(name: str):
    """Reference figures (e.g. reference_brainstem.png) placed in <work>/ (or --fig-dir)."""
    p = (Path(ARGS.fig_dir) if ARGS.fig_dir else WORK) / Path(name).name
    if p.suffix.lower() != ".png" or not p.exists():
        raise HTTPException(404, "no such reference")
    return FileResponse(p, media_type="image/png")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/js", StaticFiles(directory=STATIC / "js"), name="js")
app.mount("/css", StaticFiles(directory=STATIC / "css"), name="css")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=ARGS.port)
