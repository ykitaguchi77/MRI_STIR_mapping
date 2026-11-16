"""blob_rank.py <run> [out.csv] [4|8] — rank.csv -> rank_blob.csv: area of the largest disagreement
blob at the slice's native size after a 1-px (cross) opening, in 256-grid px (area / (H/256)^2);
add = pred outside label, miss = label outside pred."""
import sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
from scipy import ndimage
run = Path(sys.argv[1]); out = Path(sys.argv[2]) if len(sys.argv) > 2 else run / "rank_blob.csv"
st = ndimage.generate_binary_structure(2, 2 if (len(sys.argv) > 3 and sys.argv[3] == "8") else 1)
d = pd.read_csv(run / "rank.csv")
rd = lambda p: cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
def big(m, s):
    lab, n = ndimage.label(ndimage.binary_opening(m), st)
    return float(np.bincount(lab.ravel())[1:].max()) / s ** 2 if n else 0.0
A, M = [], []
for r in d.itertuples():
    lab, pr = rd(r.label), rd(run / "pred" / r.image)
    if pr.shape != lab.shape:
        pr = cv2.resize(pr, lab.shape[::-1], interpolation=cv2.INTER_NEAREST)
    s = lab.shape[0] / 256
    A.append(big((pr > 127) & (lab <= 127), s)); M.append(big((lab > 127) & (pr <= 127), s))
d["add_blob"], d["miss_blob"] = A, M
d["blob"] = d[["add_blob", "miss_blob"]].max(axis=1)
d = d.sort_values("blob", ascending=False)
d.to_csv(out, index=False)
print(" ".join(f">={t}: {(d.blob >= t).sum()} (pred larger {((d.blob >= t) & (d.add_blob >= d.miss_blob)).sum()})" for t in (30, 50, 100, 200)))
print("dice <0.95:", (d.dice < .95).sum(), "<0.97:", (d.dice < .97).sum(), "<0.98:", (d.dice < .98).sum(), "n", len(d))
