"""validate_wm_ted.py — wm_reference_hybrid vs the two readers' white matter (iwa, kit)
in MRI_STIR_TED.xlsx (sheet MRI_SIR), on the reader-chosen muscle slice (Slice_no).
Slice_no indexing is not documented, so offsets -1/0/+1 are all evaluated.

  python validate_wm_ted.py --dicom ../MRI_TOM/HANDAI_STIR_Coronal \
      --xlsx ../MRI_TOM/MRI_STIR_TED.xlsx --out wm_ted
"""
import argparse, collections, os
import numpy as np, pandas as pd
import sir_analysis as S
from lwbna_brain import LWBNABrainSegmenter
from wm_gmm import wm_reference_hybrid

p = argparse.ArgumentParser()
p.add_argument("--dicom", required=True); p.add_argument("--xlsx", required=True)
p.add_argument("--out", default="wm_ted"); p.add_argument("--lwbna", default="models/brain_unet_best.pt")
p.add_argument("--all", action="store_true", help="also run series whose slice count differs")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

d = pd.read_csv(a.xlsx) if a.xlsx.endswith(".csv") else pd.read_excel(a.xlsx, "MRI_SIR")
d["Case_Name"] = d["Case_Name"].ffill()
c = d.groupby("Case_Name", sort=False).first().reset_index()
cnt = collections.Counter("_".join(f.split("_")[:2]) for f in os.listdir(a.dicom))
seg = LWBNABrainSegmenter(a.lwbna)
rows = []
for _, r in c.iterrows():
    key = "_".join(r.Case_Name.split("_")[:2])
    n_local, n_exp = cnt.get(key, 0), int(r.N_Annotated_Slices)
    match = n_local == n_exp
    if not match and not a.all:
        continue
    vol, aff = S.load_dicom_series(a.dicom, f"{key}_STIR_Coronal")
    for off in (-1, 0, 1):
        z = int(r.Slice_no) + off
        out = dict(case=key, n_local=n_local, n_annot=n_exp, count_match=match, slice_no=int(r.Slice_no),
                   offset=off, z=z, wm_iwa=r["大脳白質_iwa"], wm_kit=r["大脳白質_kit"])
        if 0 <= z < vol.shape[2]:
            brain = seg.brain_mask(vol, z)
            if brain is not None and brain[:, :, z].sum() > 0:
                h = wm_reference_hybrid(vol[:, :, z].astype(float), brain[:, :, z], pixel_mm=float(aff[0, 0]))
                out.update(wm_auto=h["wm"], wm_core=h["wm_core"], core_ok=h["core_ok"], core_px=h["core_px"],
                           core_n=h["core_n"], pixel_mm=float(aff[0, 0]), wm_hybrid=h["wm_hybrid"], wm_peak=h["wm_peak"], wm_gmm=h["wm_gmm"], fallback=h["fallback"],
                           contaminated=h["contaminated"], dark_pct=h["dark_pct"],
                           brain_frac=100 * brain[:, :, z].mean())
        rows.append(out)
        print(out.get("case"), off, out.get("wm_auto"), out["wm_iwa"], out["wm_kit"], flush=True)

df = pd.DataFrame(rows)
df["wm_reader"] = (df.wm_iwa + df.wm_kit) / 2
for k in ("iwa", "kit", "reader"):
    df[f"pct_{k}"] = 100 * (df.wm_auto / df[f"wm_{k}"] - 1)
df.to_csv(f"{a.out}/ted_per_case.csv", index=False)
summ = []
for (off, m), g in df.groupby(["offset", "count_match"]):
    for sub, gg in (("all", g), ("clean", g[~g.contaminated.fillna(True).astype(bool)])):
        for k in ("iwa", "kit", "reader"):
            x = gg[f"pct_{k}"].dropna()
            summ.append(dict(offset=off, count_match=m, subset=sub, vs=k, n=len(x),
                             mean=x.mean(), sd=x.std(), median=x.median(),
                             r=np.corrcoef(gg.dropna(subset=["wm_auto"]).wm_auto,
                                           gg.dropna(subset=["wm_auto"])[f"wm_{k}"])[0, 1] if len(x) > 2 else np.nan))
s = pd.DataFrame(summ); s.to_csv(f"{a.out}/ted_summary.csv", index=False)
print(s.round(2).to_string())
