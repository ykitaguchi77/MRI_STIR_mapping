# MRI STIR Mapping — Orbital Signal Intensity Ratio (SIR) for Thyroid Eye Disease

Lightweight pipeline to compute the **orbital SIR map** on coronal **STIR** MRI for
grading inflammation in Thyroid Eye Disease (TED / Graves' orbitopathy).

The SIR (Higashiyama et al., *Jpn J Ophthalmol* 2015) normalises the orbital
signal by the **cerebral white matter**:

```
SIR = orbital STIR signal / brain white-matter STIR signal      (abnormal: SIR > 2.0)
```

The hard part is obtaining a clean **brain mask** to read the white-matter
reference from. This repo implements that as a distillation pipeline:

```
SAM2 brain mask  →  human correction  →  U-Net training  →  fast brain mask
                                                                  ↓
                        histogram white-matter extraction (low-intensity peak)
                                                                  ↓
                         voxel-wise orbital SIR map (heat-map + SIR 2.0 contour)
```

Two brain segmenters exist (both run without SAM2):

| Model | Status | In this repo |
|---|---|---|
| `models/brain_unet_best.pt` — U-Net, trained on human-corrected labels | **current** (since 2026-11-15) | **no** — the file is 124 MB, over the GitHub file limit; it is kept locally for now |
| `models/brain_lwbna_best.pt` — LWBNA-UNet, trained on SAM2 labels | earlier release | yes |

The scripts take either file through `--lwbna`. See the model cards at the end.

## Example results

**Brain segmentation** — U-Net cerebrum mask merged onto coronal STIR (a scan that
was not used for training):

![brain mask merged on STIR](assets/example_brain_mask.png)

**White-matter value on each slice** — the white-matter core (blue) inside the brain
mask (magenta); the median of the blue pixels is the white-matter value of that
slice (`wm_gmm.py`, see below):

![white matter separation](assets/example_white_matter.png)

## Why this design
- **Morphological skull-stripping fails** on coronal STIR: the brain stays
  connected to the face/sinuses through the skull base, so ROIs leak into the
  orbit/sinuses. **SAM2** segments the cerebrum cleanly from a single point prompt.
- **SAM2 is heavy**; it is distilled into a small network for fast inference:
  first a 2.95M-param **LWBNA-UNet**, now a plain **U-Net** (31M params) trained
  on labels that a human corrected in a web tool (`hitl_brain/`).
- **Label rules for the brain mask**: temporal lobes and brainstem are in;
  cavernous sinus and sella are out. The U-Net also marks separate islands
  (e.g. the temporal poles); inference keeps only the largest connected
  region and fills holes (`postprocess="largest"` in `lwbna_brain.py`).
- **White matter is the low-intensity peak** of the brain-ROI histogram on STIR/T2
  (WM < GM), not the tallest peak — see `Knowledge/white-matter-histogram-extraction.md`.

## Files
| File | Role |
|---|---|
| `sam2_brain.py` | SAM2 cerebrum segmenter (teacher / auto-labeller) |
| `build_brain_seg_dataset.py` | SAM2 → pixel-mask dataset + geometric QC + review previews |
| `curate_brain_dataset.py` | apply manual curation (delete bad previews → drop pairs) |
| `lwbna_unet.py` | LWBNA-UNet (PyTorch, Sharma et al. 2022) |
| `unet.py` | plain U-Net (the current brain segmenter) |
| `train_lwbna_brain.py` | train either network (`--arch unet` or `lwbna`; Dice + BCE) |
| `lwbna_brain.py` | brain-mask inference for both networks (`LWBNABrainSegmenter`) |
| `hitl_brain/` | web tool for correcting brain masks by hand, and scripts that build the corrected dataset |
| `sam2_lora_brain.py` | SAM2 fine-tuned with LoRA — proposes masks for the correction tool |
| `cv_brain_seg.py`, `cv_cross_eval.py` | patient-level cross-validation of the brain segmenter |
| `sir_analysis.py` | white-matter extraction, SIR, orbital SIR map, DICOM I/O |
| `orbital_sir_map.py` | end-to-end CLI (`--lwbna` for production, `--sam2` for labelling) |
| `wm_gmm.py` | white-matter value on one chosen slice (median of the white-matter core) — see the section below |
| `validate_wm_hybrid.py` | checks `wm_gmm.py` against a reader's elliptical ROIs on the same slice |
| `validate_wm_ted.py` | checks `wm_gmm.py` against two readers on thyroid-eye-disease scans |
| `annotate_wm_roi.py`, `web_annotate_wm_roi.py`, `compare_wm_manual_vs_auto.py`, `inspect_wm_outliers.py`, `wm_on_orbit_slices.py`, `wm_cavernous_sensitivity.py` | tools used for the white-matter checks (manual ROIs, comparisons, QC images) |
| `models/brain_lwbna_best.pt` | trained LWBNA-UNet brain segmenter (earlier release) |
| `experimental_results/` | dated experiment logs (in Japanese; exam dates are removed from case IDs) |
| `Knowledge/` | distilled notes on the method, pitfalls, anatomy, architecture |

## Install
```bash
pip install -r requirements.txt
# torch with CUDA per your platform: https://pytorch.org
```

## Usage

### Inference — orbital SIR map (no SAM2)
```bash
python orbital_sir_map.py --dicom <STIR_DICOM_dir> --series <patient_date> \
    --brain-slices 8-13 --orbit-slices 18-21 \
    --lwbna models/brain_lwbna_best.pt \
    --plot out.png --save-nifti out.nii.gz
```
Omit `--brain-slices/--orbit-slices` for automatic slice detection (verify with the plot).
`--lwbna` takes the weights of either network; use `models/brain_unet_best.pt` if you have it.

### Re-train the brain segmenter (distillation)
```bash
# 1. auto-label with SAM2 (needs transformers + the facebook/sam2-hiera-large cache)
HF_HUB_OFFLINE=1 python build_brain_seg_dataset.py --dicom <DICOM_dir> \
    --out brain_seg_dataset --review brain_seg_review
# 2. open brain_seg_review/, delete the previews that look wrong
# 3. apply the curation
python curate_brain_dataset.py --data brain_seg_dataset --review brain_seg_review
# 4. (re-split into train/val by patient, then) train
python train_lwbna_brain.py --data brain_seg_dataset --arch unet --epochs 120 --out runs/unet_brain
```
`--arch lwbna` trains the LWBNA-UNet instead. `--exclude-ids <file>` drops the listed
patients from training and validation (used to hold out the test patients).

## White-matter intensity on a chosen slice (`wm_gmm.py`)
Gives the white-matter signal of **one slice you choose** — for example the
slice where you measure the extraocular muscles, so that numerator and
denominator of the SIR come from the same slice. This is separate from the
original method above (`sir_analysis.py`, unchanged), which averages a band of
the histogram over several deep brain slices.

```bash
python wm_gmm.py --dicom <STIR_DICOM_dir> --series <prefix> --slice 14 --out wm_slice14
# -> prints the white-matter value; writes wm_slice14.png and wm_slice14_masks.npz
```
In Python: `wm_gmm.wm_reference_hybrid(slice_2d, brain_mask_2d, pixel_mm=0.70)["wm"]`
(`pixel_mm` = in-plane pixel size; without it the size is guessed from the image size).

**In short:** the value is the **median brightness of the white-matter core** —
the white-matter area found by a curve fit, with its outer ≈0.7 mm removed.
Steps 3–5 below are kept as the value for slices with too little white matter,
and as checks.

**How the value is found**
1. **Brain pixels.** The brain mask is shrunk by 3 pixels so that the
   bright fluid (CSF) at the brain surface is left out.
2. **Drop extreme pixels.** Pixels far from the typical brightness of the slice
   are removed (more than 3.5 robust standard deviations from the median, on a
   log scale). Unlike cutting a fixed 1% or 5%, nothing is removed when there
   is nothing extreme.
3. **The white-matter peak.** In a brightness histogram of the
   brain, white matter is the darkest hump (white matter < grey matter < CSF on
   STIR). The position of the top of that hump — the most common white-matter
   brightness — is the value. This matches where a reader puts an ROI.
4. **A curve fit.** The same histogram is also fitted as the sum
   of three bell curves (white matter, grey matter, CSF; a "Gaussian mixture
   model", GMM). The three curves are given the same width, which stops the
   fit from going wrong. The top of the white-matter curve is a second
   estimate. The pixels assigned to the white-matter curve form the
   white-matter area (`wm_mask`).
5. **Peak or curve fit ("hybrid" value).** If the two estimates agree within
   15%, the peak (step 3) is taken. If not, the peak has usually landed on grey
   matter — this happens on slices with very little white matter, where white
   matter forms no hump of its own — so the curve-fit value (step 4) is taken
   instead and `fallback = True` is reported. This is `wm_hybrid`.
6. **Final answer: the white-matter core.** Pixels at the edge of the
   white-matter area are a mix of white and grey matter and are brighter than
   pure white matter. The area is therefore shrunk by about 0.7 mm (1 pixel at
   0.70 mm pixels, 2 pixels at 0.35 mm) and the **median** of what is left is
   the value `wm`. If fewer than 50 pixels are left (200 when 2 pixels are
   removed), the slice has too little white matter: `wm` is then the hybrid
   value of step 5 and `core_ok = False` is reported — look at the QC image.

   *Why 0.7 mm.* On 1172 slices that were not used for testing, the brightness
   of the white-matter area dropped by 4.5% when the first 0.7 mm was removed
   and by 1% or less with each further step. Enlarging the area instead raised
   the brightness by about 12% per pixel with no levelling off. Finding the
   levelling-off point separately for each slice gave the same values as the
   fixed 0.7 mm in most slices and needs extra settings, so the fixed distance
   is used.

![white-matter core and histogram](assets/example_wm_histogram.png)

*Two example slices. Left: the slice; middle: blue = white-matter core (the
pixels behind the value), orange = the edge of the white-matter area that was
removed, magenta = the reader's ROI; right: brightness histogram of the brain
pixels (grey), of the core (blue) and of the removed edge (orange, stacked on
the blue), with the three fitted curves (dashed).
**A**: a typical slice. The removed edge is the bright side of the white-matter
hump. The core median (443) is 0.6% above the reader's ROI (440); the earlier
hybrid value was 447.
**B**: a slice with little white matter. The core is small (286 pixels) but
above the limit, so its median (631) is used. It is 4.7% below the reader's
ROI (662); the earlier hybrid value (689) was 4.1% above. On such slices most
of the white-matter area is edge, so the value would be much too high without
removing it, but few pixels are left and the reader's ROIs partly lie on the
edge, so the difference from a reader scatters more than on slice A.*

**Comparison with readers** (thyroid-eye-disease scans of 37 patients who were
left out of the training of the brain segmenter; one slice per scan, chosen by
the readers; difference from the mean of two readers):

| value | slices | difference (mean ± SD) | correlation r | slices more than 10% off |
|---|---|---|---|---|
| core median (`wm`, step 6) | 45 | **−0.7 ± 4.9%** | 0.981 | 2 (4.4%) |
| hybrid (`wm_hybrid`, step 5) | 45 | +4.0 ± 5.7% | 0.973 | 8 (17.8%) |

One of the 46 slices (a frontal-pole slice with almost no white matter) got
`core_ok = False` and is left out of the table; with it included, the
differences are −0.2 ± 6.0% and +4.5 ± 6.3%.
Note that the 0.7 mm rule was chosen after its effect on these scans had been
seen, so this table is not an independent test of the rule; the 1172-slice
analysis above was done on other data afterwards.

A second, smaller check does not show this gain: against one reader's
elliptical ROIs on 20 slices (the set from which examples A and B are taken),
the core median differs by −2.2 ± 6.5% and the hybrid value by +0.4 ± 4.1%.
The three largest differences of the core median (−19%, −13%, −10%) are on
slices with little white matter, where 30–50% of the reader's ROI lies outside
the core. More detail:
`Knowledge/white-matter-intensity-any-slice.md` and
`experimental_results/20261115.md`.

**Outputs** (`<out>_masks.npz`, and the same keys from `wm_reference_hybrid`)

| key | content |
|---|---|
| `wm` | **the white-matter value to use** |
| `core_ok` | `True` = `wm` is the core median (step 6); `False` = too little white matter, `wm` is the hybrid value — check the image |
| `wm_core`, `core_px`, `core_n` | core median, pixels removed from the edge, pixels left in the core |
| `wm_hybrid`, `wm_peak`, `wm_gmm` | hybrid value (step 5), peak (step 3), curve-fit value (step 4) |
| `fallback` | for the hybrid value: `False` = peak, `True` = curve-fit value |
| `contaminated` | `True` = the ROI probably includes sinus / orbit / scalp — **do not use `wm`** |
| `dark_pct` | % of ROI pixels darker than 0.35 × the ROI median (the basis of `contaminated`, limit 2%) |
| `used_mask` | pixels that went into the calculation (yellow in the QC image) |
| `wm_mask` | white-matter area from the curve fit (step 4) |
| `core_mask` | `wm_mask` with its edge removed (step 6) |
| `value_mask` | **the pixels behind `wm`** (blue in the QC image): `core_mask` when `core_ok`, otherwise the pixels behind the hybrid value |
| `peak_mask` | pixels whose brightness lies in the top half of the white-matter peak (cut at the valley on each side) |

**Other ROI shapes.** Instead of the brain mask you can pass any region, e.g. a
rectangle drawn inside the cerebrum: a central rectangle or one hemisphere gave
the same accuracy as the brain mask. Two rules:
- **Stay inside the brain.** On STIR, air, bone and fat-suppressed fat (sinuses,
  orbit, scalp) are darker than white matter and are taken for it (−50% or
  worse). `contaminated` catches this: in tests it flagged 80 of 84 ROIs that
  were off by more than 10%, and none of the clean ROIs.
- **Not too small.** The method expects white matter, grey matter and CSF in
  the region; a 30 × 30-pixel box was unreliable.

> **The blue area in the QC image is `value_mask`.** When `core_ok` is `True`,
> `wm` is exactly the median of the blue pixels. When it is `False`, `wm` is the
> top of a histogram hump (or of a fitted curve), not an average of pixels, and
> the blue area only shows which pixels have that brightness.

## Model card — `models/brain_unet_best.pt` (current; not in this repo)
- Architecture: plain U-Net (31.0M params), input 1×256×256, output 1 (binary cerebrum).
- Labels: SAM2 masks corrected by a human over 8 rounds in `hitl_brain/`
  (temporal lobes and brainstem in; cavernous sinus and sella out; separate islands kept).
- Training: 965 slices / 89 patients; validation 207 slices / 17 patients
  (patient-level split). The 37 patients of the thyroid-eye-disease test set
  were excluded from both. Dice+BCE.
- Validation Dice **0.992**. On the test patients (285 slices) Dice 0.979
  against their SAM2 labels (not corrected by hand), after the largest-region
  post-processing.
- Use with `postprocess="largest"` (the default of `LWBNABrainSegmenter`).
- Input expects a windowed 8-bit STIR slice (see `lwbna_brain.window8`).
- The file is 124 MB and is not distributed here yet.

## Model card — `models/brain_lwbna_best.pt` (earlier release)
- Architecture: LWBNA-UNet (2.95M params), input 1×256×256, output 1 (binary cerebrum).
- Training: SAM2-labelled coronal STIR, geometric QC + manual curation, Dice+BCE.
- Validation Dice ≈ **0.978** (patient-level split, no leakage).
- White-matter reference matches SAM2 within ~1% on held-out patients.
- Input expects a windowed 8-bit STIR slice (see `lwbna_brain.window8`).

## Notes
- Input STIR must be **raw intensities** (SIR is a ratio of raw signals — do not
  min/max or z-score normalise the volume).
- STIR ≠ T2: models trained on T2 do not transfer (domain shift). See
  `Knowledge/stir-domain-shift-and-anatomy.md`.

## License
**Non-commercial / research use only.** See [`LICENSE`](LICENSE)
(PolyForm Noncommercial License 1.0.0).

The **LWBNA-UNet architecture is patented** (Sharma et al. 2022) and its
**commercial use requires permission from the authors** — this is the binding
constraint, so the model and code here are released for non-commercial research
only. (SAM2 itself is Apache-2.0; it imposes no such restriction.)

## Credits
- SIR method: Higashiyama et al., *Jpn J Ophthalmol* 2015.
- LWBNA-UNet: Sharma et al., *Sci Rep* 12:8508 (2022); ref impl
  [parmanandsharma/Lightweight_AI](https://github.com/parmanandsharma/Lightweight_AI).
- SAM2: Meta AI (`facebook/sam2-hiera-large`), Apache-2.0.
