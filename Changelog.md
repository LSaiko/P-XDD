# Changelog

Each entry says what changed, why, and how to use it. Newest first. Older
entries are left as written, including conclusions later shown to be wrong.

## 2026-12-12 — Wrap-up

The project is closed as a learning project. README rewritten as a case study;
`ROADMAP.md`, `WORKFLOW.md` and the unused `data.yaml` removed; `.dockerignore`
added so datasets and runs stay out of the image; the unused splitting script
entry point removed.

## 2026-12-12 — Phase 5 results (corrected labels)

Test split, scored once. Training stopped early after 50 epochs (5.65 hours);
`best.pt` is epoch 30.

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| caries | 0.463 | 0.443 | 0.372 | 0.139 |
| periapical_lesion | 0.341 | 0.164 | 0.138 | 0.042 |
| **all (mAP50)** | | | **0.255** | 0.091 |

Like-for-like on the corrected **val** labels:

| Weights | mAP50 all | caries mAP50 / recall | periapical mAP50 / recall |
|---|---|---|---|
| Phase 4 | 0.252 | 0.389 / 0.416 | 0.115 / 0.090 |
| Phase 5 | 0.259 | 0.418 / 0.482 | 0.100 / 0.144 |

The label fix gave a small caries gain. Periapical did not clearly change. One run
of each, so differences this small could be noise. Weights:
`runs/detect/xray_fixed/weights/best.pt` (local).

## 2026-12-12 — Phase 5 protocol (declared BEFORE training)

**Change.** `prepare_data.py` now drops 4-number lines in segmentation exports
(2-point outlines). Labels rebuilt from `dataset_raw/`. Oversized boxes in the
X-ray set went from 584 to 1 (caries) and 75 to 0 (periapical). Boxes now:
4,168 caries, 2,936 periapical.

Everything else is as in Phase 4: same images in each split (4,603 / 579 / 609),
COCO `yolov8m.pt` start, imgsz 1024, batch 4, `time=8`, patience 20, caries x3,
checkpoint chosen on val, test scored once with `python evaluate_test.py`.

The test **labels** changed too, so the Phase 5 test score is not directly
comparable with Phase 4's 0.247. For a like-for-like comparison, the Phase 4
and Phase 5 weights will both be scored on the corrected **val** labels.
This is also the second model scored on these test images.

## 2026-12-12 — Label audit

Looked at missed lesions on the **validation** set (test set not used).

- **Bug in `prepare_data.py`.** `dental-xray-analysis-zfuqf` is a segmentation
  export, and some outlines have only 2 points (no area). `to_bbox` reads their
  4 numbers as a box, so an x,y position becomes a width and height. That
  affects 1,262 caries and 369 periapical raw labels. In the built dataset 584
  of 5,016 caries boxes and 75 of 3,264 periapical boxes are wider or taller
  than a quarter of the image. Not fixed yet.
- **Overlapping periapical boxes.** 390 periapical boxes contain another one,
  probably the two exports annotating one spot differently.
- **Misses on val** (confidence 0.25, IoU 0.5): caries 423 of 591, periapical
  323 of 345. In a random sample of missed periapical boxes, several show no
  clear lesion to a non-specialist. A dentist would need to confirm that.

## 2026-12-12 — Phase 4 test results

Held-out test split (609 X-rays), scored once, following the protocol below.
Training stopped early after 37 epochs (4.2 hours; no val improvement for 20
epochs); `best.pt` is epoch 17.

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| all | 0.416 | 0.248 | **0.247** | 0.089 |
| caries | 0.452 | 0.367 | 0.366 | 0.138 |
| periapical_lesion | 0.380 | 0.129 | 0.128 | 0.040 |

This is the first P-XDD score without known train/test duplicates. It is low:
about 6 in 10 caries lesions and 9 in 10 periapical lesions are missed. It is not
comparable with earlier numbers (different data and classes).

## 2026-12-11 — Phase 4 protocol (declared BEFORE training)

**Scope change.** The model now detects **caries and periapical lesions** on
X-rays only. Calculus is dropped: its sources are colour photographs.

1. **Data.** `python build_xray.py` keeps one image per original X-ray, merging
   boxes from pixel-identical copies (same class, IoU over 0.5). 1,144 photo
   originals dropped, and 117 X-rays that have no `zfuqf` file, because their
   caries status is unknown.
2. **Split** 80/10/10, by patient where the file name carries one, else by
   original. Images: train 4,603 / val 579 / test 609. With caries: 964 / 131 /
   120. With periapical: 792 / 92 / 110.
3. **Leak check done before training** (64x64 grayscale, nearest training image):
   no val or test image is within 5 grey levels of one; 1 val and 2 test are
   within 8.
4. **Training.** Start from COCO `yolov8m.pt`, imgsz 1024, batch 4, `time=8`,
   patience 20. Caries images listed 3 times; all empty images kept.
5. **Checkpoint** chosen on val. **Test scored once** with
   `python evaluate_test.py`, never used to tune. If the run is interrupted,
   resume or score is decided before the test set is looked at.
6. **Reported:** test mAP50 (primary), mAP50-95, precision, recall, per class.
7. **Limits.** One clinic-style source, so this says little about other
   machines. Repeat patients are only detectable where names are in file names.

## 2026-12-11 — Content-based duplicate count

`python dedupe.py` groups files that share a name before `.rf.` or have matching
pixels (64x64 grayscale, mean difference under 3), and merges boxes across
pixel-identical files (same class, IoU over 0.5, counted once). It only reads the
dataset; groups go to `dataset/groups.json`.

- 29,511 files are **7,052 unique originals**: 5,908 X-rays and 1,144 photos.
- 5,424 of the 5,908 X-rays are in both `dental-xray-analysis-zfuqf` and
  `kaggle-periapical`, so these are one set of scans, not two sources.
- **Caries: 1,215 X-rays** (2,880 files). Periapical: 1,029 X-rays
  (4,614 files). Calculus: 1,143 photos (3,839 files), no X-rays.
- **1,177 of the 1,215 caries X-rays also appear as a copy with no caries
  label** (the Kaggle export has no caries class). Training was told the same
  tooth was both decayed and healthy. This very likely explains much of the poor
  caries score, though only a new run can show how much.

`split.py` does not use these groups yet, and merged labels are not written to
disk. Both are needed before another run.

## 2026-12-11 — Phase 3 test split is NOT clean (found after scoring)

Grouping by file name was not enough. Comparing every test image with every
training image (16x16 grayscale, mean absolute difference under 8 of 255),
**2,226 of 3,060 test images (73%) have a near-identical training image**
(2,156 under 2). Visual checks of a few pairs confirm they are the same picture.

- `kaggle-periapical` and `dental-xray-analysis-zfuqf` contain the same X-rays
  under different prefixes: 988 of 1,390 zfuqf and 976+ of 1,267 kaggle test
  images have a twin in train from the other source.
- The calculus sources contain the same photo under different numbers
  (e.g. 541 and 543): 184 of 237 and 70 of 166 test images.

So the test figures below are inflated and **not** a held-out result. They are
kept as a record. Two related problems:

- The calculus sources are **intraoral colour photographs, not X-rays**. The
  calculus score says nothing about panoramic X-ray performance.
- The same X-ray can carry different labels in the two sources, so training may
  have been told a lesion is background. This is a possible reason for the poor
  caries score; not yet verified.

A fix needs grouping by image content (perceptual hash) and merging the labels
of duplicate X-rays, then a new run.

## 2026-12-11 — Phase 3 test results

Held-out test split (3,060 images, 4,516 boxes), scored once with
`python evaluate_test.py`:

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| all | 0.524 | 0.510 | **0.446** | 0.244 |
| caries | 0.231 | 0.312 | 0.119 | 0.041 |
| calculus | 0.859 | 0.802 | 0.872 | 0.507 |
| periapical_lesion | 0.483 | 0.416 | 0.348 | 0.184 |

**Departure from the protocol.** The PC restarted during training, so the run
stopped after 23 epochs (about 6.6 of the 8 hours; about 25 were expected).
The decision to score `best.pt` from epoch 23 rather than resume was made before
the test set was looked at. Validation mAP50 was 0.463 and still rising.

**Reading the numbers.** Calculus is strong. Caries is poor (mAP50 0.119):
most lesions are missed and most caries detections are wrong, so this model is
not usable for caries. The Phase 2 caries figure (0.325) came from leaked data
and is not comparable. This run cannot show whether 3x oversampling helped,
because there is no clean run without it to compare against.

Weights: `runs/detect/clean/weights/best.pt` (local, not committed or released).

## 2026-12-11 — Phase 3 protocol (declared BEFORE training)

**Why.** Phase 2 numbers are inflated by train/val leakage (see below). Goal: a
trustworthy score, plus better caries recall.

**Protocol (fixed now; changing it after seeing results invalidates the run).**

1. **Re-split by original image.** `python split.py` pools old train+val, groups files
   by the name before `.rf.`, and assigns each group to train/val/test (80/10/10)
   by an MD5 hash of that name. No original appears in two splits. Counts
   (images): train 23,580 / val 2,871 / test 3,060. Test contains 329 caries,
   403 calculus and 491 periapical images.
2. **Start from pretrained `yolov8m.pt` (COCO).** Phase 2 weights saw the new
   val/test images, so they cannot be reused.
3. **Caries weighting = oversampling.** Caries images are listed 3 times per
   epoch (was 2). Ultralytics has no per-class loss weights; this is the
   substitute. The old special case for periapical is dropped because the Kaggle
   periapical source now appears in val and test. 10% of empty images kept.
   Train list: 14,357 entries.
4. **Settings.** imgsz 1024, batch 4, workers 0, `time=8` hours, patience 20.
   Expect only about 25 epochs from pretrained COCO in 8 hours.
5. **Checkpoint choice** uses val mAP50 (`best.pt`). The **test split is scored
   once** with `python evaluate_test.py` after training, and never used to tune.
6. **Reported:** test mAP50 (primary), mAP50-95, precision and recall, per class
   and overall. Caries recall is the figure to watch (Phase 2: 0.32, inflated).
7. **Success is not a target number.** Whatever the test score is gets
   recorded as is.

## 2026-12-11 — Phase 2b results (recorded after the fact)

The Phase 2b run (`python train.py`, output in `runs/detect/fast`) finished on
2026-12-08 but was never written up. It hit the 8-hour cap after 31 epochs
(about 28,900 s), so it was cut off by `time=8`, not by early stopping.

| Class | Baseline mAP50 (train9) | Phase 2b mAP50 | Phase 2b precision / recall |
|---|---|---|---|
| all | 0.384 | **0.488** | 0.584 / 0.504 |
| caries | 0.230 | 0.325 | 0.596 / 0.323 |
| calculus | 0.704 | 0.737 | 0.682 / 0.709 |
| periapical_lesion | 0.228 | 0.401 | 0.473 / 0.481 |

mAP50-95 for all classes: 0.240 (baseline 0.182). Per-class numbers come from
re-running validation on `runs/detect/fast/weights/best.pt` at imgsz 1024 over
the 4,963 validation images (7,991 boxes).

**How far to trust these numbers.** The protocol was: same validation set as the
baseline, best epoch picked by validation mAP50. That means the checkpoint was
chosen on the same images it is scored on, and there is no separate test set,
so the true score on new X-rays is probably somewhat lower. Periapical is the
most affected: validation periapical images all come from one source
(`dental-xray-analysis-zfuqf`), so that number measures one source, not the
class in general. This protocol was not declared before the run; for any run
after this one it must be written here first.

**Data leakage found (2026-12-11).** Roboflow exports several augmented copies
of each original image, and the copies share the part of the file name before
`.rf.`. Grouping by that name, 2,677 of the 4,963 validation images (54%, all
from `dental-xray-analysis-zfuqf`, the only source with caries and periapical
labels) have an original that is also in the training set; a pixel comparison of
60 of them confirmed they are the same X-ray. So the caries and periapical
numbers above, and the same numbers for the baseline, are inflated by
memorisation and should not be quoted as real accuracy. The calculus sources
(`calculus-detection1`, `teeth-calculus`) have no overlap, so calculus
0.737 is the trustworthy figure. A clean re-split is needed before any new
number is believed.

**Weights.** `runs/detect/fast/weights/best.pt` (52 MB, git-ignored like all
`.pt` files). `models/best.pt` is still the older baseline; copy the new file
over it to serve the Phase 2b model.

## 2026-12-11 — Repo tidy-up

- Renamed `overview_archetecture.md` to `overview_architecture.md` and fixed references (`CLAUDE.md`, `train.py`).
- Removed stray `New Text Document.txt`.
- README: CI badge and explicit "in progress / scaffold" status.

## 2026-12-06 — Faster training (Phase 2b)

**Problem.** The Phase 2 baseline took about 22.7 hours for 30 epochs (about 45
minutes per epoch) and reached mAP50 0.38. Calculus scored about 0.67, but caries
and periapical lesions scored only about 0.25 and 0.22.

**What changed and why.**

| Change | Before | After | Why |
|---|---|---|---|
| Empty images | all 16,068 kept | 10% kept (fixed seed) | 65% of training images had no boxes at all, because their only labels were classes we dropped (crowns, fillings). The model spent most of every epoch on "nothing here". Keeping 10% still teaches it what a healthy X-ray looks like. |
| Starting point | `yolov8m.pt` (generic COCO weights) | `runs/detect/train9/weights/best.pt` (our baseline) | Fine-tuning starts from a model that already knows dental X-rays, so it needs fewer epochs. This is **not** `resume=True`, which would reload the old 1280px, full-data settings. |
| Image size | 1280 | 1024 | Most images are 800×800 or 640×640, so 1280 was upscaling them (no new detail, more compute). Only the 1615×840 panoramics shrink slightly. 1024 needs about 36% fewer pixels. |
| Batch size | 2 | 4 | Measured on the RTX 5060: batch 4 uses about 4.3 GB and trains at 15 images/s. Batch 8 uses 7.8 GB, spills into shared memory and runs about 7 times slower. |
| Caries images | seen once per epoch | seen twice | Caries is the rarest class (2,153 images). Listing them twice is "oversampling". |
| Periapical images from `dental-xray-analysis-zfuqf` | once | twice | The Kaggle periapical source has 12,079 training images but **none** in validation. Validation periapical images all come from `dental-xray-analysis-zfuqf`, so we give the model more of that style. |
| Image cache | none | `cache="disk"` | Each JPEG is decoded once into a `.npy` file next to it (about 20 GB, gitignored). With `workers=0` on Windows, decoding was a bottleneck. The first epoch is slower while the cache builds. |
| Stopping | fixed 30 epochs | `time=8`, `patience=10`, `epochs=40` cap | Stops after 8 hours (overnight), or earlier if val mAP has not improved for 10 epochs. |

**Not changed on purpose.** The validation set is identical to the baseline's,
so the new mAP can be compared directly with 0.38. `data.yaml` is untouched;
the new run writes its own `dataset/fast.yaml` and `dataset/train_fast.txt`.

**Measured result of the change.** Training list: 13,191 entries (was 24,548).
Expected time is about 15 minutes per epoch plus about 1.5 minutes of
validation, so about 30 epochs fit in one overnight run.

**Outside the code.** NordVPN Threat Protection scanning each file slowed the
baseline's data loading. Add the `P-XDD` folder to its exceptions (and to
Windows Defender exclusions) before a long run.

**How to run.**

```powershell
python train.py
```

Results land in `runs/detect/fast*/`. Compare `results.csv` there with
`runs/detect/train9/results.csv`.

**Next if this is not enough.** Try `imgsz=800`, which matches most source
images; move some Kaggle periapical images into validation so that source is
also graded; try a class-weighted loss.
