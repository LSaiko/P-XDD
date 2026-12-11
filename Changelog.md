# Changelog

Each entry says what changed, why, and how to use it. Newest first.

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
