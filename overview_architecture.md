# P-XDD architecture overview

P-XDD finds three problems on dental X-rays: **caries** (cavities),
**calculus** (tartar) and **periapical lesions** (infection at the root tip).
It uses a YOLOv8 object detector, which draws a box around each problem it finds.

## The pipeline, in order

```
prepare_data.py  ->  dataset/  ->  train.py  ->  runs/detect/*/weights/best.pt  ->  models/best.pt  ->  main.py (FastAPI)
 download + merge     images +      fine-tune      the trained model                copied here for     /predict endpoint,
 4 Roboflow/Kaggle    YOLO labels   on the GPU                                      serving             run in Docker
 sources
```

1. **`prepare_data.py`** downloads four datasets, keeps only our three classes,
   renames them to class numbers 0, 1 and 2, turns polygon labels into boxes,
   and writes everything into `dataset/images/{train,val}` and
   `dataset/labels/{train,val}`. A label file is a text file with one line per
   box: `class x_center y_center width height`, all as fractions of the image size.
2. **`train.py`** builds a training list, then fine-tunes the model (see below).
3. **`main.py`** loads `models/best.pt` (or `MODEL_PATH`) and serves predictions
   over HTTP. `Dockerfile` and `docker-compose.yml` package it.
4. **Tests**: `test_prepare_data.py`, `test_train.py`, `test_main.py` run in CI
   on every pull request. None of them need a GPU or the real dataset.

## How training works now (Phase 2b)

`build_train_list()` in `train.py` reads every training label file and decides
how many times each image goes into `dataset/train_fast.txt`:

| Image has | Times listed |
|---|---|
| no boxes | 0, or 1 for a random 10% (fixed seed, so every run is the same) |
| caries | 2 |
| periapical lesion, from `dental-xray-analysis-zfuqf` | 2 |
| anything else | 1 |

YOLO accepts a text file of image paths instead of a folder, and an image
listed twice is shown twice per epoch. Then the model is fine-tuned from the
baseline weights at 1024px, batch 4, for up to 8 hours with early stopping.
Changelog.md explains why each number was chosen.

## Results so far

| Run | Weights | mAP50 (all) | caries | calculus | periapical |
|---|---|---|---|---|---|
| Baseline, 30 epochs, 1280px | `runs/detect/train9` | 0.384 | 0.230 | 0.704 | 0.228 |
| Phase 2b fine-tune, 31 epochs, 1024px | `runs/detect/fast` | 0.488 | 0.325 | 0.737 | 0.401 |

Scored on the validation set, which also picked the best epoch. There is no
held-out test set yet, so treat these as optimistic. Details in Changelog.md.

## Clean split results (Phase 3)

`split.py` assigns all augmented copies of one original X-ray to the same split.
`train.py` starts from COCO `yolov8m.pt`; `evaluate_test.py` scores the test split.
Test mAP50 0.446 (caries 0.119, calculus 0.872, periapical 0.348) after 23
epochs, but **73% of test images duplicate training images** (same picture under
another name), so this is not a real held-out score. See Changelog.md. The table above is from the older, leaked split.

## Duplicates

`dedupe.py` groups files by original name and pixel content: 29,511 files are
7,052 originals. The two X-ray sources are almost entirely the same scans.

## Current results (Phase 4)

X-ray only, caries and periapical, deduplicated: test mAP50 0.255 (caries 0.372,
periapical 0.138) after fixing 2-point outlines read as boxes. Older tables above include duplicate images and are not valid.

## Hardware constraints (local RTX 5060, 8 GB, Windows)

- `workers=0`: extra data-loading processes each reload PyTorch and CUDA and
  ran out of Windows paging file.
- Batch size is set directly (4 at 1024px). Ultralytics' automatic batch-size
  retry after an out-of-memory error leaves GPU memory fragmented.
- NordVPN Threat Protection and Windows Defender scanning each image slow data
  loading; exclude the project folder.

## Decisions log

| Date | Decision | Reason |
|---|---|---|
| 2026-12-06 | Train only on the local RTX 5060 | Your choice; no Colab or cloud. |
| 2026-12-06 | One run should fit overnight (8 h) | Your time budget; enforced with `time=8`. |
| 2026-12-06 | Merged PR 7 (baseline results) before this work | So the new training builds on the documented baseline. |
| 2026-12-06 | Fine-tune on a subsampled, oversampled list | Baseline took 22.7 h; 65% of images were empty. See Changelog.md. |
| 2026-12-11 | Recorded the Phase 2b results (mAP50 0.488) | The run finished 2026-12-08 but was undocumented. Caveat: no test set. |
| 2026-12-11 | Re-split by original image and retrain from COCO | 54% of old validation images were copies of training images. |
| 2026-12-11 | Score epoch 23 instead of resuming | PC restart interrupted the run; decided before seeing test scores. |
| 2026-12-06 | Keep the validation set unchanged | New mAP stays comparable with the 0.38 baseline. |
