# Dental X-ray Pathology Detection: a lesson in not trusting your own score

[![CI](https://github.com/LSaiko/P-XDD/actions/workflows/ci.yml/badge.svg)](https://github.com/LSaiko/P-XDD/actions/workflows/ci.yml)
![Status: complete, learning project](https://img.shields.io/badge/status-complete%20%2F%20learning%20project-blue)

A YOLOv8 detector for **caries** and **periapical lesions** on panoramic dental
X-rays, with a FastAPI endpoint and a Gradio demo, trained on one 8 GB consumer
GPU (RTX 5060, Windows).

**Research prototype. Not a medical device and not usable for diagnosis.**

## Result

Held-out test set (609 X-rays, no known duplicates in training):

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| caries | 0.463 | 0.443 | 0.372 | 0.139 |
| periapical_lesion | 0.341 | 0.164 | 0.138 | 0.042 |
| **all** | | | **0.255** | 0.091 |

This is a low score. It is also the most honest one the project produced.

## How the score went up, then down

| Run | mAP50 | What was wrong |
|---|---|---|
| Baseline | 0.384 | Duplicate images in both training and validation (found later) |
| Fine-tune on a rebalanced list | 0.488 | Same, so the "improvement" could not be trusted |
| Re-split by file name | 0.446 | 73% of test images still had a near-identical copy in training |
| Deduplicated by content, X-ray only | 0.247 | Trustworthy split; labels still partly broken |
| Label bug fixed | 0.255 | Current result |

These rows use different data and classes, so read them as a story, not a
leaderboard.

## What went wrong, and how it was caught

1. **Augmented copies crossed the split.** Roboflow exports several copies of
   each image. Splitting by file put copies of one X-ray on both sides.
2. **Two "sources" were mostly one.** 5,424 of 5,908 X-rays appeared in both
   X-ray datasets under different names. 29,511 files were only 7,052 pictures.
   Comparing pixels found this; comparing names did not.
3. **Labels contradicted each other.** One export had no caries class, so the
   same tooth was taught as both decayed and healthy.
4. **A conversion bug invented labels.** Two-point outlines (no area) were read
   as `x, y, width, height`, producing boxes covering half the jaw. 12% of
   caries boxes were oversized.
5. **One class was not X-ray data.** The calculus images were colour
   photographs, so calculus was dropped.

## Lessons

- A score that improves easily is a reason to check the data, not to celebrate.
- Check for leakage on content, before training, not after.
- Look at labels drawn on images. Ten minutes of looking would have found the
  box bug before any GPU time was spent.
- Declare the evaluation protocol before the run, and score the test set once.
- More training hours do not fix bad data.

## Skills practised

| Area | What |
|---|---|
| Object detection | YOLOv8 (Ultralytics), transfer learning from COCO, fine-tuning, early stopping, mAP / precision / recall |
| Data engineering | Merging datasets, class remapping, polygon-to-box conversion, deduplication by content (union-find, image thumbnails) |
| Evaluation | Leakage detection, patient-aware train/val/test splits, pre-declared protocol, per-class error analysis, label audit |
| Constrained training | Batch size and image size on 8 GB VRAM, Windows data-loader limits, time-boxed runs, class oversampling |
| Software | Python, PyTorch, pytest, FastAPI, Pydantic v2, Docker, GitHub Actions, pull-request workflow |

## What could be done next

In order of likely value:

1. **Expert-reviewed periapical labels.** Several missed boxes show no clear
   lesion to a non-specialist. Periapical recall is the weakest number.
2. **A better or second data source** from a different machine, to test whether
   the model generalises at all.
3. **One-class experiment** (caries only) to see whether the two classes hurt
   each other.
4. **Tiling or higher resolution**, since lesions are only tens of pixels wide.
5. **Confidence threshold chosen on validation** for a stated recall target.
6. **Model card, auth and rate limiting** before anyone else uses the API.

## Run it

```bash
pip install -r requirements.txt
pytest
```

Data and training (needs a free Roboflow key; see [DATA_SOURCES.md](DATA_SOURCES.md)):

```bash
ROBOFLOW_API_KEY=your_key python prepare_data.py
python build_xray.py      # deduplicated X-ray dataset
python train.py
python evaluate_test.py   # once, after training
```

Serving. Weights are not committed, so point `MODEL_PATH` at your own, for
example `runs/detect/xray_fixed/weights/best.pt`, or copy it to `models/best.pt`:

```bash
uvicorn main:app
python demo.py
docker compose up --build   # uses models/best.pt
```

`POST /predict` takes an image upload and returns
`{"detections": [{"class", "confidence", "bbox"}], "count"}`. `GET /health` works
without weights.

## More

- [overview_architecture.md](overview_architecture.md): how the pieces fit.
- [Changelog.md](Changelog.md): every decision and result, newest first,
  including the ones that turned out to be wrong.

## License

[MIT](LICENSE). Datasets are CC BY 4.0, cited in [DATA_SOURCES.md](DATA_SOURCES.md).
