# P-XDD architecture overview

```
prepare_data.py -> dataset/ -> build_xray.py -> dataset_xray/ -> train.py -> best.pt -> main.py
 download, keep     merged     dedupe.py +       one image per    YOLOv8m              FastAPI /predict
 3 classes          sources    split.py          original X-ray
```

| File | Job |
|---|---|
| `prepare_data.py` | Downloads four datasets, remaps classes, turns polygons into boxes, drops zero-area outlines |
| `dedupe.py` | Groups files that are the same picture and merges their boxes |
| `split.py` | Deterministic 80/10/10 assignment by hash |
| `build_xray.py` | Writes the X-ray-only dataset, split by patient where known |
| `train.py` | Caries listed 3 times per epoch; starts from COCO weights |
| `evaluate_test.py` | Scores the test split, once |
| `main.py`, `demo.py` | CLAHE preprocessing, then inference |

## Hardware constraints (RTX 5060, 8 GB, Windows)

- `workers=0`: extra data-loading processes ran out of Windows paging file.
- Batch 4 at 1024px. Batch 8 spills into shared memory and is about 7x slower.
- Antivirus or VPN file scanning slows data loading; exclude the folder.
- A Windows restart ended one run; `last.pt` is saved every epoch.

## Key decisions

| Decision | Reason |
|---|---|
| Local GPU only, one run per night (`time=8`) | Project budget |
| X-ray only, calculus dropped | Calculus images were colour photos |
| Deduplicate by pixels, not names | The two X-ray sources are mostly the same scans |
| Drop X-rays without caries labelling | Their caries status is unknown |
| Test set scored once per protocol | Otherwise it becomes a second validation set |

Details and dates are in [Changelog.md](Changelog.md).
