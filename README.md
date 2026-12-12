# Dental X-ray Pathology Detection

[![CI](https://github.com/LSaiko/P-XDD/actions/workflows/ci.yml/badge.svg)](https://github.com/LSaiko/P-XDD/actions/workflows/ci.yml)
![Status: in progress](https://img.shields.io/badge/status-in%20progress%20%2F%20scaffold-orange)

YOLOv8-based detector for **caries**, **calculus**, and **periapical lesions**
in dental panoramic X-rays, served over a FastAPI endpoint with CLAHE
preprocessing, plus a Gradio demo.

**Status: in progress (research prototype, not usable for diagnosis).**
Detects caries and periapical lesions on dental X-rays; calculus was dropped
because its data was colour photos. Test results on 609 X-rays with no known
duplicates in training (YOLOv8m):

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| all | 0.416 | 0.248 | **0.247** | 0.089 |
| caries | 0.452 | 0.367 | 0.366 | 0.138 |
| periapical_lesion | 0.380 | 0.129 | 0.128 | 0.040 |

Earlier, higher scores came from duplicate images in both training and testing.
Weights are not committed (`*.pt` is git-ignored); `/predict` needs a
`models/best.pt` you supply.

Full history in [Changelog.md](Changelog.md); next steps in [ROADMAP.md](ROADMAP.md).

## Quickstart

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

or with Docker:

```bash
docker compose up --build
```

## API

`POST /predict` — multipart file upload (`image/*`):

```json
{
  "detections": [
    {"class": "caries", "confidence": 0.87, "bbox": [12.0, 34.0, 88.0, 120.0]}
  ],
  "count": 1
}
```

`GET /health` — liveness check, independent of whether weights are loaded.

## Data

```bash
pip install roboflow
ROBOFLOW_API_KEY=your_key python prepare_data.py
```

Pulls and merges the Phase 1 datasets into `dataset/` in the layout
`data.yaml` expects. See [DATA_SOURCES.md](DATA_SOURCES.md) for sources,
licenses, and citations.

## Training

```bash
python build_xray.py     # deduplicated X-ray dataset (caries, periapical)
python train.py
python evaluate_test.py  # once, after training
```

## Demo

```bash
python demo.py
```

## Layout

| File | Purpose |
|---|---|
| `main.py` | FastAPI inference server (CLAHE + YOLOv8) |
| `prepare_data.py`, `DATA_SOURCES.md` | Download and merge training data |
| `train.py`, `data.yaml` | Training |
| `demo.py` | Gradio UI |
| `test_main.py` | pytest suite (YOLO mocked) |
| `Dockerfile`, `docker-compose.yml` | Container build/run |
| `ROADMAP.md` | Phased plan and scale targets |
| `WORKFLOW.md` | Dev workflow |

## License

[MIT](LICENSE)
