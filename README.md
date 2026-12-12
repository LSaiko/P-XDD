# Dental X-ray Pathology Detection

[![CI](https://github.com/LSaiko/P-XDD/actions/workflows/ci.yml/badge.svg)](https://github.com/LSaiko/P-XDD/actions/workflows/ci.yml)
![Status: in progress](https://img.shields.io/badge/status-in%20progress%20%2F%20scaffold-orange)

YOLOv8-based detector for **caries**, **calculus**, and **periapical lesions**
in dental panoramic X-rays, served over a FastAPI endpoint with CLAHE
preprocessing, plus a Gradio demo.

**Status: in progress.** Trained locally on an RTX 5060, but weights are not
committed (`*.pt` is git-ignored), so `/predict` needs a `models/best.pt` you
supply. Current best model, scored on the validation set. **Caries and periapical
scores are inflated** (about half of the validation images are copies of training
images); only calculus is trustworthy. See Changelog.md:

| Class | mAP50 |
|---|---|
| all | 0.488 |
| caries | 0.325 |
| calculus | 0.737 |
| periapical_lesion | 0.401 |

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
python train.py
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
