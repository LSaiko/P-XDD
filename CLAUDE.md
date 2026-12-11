# CLAUDE.md — P-XDD

YOLOv8 detector for dental X-ray pathology (classes: `caries`, `calculus`, `periapical_lesion`), served by FastAPI with CLAHE preprocessing, plus a Gradio demo. Research/portfolio project; not a medical device. See `README.md`, `ROADMAP.md`, `WORKFLOW.md`, `DATA_SOURCES.md`, `Changelog.md`, `overview_architecture.md`.

## Claude role
Maintainer / experiment assistant. No runtime Claude or LLM call exists in this repo.
- NEVER invent metrics. Recorded results live in `ROADMAP.md` (Phase 2 baseline, mAP50 all 0.387; calculus 0.704, caries 0.230, periapical 0.228) and `Changelog.md`. The Phase 2b fine-tune result is **not recorded**; write `TODO` until `runs/detect/fast*/results.csv` is checked.
- NEVER commit data (`dataset/`, `dataset_raw/`), weights (`*.pt`), `runs/` or `.env` (all gitignored).
- The Roboflow key comes only from the `ROBOFLOW_API_KEY` environment variable (`prepare_data.py`); never hardcode it.

## Constraints found in code
- `workers=0` in `train.py` (Windows spawn workers exhausted the paging file) and a `if __name__ == "__main__":` guard around training.
- `batch=4` at `imgsz=1024` was measured on an 8 GB GPU; batch 8 spilled to shared memory (see comments in `train.py`).
- Fine-tune from baseline weights, not `resume=True` (resume reloads the old 1280px, full-data settings).
- `data.yaml` is used by `prepare_data.py` and the baseline; `train.py` writes its own `dataset/fast.yaml` and leaves `data.yaml` untouched. Validation set must stay identical so mAP stays comparable to 0.38.
- `/health` must work without weights: the model is lazy-loaded (`get_model`) from `MODEL_PATH` (default `models/best.pt`).
- Pydantic v2 style (`ConfigDict`, `Field(alias="class")`) in `main.py`; `pathlib.Path` in `train.py` and `prepare_data.py`. Secrets and config via `os.environ`.

## Layout
```
main.py            FastAPI: /health, /predict (CLAHE -> YOLO -> boxes)
train.py           Phase 2b fine-tune: build_train_list + YOLO.train
prepare_data.py    Roboflow download, class remap, polygon-to-box, merge to dataset/
demo.py            Gradio UI reusing main.get_model / clahe_preprocess
data.yaml          dataset config for the baseline
test_main.py, test_prepare_data.py, test_train.py   pytest, YOLO mocked, no GPU or data needed
Dockerfile, docker-compose.yml   python:3.11-slim image, ./models mounted
.github/workflows/ci.yml         pytest, then docker build + /health check
```

## Commands
```
pip install -r requirements.txt
pytest                                   # what CI runs (Python 3.11)
uvicorn main:app --reload
ROBOFLOW_API_KEY=... python prepare_data.py
python train.py
python demo.py
docker compose up --build
```
No linter is configured. Dependabot updates pip and GitHub Actions weekly.

## Workflow (from `WORKFLOW.md`)
Branch off `main`, no direct pushes; CI (pytest + docker health check) must pass; report per-class mAP50 when dropping in new weights.

## Known doc drift
`README.md` still says "scaffold only, no trained weights yet" although a Phase 2 baseline exists. The architecture doc was renamed from the misspelled `overview_archetecture.md` to `overview_architecture.md`.
