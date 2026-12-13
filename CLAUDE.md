# CLAUDE.md — P-XDD

YOLOv8 detector for dental X-rays (`caries`, `periapical_lesion`). Completed learning project; not a medical device. Start with `README.md`, then `overview_architecture.md` and `Changelog.md`.

- Never invent metrics. Recorded results are in `README.md` and `Changelog.md`.
- Never commit data (`dataset*/`), weights (`*.pt`), `runs/` or `.env`. The Roboflow key comes only from `ROBOFLOW_API_KEY`.
- Declare any new evaluation protocol in `Changelog.md` before training. Record decisions there and in `overview_architecture.md`.
- `workers=0` and the `__main__` guard in `train.py` are required on Windows.
- `/health` must work without weights (`get_model` is lazy).
- Branch off `main`; CI (pytest and a Docker `/health` check) must pass.
