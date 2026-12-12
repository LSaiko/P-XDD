"""Phase 3 clean retrain: pretrained YOLOv8m on the leak-free split, caries oversampled x3.

Run:  python split.py   (once, builds dataset/split_*.txt)
      python train.py
      python evaluate_test.py   (once, after training)
The protocol is declared in Changelog.md (2026-12-11, Phase 3) before the run.
"""
import random
from pathlib import Path

from split import label_path

DATASET = Path("dataset")
PRETRAINED = "yolov8m.pt"  # COCO weights: Phase 2 weights have seen the new val/test images
KEEP_EMPTY = 0.10  # keep 10% of images with no boxes so the model still sees "nothing here"
CARIES = 0
CARIES_COPIES = 3  # caries images listed 3 times per epoch (oversampling = class weighting)


def build_train_list(images, keep_empty=KEEP_EMPTY, caries_copies=CARIES_COPIES, seed=0):
    """Image paths for one epoch. Fixed seed -> same list every run."""
    rng = random.Random(seed)
    out = []
    for img in images:
        label = label_path(img)
        lines = label.read_text().split("\n") if label.exists() else []
        classes = {int(l.split()[0]) for l in lines if l.strip()}
        if not classes:
            if rng.random() < keep_empty:
                out.append(img)
            continue
        out.extend([img] * (caries_copies if CARIES in classes else 1))
    return [str(p) for p in out]


def read_list(name):
    return [Path(p) for p in (DATASET / f"split_{name}.txt").read_text().split()]


if __name__ == "__main__":
    # guard required: DataLoader workers re-import this file with spawn (default on Windows)
    from ultralytics import YOLO

    train_list = build_train_list(read_list("train"))
    (DATASET / "clean_train.txt").write_text("\n".join(train_list) + "\n")
    (DATASET / "clean.yaml").write_text(
        f"path: {DATASET.resolve().as_posix()}\n"
        "train: clean_train.txt\n"
        "val: split_val.txt\n"
        "test: split_test.txt\n"  # declared here, only read by evaluate_test.py
        "nc: 3\n"
        "names: [caries, calculus, periapical_lesion]\n"
    )
    print(f"train list: {len(train_list)} entries")
    YOLO(PRETRAINED).train(
        data=str(DATASET / "clean.yaml"),
        imgsz=1024,
        batch=4,  # 8 GB GPU: batch 8 at 1024 spills to shared memory and runs ~7x slower
        workers=0,  # Windows paging file
        cache="disk",
        time=8,  # hours; ultralytics also stretches the LR schedule to fit this budget
        epochs=100,  # upper bound, `time` ends it first
        patience=20,
        name="clean",
    )
