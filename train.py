"""Phase 2b training: fine-tune the baseline on a smaller, rebalanced image list.

Run with:  python train.py
See Changelog.md and overview_architecture.md for why each setting is what it is.
"""
import random
from pathlib import Path

DATASET = Path("dataset")
BASELINE_WEIGHTS = "runs/detect/train9/weights/best.pt"  # the 30-epoch, mAP50 0.38 run
KEEP_EMPTY = 0.10  # keep 10% of images that have no boxes, so the model still sees "nothing here"
CARIES, PERIAPICAL = 0, 2
PERIAPICAL_VAL_SOURCE = "dental-xray-analysis-zfuqf"  # the only periapical source that is also in val


def build_train_list(images_dir, labels_dir, keep_empty=KEEP_EMPTY, seed=0):
    """Return the list of training image paths, one line per time the model should see it.

    - Every image with at least one box is kept.
    - Only `keep_empty` of the empty (background) images are kept.
    - Caries images, and periapical images from the source that val uses, are listed twice
      (oversampling: the model sees them twice per epoch).
    """
    rng = random.Random(seed)  # fixed seed -> the same list every run, so runs are comparable
    out = []
    for img in sorted(Path(images_dir).iterdir()):
        label = Path(labels_dir) / (img.stem + ".txt")
        lines = label.read_text().split("\n") if label.exists() else []
        classes = {int(l.split()[0]) for l in lines if l.strip()}
        if not classes:
            if rng.random() < keep_empty:
                out.append(img)
            continue
        out.append(img)
        weak = CARIES in classes or (
            PERIAPICAL in classes and img.name.startswith(PERIAPICAL_VAL_SOURCE)
        )
        if weak:
            out.append(img)  # ponytail: plain 2x duplicate; tune the multiplier if one class overfits
    return [str(p.resolve()) for p in out]


if __name__ == "__main__":
    # guard required: DataLoader workers re-import this file with spawn (default on Windows)
    from ultralytics import YOLO

    train_list = build_train_list(DATASET / "images/train", DATASET / "labels/train")
    (DATASET / "train_fast.txt").write_text("\n".join(train_list) + "\n")
    # A separate yaml so data.yaml (used by the baseline and prepare_data.py) stays untouched.
    # val is identical to the baseline's, so the new mAP is directly comparable to 0.38.
    (DATASET / "fast.yaml").write_text(
        f"path: {DATASET.resolve().as_posix()}\n"
        "train: train_fast.txt\n"
        "val: images/val\n"
        "nc: 3\n"
        "names: [caries, calculus, periapical_lesion]\n"
    )
    print(f"train list: {len(train_list)} entries (was 24548 images)")

    # Fine-tune (start from the baseline's learned weights), NOT resume=True:
    # resume would reload the old 1280px / full-data settings.
    model = YOLO(BASELINE_WEIGHTS)
    model.train(
        data=str(DATASET / "fast.yaml"),
        imgsz=1024,  # most images are 800x800 or 640x640, so 1280 was upscaling them; ~36% fewer pixels
        batch=4,  # measured at 1024: 4 uses ~4.3 GB at 15 img/s; 8 hits 7.8 GB, spills to shared memory
                  # and runs ~7x slower. Set directly, don't let autobatch cascade (it fragments on OOM)
        workers=0,  # any >0 spawn workers exhausted the Windows paging file reloading torch+CUDA per worker
        cache="disk",  # decode each JPEG once into a .npy (~20 GB, gitignored); first epoch is slower
        time=8,  # hard stop after 8 hours (overnight), whatever epoch it is on
        epochs=40,  # upper bound; `time` and `patience` usually end it first
        patience=10,  # stop if val mAP hasn't improved for 10 epochs
        name="fast",  # results go to runs/detect/fast*
    )
