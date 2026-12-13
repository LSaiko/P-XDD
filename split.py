"""Deterministic train/val/test assignment, and the path helpers that go with it."""
import hashlib
from pathlib import Path

TRAIN_PCT, VAL_PCT = 80, 10  # the remaining 10% is test


def base_name(name):
    return name.split(".rf.")[0]


def split_of(base):
    """Deterministic: the same original image always lands in the same split, on any machine."""
    v = int(hashlib.md5(base.encode()).hexdigest(), 16) % 100
    return "train" if v < TRAIN_PCT else "val" if v < TRAIN_PCT + VAL_PCT else "test"


def label_path(img):
    return img.parent.parent.parent / "labels" / img.parent.name / (img.stem + ".txt")
