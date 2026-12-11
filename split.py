"""Re-split the dataset so no original X-ray appears in more than one of train/val/test.

Roboflow exports several augmented copies of each original image; the copies share the
file-name prefix before ".rf.". Splitting by that prefix (not by file) stops copies of one
X-ray leaking from train into val/test. See Changelog.md (2026-12-11, data leakage).

Run with:  python split.py      -> writes dataset/split_{train,val,test}.txt (image paths)
"""
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

DATASET = Path("dataset")
TRAIN_PCT, VAL_PCT = 80, 10  # the remaining 10% is test


def base_name(name):
    return name.split(".rf.")[0]


def split_of(base):
    """Deterministic: the same original image always lands in the same split, on any machine."""
    v = int(hashlib.md5(base.encode()).hexdigest(), 16) % 100
    return "train" if v < TRAIN_PCT else "val" if v < TRAIN_PCT + VAL_PCT else "test"


def label_path(img):
    return img.parent.parent.parent / "labels" / img.parent.name / (img.stem + ".txt")


def make_splits(dataset=DATASET):
    out = defaultdict(list)
    for sub in ("train", "val"):  # pool the old train+val; the old split leaked
        for img in sorted((dataset / "images" / sub).glob("*.jpg")):
            out[split_of(base_name(img.name))].append(img.resolve())
    return out


if __name__ == "__main__":
    splits = make_splits()
    for name, imgs in splits.items():
        (DATASET / f"split_{name}.txt").write_text("\n".join(map(str, imgs)) + "\n")
    # sanity: no original in two splits
    owner = {}
    for name, imgs in splits.items():
        for i in imgs:
            assert owner.setdefault(base_name(i.name), name) == name
    for name in ("train", "val", "test"):
        c = Counter()
        for i in splits[name]:
            src = i.name.split("_")[0]
            lab = label_path(i)
            cls = {int(l.split()[0]) for l in lab.read_text().split("\n") if l.strip()} if lab.exists() else set()
            c[(src, "images")] += 1
            for k in cls:
                c[(src, ["caries", "calculus", "periapical"][k])] += 1
        print(name, len(splits[name]), "images")
        for k, v in sorted(c.items()):
            print("   ", k[0], k[1], v)
