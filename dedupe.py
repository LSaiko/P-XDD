"""Group duplicate images by content and merge their labels. Read-only on the dataset.

Two files belong to one "original" if they share the name before ".rf." (Roboflow augmented
copies) or their pixels match (same picture under another name). Run:  python dedupe.py
Writes dataset/groups.json {path: group id} and prints counts.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from split import base_name, label_path

DATASET = Path("dataset")
NAMES = ["caries", "calculus", "periapical_lesion"]
MAX_DIFF = 3.0  # mean grey-level difference (0-255) at 64x64 to call two files the same picture


def file_key(name):
    """Name that identifies the original: X-ray ids are shared by zfuqf and kaggle."""
    base = base_name(name)
    src, _, rest = base.partition("_")
    if "calculus" in src:
        return base
    return "xray_" + rest.removeprefix("truth-perrh_")


def find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def read_boxes(img):
    lab = label_path(img)
    if not lab.exists():
        return []
    return [(int(f[0]), *map(float, f[1:5])) for f in (l.split() for l in lab.read_text().split("\n")) if f]


def iou(a, b):
    def corners(x):
        return x[1] - x[3] / 2, x[2] - x[4] / 2, x[1] + x[3] / 2, x[2] + x[4] / 2
    ax0, ay0, ax1, ay1 = corners(a)
    bx0, by0, bx1, by1 = corners(b)
    inter = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    union = a[3] * a[4] + b[3] * b[4] - inter
    return inter / union if union else 0.0


def merge_boxes(box_lists):
    """Union of boxes from pixel-identical files; same class with IoU > 0.5 counts once."""
    out = []
    for boxes in box_lists:
        for b in boxes:
            if not any(b[0] == o[0] and iou(b, o) > 0.5 for o in out):
                out.append(b)
    return out


def group_images():
    """Return (paths, groups {id: [index]}, twins [(i, j)]) for every image in train+val."""
    paths = sorted(p for s in ("train", "val") for p in (DATASET / "images" / s).glob("*.jpg"))
    small = np.stack([np.asarray(Image.open(p).convert("L").resize((64, 64)), np.float32) for p in paths])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    big = torch.from_numpy(small.reshape(len(paths), -1)).to(dev)
    tiny = torch.from_numpy(small.reshape(len(paths), 16, 4, 16, 4).mean((2, 4)).reshape(len(paths), -1)).to(dev)

    twins = []  # pairs of files with matching pixels
    for start in range(0, len(paths), 512):
        d = torch.cdist(tiny[start:start + 512], tiny, p=1) / tiny.shape[1]  # cheap first pass
        i, j = torch.nonzero(d < MAX_DIFF, as_tuple=True)
        i = i + start
        keep = j > i
        i, j = i[keep], j[keep]
        for k in range(0, len(i), 4096):  # confirm at 64x64
            ii, jj = i[k:k + 4096], j[k:k + 4096]
            ok = (big[ii] - big[jj]).abs().mean(1) < MAX_DIFF
            twins += list(zip(ii[ok].tolist(), jj[ok].tolist()))

    parent = list(range(len(paths)))
    first = {}
    for idx, p in enumerate(paths):
        parent[find(parent, idx)] = find(parent, first.setdefault(file_key(p.name), idx))
    for a, b in twins:
        parent[find(parent, a)] = find(parent, b)
    groups = defaultdict(list)
    for idx in range(len(paths)):
        groups[find(parent, idx)].append(idx)

    return paths, groups, twins


def merged_labels(paths, twins):
    """Boxes per file, merged with the boxes of its pixel-identical twins."""
    boxes = [read_boxes(p) for p in paths]
    nbrs = defaultdict(list)
    for a, b in twins:
        nbrs[a].append(b)
        nbrs[b].append(a)
    return boxes, [merge_boxes([boxes[i]] + [boxes[j] for j in nbrs[i]]) for i in range(len(paths))]


def main():
    paths, groups, twins = group_images()
    boxes, merged = merged_labels(paths, twins)
    conflicts = sum(sorted(x[0] for x in boxes[a]) != sorted(x[0] for x in boxes[b])
                    for a, b in twins if paths[a].name.split("_")[0] != paths[b].name.split("_")[0])
    originals, instances = Counter(), Counter()
    for members in groups.values():
        src = "photos" if "calculus" in paths[members[0]].name.split("_")[0] else "xray"
        originals[src] += 1
        for c in range(3):
            n = max(sum(b[0] == c for b in merged[i]) for i in members)  # one copy, not every augmentation
            if n:
                originals[NAMES[c]] += 1
                instances[NAMES[c]] += n

    (DATASET / "groups.json").write_text(json.dumps(
        {str(paths[i].resolve()): g for g, members in enumerate(groups.values()) for i in members}))
    print("files", len(paths), "-> unique originals", len(groups), "(photos", originals["photos"], "x-ray", originals["xray"], ")")
    print("pixel-matching pairs", len(twins), "| cross-source pairs with different labels", conflicts)
    sizes = sorted((len(m) for m in groups.values()), reverse=True)
    print("largest groups", sizes[:8], "median", sizes[len(sizes) // 2])
    for n in NAMES:
        print(n, "originals", originals[n], "boxes", instances[n],
              "| raw files", sum(any(b[0] == NAMES.index(n) for b in bs) for bs in boxes))


if __name__ == "__main__":
    main()
