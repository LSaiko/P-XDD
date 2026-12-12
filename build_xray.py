"""Build the X-ray dataset: one image per original, merged labels, caries + periapical only.

- Calculus sources are colour photographs, so they are dropped.
- X-rays with no dental-xray-analysis-zfuqf file are dropped: the other source has no caries
  class, so their caries status is unknown.
- One file per original (hardlinked, no extra disk), split 80/10/10 by original (by patient where the file name has one).

Run with:  python build_xray.py     -> dataset_xray/{images,labels}/{train,val,test}
"""
import os
import re
import shutil
from collections import Counter
from pathlib import Path

from dedupe import file_key, group_images, merged_labels
from split import split_of

OUT = Path("dataset_xray")
CLASS_MAP = {0: 0, 2: 1}  # old caries, periapical_lesion -> new ids
ZFUQF = "dental-xray-analysis-zfuqf"


def pick(members, paths, merged):
    """The zfuqf file with the most labels (both classes first); None if the group has none."""
    cands = [i for i in members if paths[i].name.startswith(ZFUQF)]
    if not cands:
        return None
    return max(cands, key=lambda i: (len({b[0] for b in merged[i] if b[0] in CLASS_MAP}),
                                     sum(b[0] in CLASS_MAP for b in merged[i]), paths[i].name))


def split_key(names):
    """What must stay in one split: the patient where the file name has one, else the original."""
    for n in sorted(names):
        m = re.search(r"cropped_(.+?)_\d{4}-\d{2}-\d{2}", n)
        if m:
            return "patient_" + m.group(1)
    return min(file_key(n) for n in names)


def main():
    paths, groups, twins = group_images()
    _, merged = merged_labels(paths, twins)
    if OUT.exists():
        shutil.rmtree(OUT)
    for s in ("train", "val", "test"):
        (OUT / "images" / s).mkdir(parents=True)
        (OUT / "labels" / s).mkdir(parents=True)
    count = Counter()
    for members in groups.values():
        if "calculus" in paths[members[0]].name.split("_")[0]:
            count["dropped photo originals"] += 1
            continue
        i = pick(members, paths, merged)
        if i is None:
            count["dropped x-rays without caries labelling"] += 1
            continue
        split = split_of(split_key([paths[m].name for m in members]))
        os.link(paths[i], OUT / "images" / split / paths[i].name)
        boxes = [b for b in merged[i] if b[0] in CLASS_MAP]
        (OUT / "labels" / split / f"{paths[i].stem}.txt").write_text(
            "".join(f"{CLASS_MAP[b[0]]} {b[1]} {b[2]} {b[3]} {b[4]}\n" for b in boxes))
        count[f"{split} images"] += 1
        for c, name in ((0, "caries"), (2, "periapical")):
            count[f"{split} {name}"] += any(b[0] == c for b in boxes)
    (OUT / "data.yaml").write_text(
        f"path: {OUT.resolve().as_posix()}\ntrain: clean_train.txt\nval: images/val\n"
        "test: images/test\nnc: 2\nnames: [caries, periapical_lesion]\n")
    for k in sorted(count):
        print(k, count[k])


if __name__ == "__main__":
    main()
