from pathlib import Path

from split import base_name, split_of
from train import build_train_list


def test_build_train_list(tmp_path):
    imgs, labels = tmp_path / "images" / "train", tmp_path / "labels" / "train"
    imgs.mkdir(parents=True)
    labels.mkdir(parents=True)
    paths = []
    for i in range(100):  # 100 empty background images, no label file
        paths.append(imgs / f"bg{i}.jpg")
    for name, label in {"calc.jpg": "1 0.5 0.5 0.1 0.1", "car.jpg": "0 0.5 0.5 0.1 0.1",
                        "per.jpg": "2 0.5 0.5 0.1 0.1"}.items():
        paths.append(imgs / name)
        (labels / name.replace(".jpg", ".txt")).write_text(label + "\n")

    out = [Path(p).name for p in build_train_list(paths, keep_empty=0.1)]
    assert out.count("calc.jpg") == 1 and out.count("per.jpg") == 1
    assert out.count("car.jpg") == 3  # caries oversampled x3
    assert 3 <= sum(n.startswith("bg") for n in out) <= 20  # ~10% of 100
    assert out == [Path(p).name for p in build_train_list(paths, keep_empty=0.1)]  # deterministic


def test_split_keeps_augmented_copies_together():
    a = "src_x-1-_jpg.rf.aaa.jpg"
    b = "src_x-1-_jpg.rf.bbb.jpg"  # augmented copy of the same original
    assert base_name(a) == base_name(b)
    assert split_of(base_name(a)) == split_of(base_name(b))
    sizes = [split_of(f"img{i}") for i in range(1000)]
    assert 700 < sizes.count("train") < 900 and sizes.count("test") > 50
