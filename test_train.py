from pathlib import Path

from train import build_train_list


def test_build_train_list(tmp_path):
    imgs, labels = tmp_path / "images", tmp_path / "labels"
    imgs.mkdir()
    labels.mkdir()
    for i in range(100):  # 100 empty background images, no label file
        (imgs / f"bg{i}.jpg").write_bytes(b"x")
    files = {
        "src_calculus.jpg": "1 0.5 0.5 0.1 0.1",
        "src_caries.jpg": "0 0.5 0.5 0.1 0.1",
        "kaggle-periapical_a.jpg": "2 0.5 0.5 0.1 0.1",
        "dental-xray-analysis-zfuqf_a.jpg": "2 0.5 0.5 0.1 0.1",
    }
    for name, label in files.items():
        (imgs / name).write_bytes(b"x")
        (labels / name.replace(".jpg", ".txt")).write_text(label + "\n")

    out = [Path(p).name for p in build_train_list(imgs, labels, keep_empty=0.1)]

    assert out.count("src_calculus.jpg") == 1
    assert out.count("src_caries.jpg") == 2  # weak class -> oversampled
    assert out.count("kaggle-periapical_a.jpg") == 1  # train-only source, not oversampled
    assert out.count("dental-xray-analysis-zfuqf_a.jpg") == 2  # matches val source
    empties = sum(n.startswith("bg") for n in out)
    assert 3 <= empties <= 20  # ~10% of 100
    assert out == [Path(p).name for p in build_train_list(imgs, labels, keep_empty=0.1)]  # deterministic
