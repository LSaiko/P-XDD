from dedupe import merge_boxes


def test_merge_boxes():
    a = (0, 0.5, 0.5, 0.2, 0.2)
    near = (0, 0.51, 0.5, 0.2, 0.2)  # same lesion, labelled twice
    other_class = (2, 0.5, 0.5, 0.2, 0.2)
    far = (0, 0.1, 0.1, 0.05, 0.05)
    assert merge_boxes([[a], [near, other_class, far]]) == [a, other_class, far]
