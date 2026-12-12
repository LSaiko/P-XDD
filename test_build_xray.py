from build_xray import split_key


def test_split_key_groups_visits_of_one_patient():
    a = split_key(["dental-xray-analysis-zfuqf_cropped_A-B_2023-10-20154248_1_png.rf.1.jpg"])
    b = split_key(["kaggle-periapical_truth-perrh_cropped_A-B_2023-10-26163722_1_png.rf.2.jpg"])
    assert a == b == "patient_A-B"
    c = split_key(["dental-xray-analysis-zfuqf_3884_png.rf.1.jpg"])
    assert c == split_key(["kaggle-periapical_truth-perrh_3884_png.rf.2.jpg"]) == "xray_3884_png"
