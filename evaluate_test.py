"""Score the final model on the held-out test split. Run ONCE, after training; never tune on it."""
from ultralytics import YOLO

if __name__ == "__main__":
    m = YOLO("runs/detect/xray_fixed/weights/best.pt")
    r = m.val(data="dataset_xray/data.yaml", split="test", imgsz=1024, batch=4, workers=0, name="xray_fixed_test")
    print("TEST mAP50", round(r.box.map50, 3), "mAP50-95", round(r.box.map, 3))
    for i, n in r.names.items():
        p, rc, m50, m5095 = r.box.class_result(i)
        print(f"TEST {n}: P {p:.3f} R {rc:.3f} mAP50 {m50:.3f} mAP50-95 {m5095:.3f}")
