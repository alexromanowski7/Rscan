import os
import argparse
import torch
from pathlib import Path

os.environ["YOLO_CONFIG_DIR"] = str(Path.home() / ".config" / "Ultralytics")

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--name", default="rdd_seg_exp1")
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Używane urządzenie: {torch.cuda.get_device_name(device) if device != 'cpu' else 'CPU'}")

    model = YOLO("weights/yolo26m-seg.pt")
    results = model.train(
        data="rdd2022_seg.yaml",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=8,
        patience=15,
        save=True,
        save_period=10,
        name=args.name,
        overlap_mask=True,
        mask_ratio=4,
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    print(f"Trening ukończony. Walidacja: {best}")
    metrics = YOLO(str(best)).val(data="rdd2022_seg.yaml", split="val", imgsz=args.imgsz, device=device)

    print(f"Box  mAP50-95: {metrics.box.map:.4f}   mAP50: {metrics.box.map50:.4f}")
    print(f"Mask mAP50-95: {metrics.seg.map:.4f}   mAP50: {metrics.seg.map50:.4f}")


if __name__ == "__main__":
    main()
