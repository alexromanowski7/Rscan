import os
import torch
from pathlib import Path

os.environ["YOLO_CONFIG_DIR"] = str(Path.home() / ".config" / "Ultralytics")

from ultralytics import YOLO


def main():
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Używane urządzenie: {torch.cuda.get_device_name(device) if device == 0 else 'CPU'}")

    model = YOLO("yolo26m.pt")
    results = model.train(
        data="rdd2022.yaml",
        epochs=150,
        imgsz=1280,
        device=device,
        workers=8,
        patience=10,
        save=True,
        save_period=10,
        name="rdd_exp1",
    )

    print("Trening ukończony. Walidacja najlepszego checkpointu...")
    best_model = YOLO("road_damage_yolo26/rdd_exp1/weights/best.pt")
    metrics = best_model.val(data="rdd2022.yaml", split="val")

    print(f"mAP50-95: {metrics.box.map}")
    print(f"mAP50:    {metrics.box.map50}")


if __name__ == "__main__":
    main()
