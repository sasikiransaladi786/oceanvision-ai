
import argparse

import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(
        description="Train OceanVision fish segmentation model"
    )

    parser.add_argument("--data", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--project", default="runs/OceanVision")

    args = parser.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"

    model = YOLO("yolo26n-seg.pt")

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=2,
        device=device,
        patience=20,
        optimizer="auto",
        pretrained=True,
        amp=torch.cuda.is_available(),
        seed=42,
        project=args.project,
        name="fish-segmentation-v2",
        plots=True,
        save=True,
        save_period=10
    )


if __name__ == "__main__":
    main()
