
import argparse

import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate OceanVision segmentation model"
    )

    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", default="test",
                        choices=["val", "test"])
    parser.add_argument("--batch", type=int, default=8)

    args = parser.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"

    model = YOLO(args.weights)

    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=640,
        batch=args.batch,
        device=device,
        plots=True,
        project="runs/OceanVision",
        name="evaluation"
    )

    for name, value in metrics.results_dict.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
