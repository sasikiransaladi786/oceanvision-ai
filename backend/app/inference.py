
import os
import time
from pathlib import Path
from threading import Lock

import torch
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = Path(
    os.getenv(
        "YOLO_MODEL_PATH",
        str(BASE_DIR / "models" / "oceanvision-v2-seg.pt")
    )
)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DEFAULT_CONFIDENCE = 0.35

_model = None
_model_lock = Lock()


def model_status():
    return {
        "mode": "yolo",
        "model_configured": MODEL_PATH.is_file(),
        "model_loaded": _model is not None,
        "model_name": MODEL_PATH.name,
        "task": "segment",
        "device": DEVICE,
        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
        "default_confidence": DEFAULT_CONFIDENCE
    }


def _load_model():
    global _model

    if _model is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Model weights not found: {MODEL_PATH}"
            )

        model = YOLO(str(MODEL_PATH))

        if model.task != "segment":
            raise ValueError("Expected a segmentation model.")

        model.to(DEVICE)
        _model = model

    return _model


def initialize_model():
    with _model_lock:
        _load_model()


def analyze_image(
    image_path: Path,
    annotated_path: Path,
    confidence: float = DEFAULT_CONFIDENCE
):
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Confidence must be between 0 and 1.")

    start_time = time.perf_counter()

    with _model_lock:
        model = _load_model()

        results = model.predict(
            source=str(image_path),
            device=DEVICE,
            imgsz=640,
            conf=confidence,
            retina_masks=True,
            verbose=False
        )

        result = results[0]
        detections = []

        polygons = (
            result.masks.xy
            if result.masks is not None
            else []
        )

        if result.boxes is not None:
            for index, box in enumerate(result.boxes):
                cls_id = int(box.cls.item())
                score = float(box.conf.item())

                bbox = [
                    round(float(v), 1)
                    for v in box.xyxy[0].tolist()
                ]

                label = str(
                    result.names.get(
                        cls_id, f"class_{cls_id}"
                    )
                )

                polygon = []

                if index < len(polygons):
                    polygon = [
                        [round(float(x), 1),
                         round(float(y), 1)]
                        for x, y in polygons[index]
                    ]

                detections.append({
                    "label": label,
                    "confidence": round(score, 4),
                    "bbox": bbox,
                    "polygon": polygon
                })

        annotated_image = result.plot(
            masks=True,
            boxes=True,
            labels=True,
            conf=True,
            line_width=2
        )

        # Ultralytics returns BGR; PIL expects RGB.
        rgb_image = annotated_image[:, :, ::-1]

        Image.fromarray(rgb_image).save(
            annotated_path,
            format="JPEG",
            quality=95
        )

    processing_time = (
        time.perf_counter() - start_time
    ) * 1000

    return {
        "mode": "yolo",
        "model": MODEL_PATH.name,
        "device": DEVICE,
        "confidence_threshold": confidence,
        "total_detections": len(detections),
        "inference_ms": round(
            result.speed.get("inference", 0), 2
        ),
        "processing_ms": round(processing_time, 2),
        "detections": detections
    }
