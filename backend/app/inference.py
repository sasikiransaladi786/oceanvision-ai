import os
import gc
import time

from pathlib import Path
from threading import RLock

import torch
from PIL import Image
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_REGISTRY = {
    "nano": {
        "name": "YOLO26n-seg",
        "description": "Speed-focused segmentation",
        "path": Path(
            os.getenv(
                "YOLO_MODEL_PATH",
                str(
                    BASE_DIR / "models"
                    / "oceanvision-v2-seg.pt"
                )
            )
        )
    },
    "medium": {
        "name": "YOLO26m-seg",
        "description": "Higher measured segmentation accuracy",
        "path": Path(
            os.getenv(
                "YOLO_MEDIUM_MODEL_PATH",
                str(
                    BASE_DIR / "models"
                    / "oceanvision-v3-medium-seg.pt"
                )
            )
        )
    }
}

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

DEFAULT_CONFIDENCE = 0.35
DEFAULT_MODEL = "nano"

_model = None
_active_model = None
_model_lock = RLock()


def model_status():

    with _model_lock:

        models = []

        for model_id, config in MODEL_REGISTRY.items():

            path = config["path"]

            models.append({
                "id": model_id,
                "name": config["name"],
                "description": config["description"],
                "filename": path.name,
                "available": path.is_file(),
                "loaded": (
                    _active_model == model_id
                    and _model is not None
                ),
                "size_mb": (
                    round(path.stat().st_size / 1_000_000, 2)
                    if path.is_file()
                    else None
                )
            })

        current = _active_model or DEFAULT_MODEL

        return {
            "mode": "yolo",
            "model_configured": (
                MODEL_REGISTRY[current]["path"].is_file()
            ),
            "model_loaded": _model is not None,
            "model_name": (
                MODEL_REGISTRY[current]["path"].name
            ),
            "active_model": _active_model,
            "default_model": DEFAULT_MODEL,
            "task": "segment",
            "device": DEVICE,
            "gpu": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None
            ),
            "default_confidence": DEFAULT_CONFIDENCE,
            "available_models": models
        }


def _release_model():

    global _model
    global _active_model

    _model = None
    _active_model = None

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_model(model_id=DEFAULT_MODEL):

    global _model
    global _active_model

    if model_id not in MODEL_REGISTRY:
        raise ValueError(
            f"Unsupported model: {model_id}"
        )

    if (
        _model is not None
        and _active_model == model_id
    ):
        return _model

    config = MODEL_REGISTRY[model_id]
    weights = config["path"]

    if not weights.is_file():
        raise FileNotFoundError(
            f"Model weights not found: {weights}"
        )

    # Release the previous model before switching
    _release_model()

    model = YOLO(str(weights))

    if model.task != "segment":
        raise ValueError(
            "Expected a segmentation model."
        )

    model.to(DEVICE)

    _model = model
    _active_model = model_id

    return _model


def initialize_model():

    with _model_lock:
        _load_model(DEFAULT_MODEL)


def analyze_image(
    image_path: Path,
    annotated_path: Path,
    confidence: float = DEFAULT_CONFIDENCE,
    model_id: str = DEFAULT_MODEL
):

    if not 0.0 <= confidence <= 1.0:
        raise ValueError(
            "Confidence must be between 0 and 1."
        )

    if model_id not in MODEL_REGISTRY:
        raise ValueError(
            f"Unsupported model: {model_id}"
        )

    start_time = time.perf_counter()

    with _model_lock:

        load_start = time.perf_counter()

        model = _load_model(model_id)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        model_load_ms = (
            time.perf_counter() - load_start
        ) * 1000

        prediction_start = time.perf_counter()

        results = model.predict(
            source=str(image_path),
            device=DEVICE,
            imgsz=640,
            conf=confidence,
            retina_masks=True,
            verbose=False
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        prediction_ms = (
            time.perf_counter() - prediction_start
        ) * 1000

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
                        cls_id,
                        f"class_{cls_id}"
                    )
                )

                polygon = []

                if index < len(polygons):

                    polygon = [
                        [
                            round(float(x), 1),
                            round(float(y), 1)
                        ]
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

        rgb_image = annotated_image[:, :, ::-1]

        annotated_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        Image.fromarray(rgb_image).save(
            annotated_path,
            format="JPEG",
            quality=95
        )

        inference_ms = float(
            result.speed.get("inference", 0)
        )

        preprocess_ms = float(
            result.speed.get("preprocess", 0)
        )

        postprocess_ms = float(
            result.speed.get("postprocess", 0)
        )

        del result
        del results
        del model

    processing_ms = (
        time.perf_counter() - start_time
    ) * 1000

    mean_confidence = (
        sum(
            item["confidence"]
            for item in detections
        ) / len(detections)
        if detections
        else 0.0
    )

    return {
        "mode": "yolo",
        "model_id": model_id,
        "model": MODEL_REGISTRY[model_id]["path"].name,
        "model_name": MODEL_REGISTRY[model_id]["name"],
        "device": DEVICE,
        "confidence_threshold": confidence,
        "total_detections": len(detections),
        "mean_confidence": round(mean_confidence, 4),
        "model_load_ms": round(model_load_ms, 2),
        "preprocess_ms": round(preprocess_ms, 2),
        "inference_ms": round(inference_ms, 2),
        "postprocess_ms": round(postprocess_ms, 2),
        "prediction_ms": round(prediction_ms, 2),
        "processing_ms": round(processing_ms, 2),
        "detections": detections
    }


def compare_models(
    image_path: Path,
    nano_output: Path,
    medium_output: Path,
    confidence: float = DEFAULT_CONFIDENCE
):

    start_time = time.perf_counter()

    # Run both models sequentially
    with _model_lock:

        nano_result = analyze_image(
            image_path=image_path,
            annotated_path=nano_output,
            confidence=confidence,
            model_id="nano"
        )

        medium_result = analyze_image(
            image_path=image_path,
            annotated_path=medium_output,
            confidence=confidence,
            model_id="medium"
        )

    comparison_ms = (
        time.perf_counter() - start_time
    ) * 1000

    return {
        "mode": "comparison",
        "device": DEVICE,
        "confidence_threshold": confidence,
        "nano": nano_result,
        "medium": medium_result,
        "comparison_ms": round(comparison_ms, 2),
        "detection_difference": (
            medium_result["total_detections"]
            - nano_result["total_detections"]
        )
    }