import gc
import time
import torch
import numpy as np

from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

MODELS = {
    "YOLO26n-seg": (
        BASE_DIR / "models/oceanvision-v2-seg.pt"
    ),
    "YOLO26m-seg": (
        BASE_DIR / "models/oceanvision-v3-medium-seg.pt"
    )
}

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")

DEVICE = 0
WARMUP_RUNS = 5
TEST_RUNS = 20

print("=" * 60)
print("OCEANVISION AI V3 - LOCAL GPU TEST")
print("=" * 60)

print("GPU:", torch.cuda.get_device_name(0))

print(
    "Total VRAM:",
    round(
        torch.cuda.get_device_properties(0).total_memory
        / 1024**3, 2
    ),
    "GiB"
)

# Synthetic image for GPU compatibility testing
rng = np.random.default_rng(42)

image = rng.integers(
    0, 256,
    size=(640, 640, 3),
    dtype=np.uint8
)

for name, weights in MODELS.items():

    print("\n" + "=" * 60)
    print("TESTING:", name)
    print("=" * 60)

    if not weights.exists():
        print("Model weights missing:", weights)
        continue

    gc.collect()
    torch.cuda.empty_cache()

    model = None
    result = None

    try:
        model = YOLO(str(weights))

        settings = {
            "source": image,
            "device": DEVICE,
            "imgsz": 640,
            "conf": 0.35,
            "retina_masks": True,
            "verbose": False,
            "half": False
        }

        print("Model loaded successfully")
        print("Warming up GPU...")

        for _ in range(WARMUP_RUNS):
            result = model.predict(**settings)
            del result
            result = None

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        inference_times = []
        pipeline_times = []

        for _ in range(TEST_RUNS):

            torch.cuda.synchronize()
            start = time.perf_counter()

            result = model.predict(**settings)

            torch.cuda.synchronize()

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            pipeline_times.append(elapsed)

            inference_times.append(
                result[0].speed["inference"]
            )

            del result
            result = None

        print("Task:", model.task)

        print(
            "Mean inference:",
            round(np.mean(inference_times), 2),
            "ms"
        )

        print(
            "Median inference:",
            round(np.median(inference_times), 2),
            "ms"
        )

        print(
            "P95 inference:",
            round(
                np.percentile(inference_times, 95), 2
            ),
            "ms"
        )

        print(
            "Mean pipeline:",
            round(np.mean(pipeline_times), 2),
            "ms"
        )

        print(
            "Peak GPU allocated:",
            round(
                torch.cuda.max_memory_allocated()
                / 1024**3, 3
            ),
            "GiB"
        )

        print(
            "Peak GPU reserved:",
            round(
                torch.cuda.max_memory_reserved()
                / 1024**3, 3
            ),
            "GiB"
        )

        print("STATUS: SUCCESS")

    except Exception as error:
        print("STATUS: FAILED")
        print("Error:", str(error))

    finally:
        del result
        del model

        gc.collect()
        torch.cuda.empty_cache()

print("\n" + "=" * 60)
print("LOCAL GPU TEST COMPLETED")
print("=" * 60)