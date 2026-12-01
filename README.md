
# OceanVision AI — V3

### GPU-Accelerated Underwater Instance Segmentation & Model Benchmarking

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO26-Nano%20%7C%20Medium-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-black?logo=next.js)
![CUDA](https://img.shields.io/badge/NVIDIA-CUDA-76B900?logo=nvidia)
![License](https://img.shields.io/badge/License-AGPL--3.0-blue)

## Overview

OceanVision AI is an end-to-end computer vision platform
for detecting and segmenting fish in underwater imagery.

The project combines custom-trained deep learning models,
GPU-accelerated inference, REST APIs, persistent observation
storage and an interactive monitoring dashboard.

Version 3 introduces a dual-model inference engine using
YOLO26n-seg and YOLO26m-seg, enabling direct comparison of
segmentation performance, training duration, inference latency
and hardware requirements.

The objective is to investigate practical trade-offs between
model accuracy and computational efficiency for marine
computer vision applications.

## Key Findings

- Medium improved mask mAP@50-95 from 29.37% to 34.19%,
  representing a 16.43% relative improvement.
- Medium improved bounding-box mAP@50-95 by 7.11 percentage points.
- Medium required approximately 48.2% more training time.
- Nano retained higher segmentation precision.
- Both models successfully executed on an NVIDIA GTX 1650
  with 4 GB VRAM under synthetic-image benchmark conditions.
- Nano achieved lower inference latency and a substantially
  smaller checkpoint size.

## Application Preview

### V3 Monitoring Dashboard

![V3 Dashboard](screenshots/v3-dashboard.png)

### Side-by-Side Model Comparison

![Model Comparison](screenshots/v3-comparison.png)

### Held-Out Model Evaluation

![Model Evaluation](screenshots/v3-evaluation.png)

### Training and Hardware Benchmarks

![Hardware Benchmarks](screenshots/v3-benchmarks.png)

## Key Features

- Custom-trained YOLO26 Nano and Medium segmentation models.
- Dynamic model selection.
- Side-by-side inference on the same underwater image.
- Configurable confidence threshold.
- Bounding boxes and individual segmentation masks.
- Automatic CUDA device selection with CPU fallback.
- Sequential model loading to reduce GPU memory requirements.
- Thread-safe model access.
- Model loading, inference and processing time reporting.
- Dynamic model evaluation and hardware benchmark dashboard.
- Persistent model-specific analysis history using SQLite.
- CSV export for downstream analysis.
- Responsive Next.js frontend.
- Interactive REST API documentation using Swagger UI.

## Model Selection

| Mode | Model | Intended Use |
|---|---|---|
| Nano | YOLO26n-seg | Latency-sensitive inference |
| Medium | YOLO26m-seg | Higher measured segmentation mAP and recall |
| Compare | Both models | Model evaluation and experimentation |

The appropriate model depends on latency requirements,
available hardware and acceptable detection performance.

## System Architecture

```mermaid
flowchart TD
    A[Underwater Image] --> B[Next.js Dashboard]
    B --> C[FastAPI Backend]
    C --> D[Image Validation]
    D --> E[Model Selection Engine]
    E --> F[YOLO26n-seg]
    E --> G[YOLO26m-seg]
    F --> H[PyTorch CUDA or CPU]
    G --> H
    H --> I[Bounding Boxes and Masks]
    I --> J[Annotated Images]
    I --> K[SQLite Database]
    J --> L[Comparison Dashboard]
    K --> L
    K --> M[CSV Export]
    N[Benchmark CSV and JSON Files] --> C
    C --> O[Model Performance Laboratory]
```

Models are loaded sequentially rather than maintaining both
models in GPU memory simultaneously.

## Technology Stack

| Layer | Technology |
|---|---|
| Computer Vision | YOLO26n-seg, YOLO26m-seg |
| Deep Learning | PyTorch, Ultralytics |
| GPU Acceleration | NVIDIA CUDA |
| Image Processing | OpenCV, Pillow, NumPy |
| Backend | FastAPI, Uvicorn |
| Frontend | Next.js, React, TypeScript |
| Database | SQLite |
| Training Environment | Google Colab, Tesla T4 |
| Local GPU | NVIDIA GTX 1650, 4 GB |
| Benchmark Storage | CSV and JSON |

## Machine Learning Development

### V1 — Object Detection Baseline

The initial experiment used YOLO26n object detection.

Dataset inspection revealed substantial class imbalance,
with several species classes absent from the training split.

The dataset also contained an artifact-related class named
`taca`.

These observations motivated a revised data preparation
strategy and a single-class segmentation approach.

### V2 — Fish Instance Segmentation

Fish-related annotations were consolidated into a single
`fish` class, while artifact annotations were removed.

A pretrained YOLO26n-seg model was fine-tuned using the
cleaned dataset to predict individual fish instances and
their segmentation masks.

### V3 — Comparative Model Engineering

A pretrained YOLO26m-seg model was fine-tuned using the
same dataset preparation procedure and split sizes.

Both models were evaluated on the held-out test split.

Additional experiments investigated:

- Training duration.
- Segmentation and bounding-box performance.
- Checkpoint size.
- Single-image inference latency.
- GPU memory consumption.
- Local hardware feasibility.
- Integration into a shared full-stack application.

## Dataset

Source: Peixos Fish, Roboflow 100 benchmark.

| Split | Images | Fish Annotations |
|---|---:|---:|
| Training | 783 | 8,498 |
| Validation | 255 | 2,459 |
| Testing | 118 | 317 |
| Total | 1,156 | 11,274 |

### Dataset Preparation

- Inspected class distributions and annotation formats.
- Identified substantial class imbalance.
- Consolidated classes 0-10 into a single fish class.
- Removed 697 artifact annotations.
- Preserved the original dataset splits.
- Preserved segmentation polygons.
- Generated a single-class YOLO dataset configuration.

Further annotation quality and split-independence auditing
is recommended.

## Training Configuration

| Parameter | Nano | Medium |
|---|---|---|
| Base Model | YOLO26n-seg | YOLO26m-seg |
| Completed Epochs | 100 | 100 |
| Image Size | 640 | 640 |
| Batch Size | 8 | 8 |
| Optimizer | Auto | Auto |
| Early Stopping Patience | 20 | 20 |
| Mixed Precision | Enabled | Enabled |
| Random Seed | 42 | 42 |
| Training GPU | Tesla T4 | Tesla T4 |

Both models used transfer learning from pretrained weights.

## Held-Out Test Evaluation

Evaluation was performed on 118 test images containing
317 fish annotations.

### Segmentation Performance

| Metric | Nano | Medium |
|---|---:|---:|
| Mask Precision | 92.03% | 90.08% |
| Mask Recall | 54.62% | 59.94% |
| Mask mAP@50 | 63.65% | 66.62% |
| Mask mAP@50-95 | 29.37% | 34.19% |

### Bounding-Box Performance

| Metric | Nano | Medium |
|---|---:|---:|
| Box Precision | 79.74% | 84.59% |
| Box Recall | 60.88% | 67.54% |
| Box mAP@50 | 67.26% | 75.79% |
| Box mAP@50-95 | 36.40% | 43.51% |

### Interpretation

Medium achieved higher overall segmentation mAP,
bounding-box mAP and recall.

Mask mAP@50-95 improved by 4.82 percentage points,
equivalent to approximately 16.43% relative improvement.

However, Nano achieved higher mask precision.

These metrics describe performance on the available test
dataset and do not establish guaranteed accuracy on
independent underwater footage.

## Training Time and Model Complexity

| Metric | Nano | Medium |
|---|---:|---:|
| Training Duration | 77.75 min | 115.24 min |
| Average Epoch Duration | 46.65 s | 69.14 s |
| Completed Epochs | 100 | 100 |
| Fused Parameters | 2.70M | 23.51M |
| Fused GFLOPs | 9.1 | 121.4 |
| Checkpoint Size | 6.62 MB | 54.49 MB |

Medium required approximately:

- 48.2% more training time.
- 8.69 times as many fused model parameters.
- 8.23 times the checkpoint storage.

Training duration was extracted from the recorded
training results.

Training-time GPU allocator measurements were available
for Medium but not recorded for Nano.

## Cloud GPU Benchmark — NVIDIA Tesla T4

### Benchmark Methodology

- 50 selected test images.
- Identical image subset for both models.
- Three measured repetitions per image.
- 150 measured predictions per model.
- Batch size: 1.
- Image size: 640.
- Confidence threshold: 0.35.
- Warm-up runs before measurement.
- CUDA synchronization around prediction calls.
- Sequential model benchmarking.

### Results

| Metric | Nano | Medium |
|---|---:|---:|
| Mean Inference | 14.84 ms | 33.95 ms |
| Median Inference | 14.24 ms | 34.11 ms |
| P95 Inference | 21.11 ms | 34.89 ms |
| Mean Prediction Pipeline | 21.94 ms | 40.42 ms |
| P95 Prediction Pipeline | 29.67 ms | 41.44 ms |
| Estimated Images/s | 45.58 | 24.74 |
| Peak GPU Allocated | 0.112 GiB | 0.269 GiB |
| Peak GPU Reserved | 0.137 GiB | 0.305 GiB |

Medium required approximately 2.29 times the mean
model inference latency of Nano.

Estimated throughput is calculated from prediction
pipeline duration and is not measured video FPS.

## Local GPU Feasibility — NVIDIA GTX 1650

Both models were tested on a Windows machine equipped
with an NVIDIA GTX 1650 and 4 GB VRAM.

### Benchmark Configuration

- Synthetic 640 x 640 image.
- Batch size: 1.
- Five warm-up runs.
- Twenty measured predictions per model.
- CUDA-enabled PyTorch.
- Sequential model loading.

### Results

| Metric | Nano | Medium |
|---|---:|---:|
| Mean Inference | 16.93 ms | 58.00 ms |
| Median Inference | 16.13 ms | 57.97 ms |
| P95 Inference | 20.62 ms | 58.29 ms |
| Mean Prediction Pipeline | 20.10 ms | 61.74 ms |
| Peak GPU Allocated | 0.087 GiB | 0.232 GiB |
| Peak GPU Reserved | 0.107 GiB | 0.266 GiB |
| Execution Status | Successful | Successful |

Both models were executable on the tested local GPU.

The synthetic benchmark demonstrates basic hardware
feasibility rather than representative underwater
production performance.

GPU memory measurements represent PyTorch allocator
statistics, not total GPU memory consumption.

Cloud and local GPU results should not be directly
compared because their input workloads differ.

## Engineering Trade-Offs

| Requirement | Preferred Candidate |
|---|---|
| Lower inference latency | Nano |
| Smaller checkpoint | Nano |
| Lower measured GPU allocation | Nano |
| Higher mask precision | Nano |
| Higher mask recall | Medium |
| Higher segmentation mAP | Medium |
| Higher bounding-box mAP | Medium |

Nano is a suitable candidate for latency-sensitive
applications, while Medium offers improved measured
detection and segmentation performance.

Production model selection requires representative
deployment data and application-specific requirements.

## Repository Structure

```text
oceanvision-ai/
|-- backend/
|   |-- app/
|   |   |-- __init__.py
|   |   |-- db.py
|   |   |-- inference.py
|   |   `-- main.py
|   |-- models/
|   |-- test_models_v3.py
|   `-- requirements.txt
|-- frontend/
|   |-- app/
|   |   |-- globals.css
|   |   |-- layout.tsx
|   |   `-- page.tsx
|   |-- global.d.ts
|   |-- package.json
|   `-- tsconfig.json
|-- benchmarks/
|   |-- model_comparison.csv
|   |-- model_comparison.json
|   |-- training_comparison.csv
|   |-- single_image_gpu_benchmark.csv
|   |-- single_image_gpu_benchmark.json
|   `-- local_gpu_benchmark.csv
|-- training/
|   |-- prepare_dataset.py
|   |-- train.py
|   `-- evaluate.py
|-- screenshots/
|-- .gitignore
|-- LICENSE
`-- README.md
```

## Local Installation

### Prerequisites

- Python 3.14.7 (tested local version).
- Node.js and npm.
- Git.
- Compatible model checkpoints.
- NVIDIA GPU and compatible driver (optional).

### 1. Clone the Repository

```powershell
git clone https://github.com/sasikiransaladi786/oceanvision-ai.git
cd oceanvision-ai
```

### 2. Backend Setup

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

For CPU inference:

```powershell
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
```

For NVIDIA CUDA inference, the tested Windows
configuration is:

```powershell
python -m pip install torch==2.14.1+cu126 torchvision==0.29.1+cu126 --index-url https://download.pytorch.org/whl/cu126
```

Install the remaining dependencies:

```powershell
python -m pip install -r requirements.txt
```

Verify CUDA availability:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

CUDA is optional. The application can select CPU
inference when CUDA is unavailable.

### 3. Download Model Checkpoints

Model weights are distributed separately through
GitHub Releases.

- [Nano checkpoint — V2.0.0](https://github.com/sasikiransaladi786/oceanvision-ai/releases/download/v2.0.0/oceanvision-v2-seg.pt)
- [GitHub Releases](https://github.com/sasikiransaladi786/oceanvision-ai/releases)

Download the Nano and Medium checkpoints and place
them in the following directory:

```text
backend/models/
|-- oceanvision-v2-seg.pt
`-- oceanvision-v3-medium-seg.pt
```

Both checkpoints are required for comparison mode.

The default Nano checkpoint is required at backend startup.

Alternatively, configure custom checkpoint locations:

```powershell
$env:YOLO_MODEL_PATH="C:\path\to\nano.pt"
$env:YOLO_MEDIUM_MODEL_PATH="C:\path\to\medium.pt"
```

Only load trusted model checkpoints.

### 4. Start the Backend

From the backend directory:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

API documentation:

http://localhost:8000/docs

Health endpoint:

http://localhost:8000/health

### 5. Start the Frontend

Open another terminal from the repository root:

```powershell
cd frontend
npm ci
npm run dev
```

Open:

http://localhost:3000

### 6. Production Build

```powershell
npx tsc --noEmit
npm run build
npm run start
```

This creates a local production-mode frontend build.
It does not constitute a secured public deployment.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Service and model status |
| GET | `/api/models` | Available models |
| POST | `/api/analyze` | Single-model segmentation |
| POST | `/api/compare` | Dual-model comparison |
| GET | `/api/image/{id}` | Annotated image |
| GET | `/api/history` | Analysis history |
| GET | `/api/summary` | Aggregate statistics |
| GET | `/api/benchmarks` | Evaluation and hardware benchmarks |
| GET | `/api/export.csv` | CSV export |

### Single-Model Analysis

The endpoint accepts multipart form data:

| Field | Description |
|---|---|
| file | JPG, PNG or WEBP image |
| confidence | Detection confidence threshold |
| model_id | nano or medium |

Example:

```powershell
curl.exe -X POST "http://localhost:8000/api/analyze" -F "file=@fish.jpg" -F "confidence=0.35" -F "model_id=medium"
```

### Dual-Model Comparison

```powershell
curl.exe -X POST "http://localhost:8000/api/compare" -F "file=@fish.jpg" -F "confidence=0.35"
```

The response contains both model results, annotated
image references, timing measurements and comparison
statistics.

### Benchmark API

```powershell
Invoke-RestMethod http://localhost:8000/api/benchmarks
```

Benchmark data is loaded from the repository's
CSV and JSON files.

## Reproducing the Training Pipeline

Download the original dataset:

https://huggingface.co/datasets/LibreYOLO/peixos-fish

Extract it into `datasets/peixos-fish`, preserving the
original train, valid and test directories.

Activate the backend Python environment and execute
the following commands from the repository root.

### Prepare the Dataset

```powershell
python training/prepare_dataset.py --source datasets/peixos-fish --target datasets/oceanvision-fish-v2
```

### Expected Dataset Statistics

| Split | Images | Fish Annotations | Removed |
|---|---:|---:|---:|
| Train | 783 | 8498 | 551 |
| Validation | 255 | 2459 | 146 |
| Test | 118 | 317 | 0 |
| Total | 1156 | 11274 | 697 |

### Train the Nano Model

```powershell
python training/train.py --data datasets/oceanvision-fish-v2/data.yaml
```

### Train the Medium Model

The Medium experiment used the following Ultralytics
training configuration.

Run in a GPU-enabled Python environment:

```python
from ultralytics import YOLO

model = YOLO("yolo26m-seg.pt")

model.train(
    data="datasets/oceanvision-fish-v2/data.yaml",
    epochs=100,
    imgsz=640,
    batch=8,
    workers=2,
    device=0,
    patience=20,
    optimizer="auto",
    pretrained=True,
    amp=True,
    seed=42,
    deterministic=True,
    project="runs/OceanVision",
    name="fish-segmentation-v3-medium",
    plots=True,
    save=True,
    save_period=10
)
```

Adjust the dataset path for your training environment.

The original Medium experiment was conducted using
an NVIDIA Tesla T4 GPU.

### Evaluate Both Models

```powershell
python training/evaluate.py --weights backend/models/oceanvision-v2-seg.pt --data datasets/oceanvision-fish-v2/data.yaml --split test
```

```powershell
python training/evaluate.py --weights backend/models/oceanvision-v3-medium-seg.pt --data datasets/oceanvision-fish-v2/data.yaml --split test
```

Training and evaluation results may vary with hardware,
software versions and runtime configuration.

### Reproduce Local GPU Benchmark

From the backend directory:

```powershell
python test_models_v3.py
```

The script measures warmed-up single-image inference
using both model checkpoints on a CUDA-enabled GPU.

## Engineering Highlights

- Data-centric model improvement through annotation
  inspection and class consolidation.
- Comparative transfer learning using two model sizes.
- Held-out test evaluation.
- GPU feasibility experiments on cloud and local hardware.
- Sequential model loading and thread-safe inference.
- Structured segmentation results containing bounding
  boxes, confidence scores and polygons.
- Additive SQLite schema migration.
- Separation of model inference, persistence and API logic.
- Dynamic benchmark visualization.
- Reproducible dataset preparation and evaluation scripts.
- Explicit reporting of experimental limitations.

## Known Limitations

- Limited recall for small, distant and overlapping fish.
- False positives on non-fish underwater objects.
- Single-class segmentation, not species identification.
- Dataset split independence has not been externally audited.
- No independent underwater footage evaluation.
- Historical training datasets were not verified using hashes.
- Local GPU benchmarking used synthetic input.
- GPU allocator statistics exclude some device memory usage.
- First-prediction initialization may introduce substantial latency.
- Sequential model switching introduces additional overhead.
- No measured end-to-end video throughput.
- No production authentication or multi-user security controls.
- No automated storage retention policy.
- Detection confidence is not an accuracy measurement.
- Aggregate predictions are not unique fish population counts.
- Additional security and dependency review is required
  before public deployment.

## Roadmap

- [x] Dataset exploration and cleaning
- [x] Object detection baseline
- [x] Nano instance segmentation model
- [x] Medium instance segmentation model
- [x] Held-out comparative evaluation
- [x] Training duration comparison
- [x] Cloud GPU benchmarking
- [x] Local GPU feasibility testing
- [x] Multi-model inference engine
- [x] Side-by-side segmentation dashboard
- [x] Dynamic benchmark visualization
- [x] Model-specific history and CSV export
- [ ] Independent underwater footage evaluation
- [ ] Inference initialization optimization
- [ ] Video ingestion and inference
- [ ] Multi-object tracking
- [ ] Automated testing and CI/CD
- [ ] Containerized deployment
- [ ] Production security controls

## Dataset Attribution

Peixos Fish dataset, originally from Roboflow Universe
and included in the Roboflow 100 benchmark.

Dataset:

https://huggingface.co/datasets/LibreYOLO/peixos-fish

Original source:

https://universe.roboflow.com/roboflow-100/peixos-fish

Dataset license: CC BY 4.0.

https://creativecommons.org/licenses/by/4.0/

Modifications include class consolidation and annotation
filtering for single-class segmentation.

Reference:

Ciaglia et al. (2022).
Roboflow 100: A Rich, Multi-Domain Object Detection Benchmark.

https://arxiv.org/abs/2211.13523

## License

This project uses the GNU Affero General Public License
v3.0 (AGPL-3.0).

Ultralytics YOLO is used under its open-source licensing terms.

https://www.ultralytics.com/license

Dataset licensing remains separate from software licensing.

## Disclaimer

OceanVision AI is a research and engineering portfolio
prototype. It is not a production-certified marine
monitoring or ecological population measurement system.
