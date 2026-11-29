
# OceanVision AI

### GPU-Accelerated Underwater Fish Detection & Instance Segmentation

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO26-Instance_Segmentation-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-black?logo=next.js)
![CUDA](https://img.shields.io/badge/NVIDIA-CUDA-76B900?logo=nvidia)
![License](https://img.shields.io/badge/License-AGPL--3.0-blue)

## Overview

OceanVision AI is an end-to-end computer vision application
designed to detect and segment fish in underwater imagery.

The project combines custom-trained deep learning models,
GPU-accelerated inference, REST APIs, persistent observation
storage, and an interactive monitoring dashboard.

It explores how artificial intelligence can support marine
biodiversity research and reduce manual image annotation effort.


## Application Preview

### Interactive Dashboard

![OceanVision Dashboard](screenshots/dashboard.png)

### Fish Instance Segmentation

![Segmentation Results](screenshots/segmentation.png)

### Model Evaluation

![Model Evaluation](screenshots/evaluation.png)


## Key Features

- Custom-trained YOLO26n instance segmentation model.
- Automatic NVIDIA CUDA device selection with CPU fallback
  when CUDA is unavailable.
- Fish detection with bounding boxes and segmentation masks.
- Interactive confidence threshold configuration.
- Side-by-side original and annotated image comparison.
- Individual detection confidence scores.
- Model inference and backend processing time reporting.
- Persistent analysis history using SQLite.
- CSV export for downstream data analysis.
- Responsive Next.js dashboard.
- REST API documentation through Swagger UI.

## System Architecture

```mermaid
flowchart TD
    A[Underwater Image] --> B[Next.js Dashboard]
    B -->|Multipart REST Request| C[FastAPI Backend]
    C --> D[Image Validation]
    D --> E[YOLO26n-seg Model]
    E --> F[PyTorch CUDA or CPU]
    F --> G[Bounding Boxes and Masks]
    G --> H[Annotated Image]
    G --> I[SQLite Database]
    H --> J[Analysis Dashboard]
    I --> J
    I --> K[CSV Export]
```

## Technology Stack

| Layer | Technology |
|---|---|
| Computer Vision | YOLO26n-seg, Ultralytics |
| Deep Learning | PyTorch |
| GPU Acceleration | NVIDIA CUDA |
| Image Processing | OpenCV, Pillow, NumPy |
| Backend | FastAPI, Uvicorn |
| Frontend | Next.js, React, TypeScript |
| Database | SQLite |
| Training Environment | Google Colab, NVIDIA Tesla T4 |
| Local Inference | NVIDIA GTX 1650 |

## Machine Learning Development

### V1: Object Detection

The initial experiment used YOLO26n object detection.

Dataset inspection revealed substantial class imbalance,
with several species classes absent from the training split.
The dataset also contained an artifact-related class named
`taca`.

These findings motivated a revised dataset preparation
strategy and a single-class segmentation approach.

### V2: Instance Segmentation

The revised approach consolidated fish-related annotations
into a single `fish` class and removed annotations associated
with the `taca` class.

A YOLO26n-seg model was then fine-tuned using the cleaned
dataset to predict individual fish instances and their masks.

## Dataset

Source: Peixos Fish, Roboflow 100 benchmark.

| Split | Images | Fish Annotations |
|---|---:|---:|
| Training | 783 | 8,498 |
| Validation | 255 | 2,459 |
| Testing | 118 | 317 |
| Total | 1,156 | 11,274 |

### Dataset Preparation

- Inspected class distributions.
- Identified severe class imbalance.
- Consolidated classes 0-10 into a single fish class.
- Removed 697 annotations belonging to the artifact class.
- Preserved the original dataset splits.
- Prepared a single-class YOLO segmentation configuration.

Further annotation quality auditing is recommended.

## Model Training Configuration

| Parameter | Configuration |
|---|---|
| Base Model | YOLO26n-seg |
| Training Epoch Budget | 100 |
| Image Size | 640 |
| Batch Size | 8 |
| Optimizer | Auto |
| Early Stopping Patience | 20 |
| Mixed Precision | Enabled |
| Random Seed | 42 |
| Training GPU | NVIDIA Tesla T4 |
| Model Parameters | Approximately 2.7 million |
| Checkpoint Size | Approximately 6.6 MB |


## Reproducing the Training Pipeline

Download the original Peixos Fish dataset from:

https://huggingface.co/datasets/LibreYOLO/peixos-fish

Extract the dataset into a directory named `peixos-fish`
with its original train, valid and test splits.

Activate the backend Python environment and execute
the following commands from the repository root.

### Prepare the Dataset

```bash
python training/prepare_dataset.py --source datasets/peixos-fish --target datasets/oceanvision-fish-v2
```

The preparation script consolidates fish-related classes,
removes artifact annotations, preserves segmentation polygons,
and generates the YOLO dataset configuration.

### Expected Dataset Statistics

| Split | Images | Fish Annotations | Removed |
|---|---:|---:|---:|
| Train | 783 | 8498 | 551 |
| Validation | 255 | 2459 | 146 |
| Test | 118 | 317 | 0 |
| Total | 1156 | 11274 | 697 |

### Train the Model

```bash
python training/train.py --data datasets/oceanvision-fish-v2/data.yaml
```

### Evaluate the Model

```bash
python training/evaluate.py --weights runs/OceanVision/fish-segmentation-v2/weights/best.pt --data datasets/oceanvision-fish-v2/data.yaml --split test
```

The original model was trained on Google Colab using
an NVIDIA Tesla T4 GPU.

Training results may vary depending on hardware,
dependency versions and runtime configuration.

## Model Evaluation

Evaluation was performed on the held-out test split
containing 118 images and 317 fish annotations.

| Metric | Bounding Boxes | Segmentation Masks |
|---|---:|---:|
| Precision | 79.74% | 92.03% |
| Recall | 60.88% | 54.62% |
| mAP@50 | 67.26% | 63.65% |
| mAP@50-95 | 36.40% | 29.37% |

The results demonstrate promising segmentation precision,
while recall and mask localization remain areas for improvement.

These metrics describe performance on the dataset test split,
not guaranteed accuracy on independent underwater footage.

### Test Inference Performance

Measured during evaluation on an NVIDIA Tesla T4:

| Stage | Average Time per Image |
|---|---:|
| Preprocessing | 4.0 ms |
| Model Inference | 14.5 ms |
| Postprocessing | 6.8 ms |

These timings exclude REST API overhead, visualization,
storage and frontend rendering.

Local application latency varies depending on image size,
hardware and segmentation postprocessing.

## Repository Structure

```text
oceanvision-ai/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── db.py
│   │   ├── inference.py
│   │   └── main.py
│   ├── models/
│   └── requirements.txt
├── frontend/
│   ├── app/
│   │   ├── globals.css
│   │   ├── layout.tsx
│   │   └── page.tsx
│   ├── global.d.ts
│   ├── package.json
│   └── tsconfig.json
├── training/
├── .gitignore
├── LICENSE
└── README.md
```

## Local Installation

### Prerequisites

- Python 3.14 (tested with Python 3.14.7)
- Node.js and npm
- Git
- Compatible YOLO segmentation weights
- NVIDIA GPU and compatible driver (optional)

### 1. Backend Setup

Open a terminal from the repository root.

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

For CPU inference:

```powershell
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
```

For NVIDIA CUDA inference, the tested Windows configuration is:

```powershell
python -m pip install torch==2.14.1+cu126 torchvision==0.29.1+cu126 --index-url https://download.pytorch.org/whl/cu126
```

Install the remaining dependencies:

```powershell
python -m pip install -r requirements.txt
```

### 2. Model Setup


### 2. Model Setup

Download the custom-trained OceanVision V2 segmentation model:

[Download OceanVision V2 Model](https://github.com/sasikiransaladi786/oceanvision-ai/releases/download/v2.0.0/oceanvision-v2-seg.pt)

Place the downloaded checkpoint at:

```text
backend/models/oceanvision-v2-seg.pt
```

Alternatively, configure a compatible segmentation model:

```powershell
$env:YOLO_MODEL_PATH="C:\path\to\model.pt"
```

The application requires valid model weights.
Synthetic demo inference is no longer supported.

Only load trusted model checkpoints.


### 3. Start the Backend

```powershell
python -m uvicorn app.main:app --port 8000
```

API documentation:

http://localhost:8000/docs

### 4. Start the Frontend

Open a second terminal from the repository root:

```powershell
cd frontend
npm ci
npm run dev
```

Open:

http://localhost:3000

For a production build:

```powershell
npm run build
npm run start
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Model and service status |
| POST | /api/analyze | Image segmentation |
| GET | /api/image/{id} | Annotated image |
| GET | /api/history | Analysis history |
| GET | /api/summary | Aggregate metrics |
| GET | /api/export.csv | CSV export |

The analysis endpoint accepts an image and configurable
confidence threshold through multipart form data.

## Engineering Highlights

- Data-centric improvement through annotation inspection
  and class consolidation.
- Transfer learning for domain-specific instance segmentation.
- CUDA-enabled model inference.
- Thread-safe shared model access.
- Separation of frontend and backend responsibilities.
- Structured inference results containing confidence,
  bounding boxes and segmentation polygons.
- Persistent observation storage and CSV reporting.
- Explicit reporting of model limitations.

## Known Limitations

- Limited recall for small, distant and overlapping fish.
- False positives may occur on non-fish underwater objects.
- Single-class detection, not species identification.
- Crowded scenes may produce overlapping visualization labels.
- Local inference and rendering latency require optimization.
- Dataset split independence has not been externally audited.
- No production authentication or multi-user security controls.
- Detected instances are not verified population estimates.

## Roadmap

- [x] Dataset exploration and cleaning
- [x] Object detection baseline
- [x] Custom instance segmentation model
- [x] Held-out test evaluation
- [x] CUDA inference integration
- [x] REST API development
- [x] Interactive monitoring dashboard
- [x] Configurable confidence threshold
- [x] Observation history and CSV export
- [ ] Video ingestion and inference
- [ ] Multi-object tracking
- [ ] Independent underwater footage evaluation
- [ ] Inference latency optimization
- [ ] Automated testing and CI/CD
- [ ] Containerized deployment

## Dataset Attribution

Peixos Fish dataset, originally from Roboflow Universe
and included in the Roboflow 100 benchmark.

Dataset:
https://huggingface.co/datasets/LibreYOLO/peixos-fish

Original source:
https://universe.roboflow.com/roboflow-100/peixos-fish

Dataset license: CC BY 4.0.

License:
https://creativecommons.org/licenses/by/4.0/

Modifications include class consolidation and annotation
filtering for single-class segmentation.

Reference:

Ciaglia et al. (2022).
Roboflow 100: A Rich, Multi-Domain Object Detection Benchmark.
https://arxiv.org/abs/2211.13523

## License

This project is intended for release under the GNU Affero
General Public License v3.0 (AGPL-3.0).

Ultralytics YOLO is used under its open-source licensing terms.

https://www.ultralytics.com/license

Dataset licensing remains separate from software licensing.

## Disclaimer

OceanVision AI is a research and engineering portfolio
prototype. It is not a production-certified marine monitoring
or ecological population measurement system.
