
import csv
import io
import json
import sqlite3

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4
from contextlib import closing, asynccontextmanager

from PIL import Image

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from .db import connect, init_db, DATA_DIR

from .inference import (
    analyze_image,
    compare_models,
    model_status,
    initialize_model,
    MODEL_REGISTRY,
    DEFAULT_MODEL,
    DEFAULT_CONFIDENCE
)


BASE_DIR = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = BASE_DIR.parent / "benchmarks"

UPLOAD_DIR = DATA_DIR / "uploads"
RESULT_DIR = DATA_DIR / "results"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_SIZE = 15 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000

SUPPORTED_FORMATS = {
    ".jpg", ".jpeg", ".png", ".webp"
}


@asynccontextmanager
async def lifespan(app: FastAPI):

    await run_in_threadpool(init_db)
    await run_in_threadpool(initialize_model)

    yield


app = FastAPI(
    title="OceanVision AI API",
    description=(
        "Underwater instance segmentation with "
        "YOLO26 Nano and Medium model comparison"
    ),
    version="3.0.0",
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


def utc_now():

    return datetime.now(timezone.utc).isoformat()


def validate_model(model_id):

    if model_id not in MODEL_REGISTRY:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported model: {model_id}"
        )

    if not MODEL_REGISTRY[model_id]["path"].is_file():
        raise HTTPException(
            status_code=503,
            detail=f"Model unavailable: {model_id}"
        )


def verify_image(image_path):

    with Image.open(image_path) as image:

        if image.format not in {"JPEG", "PNG", "WEBP"}:
            raise ValueError("Unsupported image format.")

        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError(
                "Image exceeds the 20 megapixel limit."
            )

        image.verify()


async def save_upload(file):

    filename = Path(
        (file.filename or "upload.jpg").replace("\\", "/")
    ).name

    suffix = Path(filename).suffix.lower()

    if suffix not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail="Supported formats: JPG, PNG, WEBP."
        )

    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload an image file."
        )

    content = await file.read(MAX_UPLOAD_SIZE + 1)

    if len(content) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Maximum upload size is 15 MB."
        )

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    upload_id = uuid4().hex

    image_path = UPLOAD_DIR / f"{upload_id}{suffix}"

    try:

        await run_in_threadpool(
            image_path.write_bytes,
            content
        )

        await run_in_threadpool(
            verify_image,
            image_path
        )

    except Exception as exc:

        image_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=422,
            detail=f"Invalid image: {exc}"
        )

    return filename, upload_id, image_path


def count_detections(detections):

    counts = {}

    for item in detections:

        label = item["label"]

        counts[label] = counts.get(label, 0) + 1

    return counts


def store_analysis(
    conn,
    filename,
    image_path,
    annotated_path,
    result,
    comparison_id=None
):

    counts = count_detections(
        result["detections"]
    )

    created_at = utc_now()

    cursor = conn.execute(
        """
        INSERT INTO analyses (
            filename,
            created_at,
            mode,
            total_detections,
            species_json,
            image_path,
            annotated_path,
            model_id,
            model_name,
            device,
            confidence_threshold,
            mean_confidence,
            inference_ms,
            processing_ms,
            model_load_ms,
            prediction_ms,
            comparison_id
        )
        VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?, ?
        )
        """,
        (
            filename,
            created_at,
            result["mode"],
            result["total_detections"],
            json.dumps(counts),
            str(image_path),
            str(annotated_path),
            result["model_id"],
            result["model_name"],
            result["device"],
            result["confidence_threshold"],
            result["mean_confidence"],
            result["inference_ms"],
            result["processing_ms"],
            result["model_load_ms"],
            result["prediction_ms"],
            comparison_id
        )
    )

    analysis_id = cursor.lastrowid

    return {
        **result,
        "id": analysis_id,
        "filename": filename,
        "created_at": created_at,
        "species_counts": counts,
        "comparison_id": comparison_id,
        "annotated_image_url": (
            f"/api/image/{analysis_id}"
        )
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "ok",
        "version": "3.0.0",
        **model_status()
    }


# --------------------------------------------------
# AVAILABLE MODELS
# --------------------------------------------------

@app.get("/api/models")
def get_models():

    return model_status()


# --------------------------------------------------
# SINGLE MODEL ANALYSIS
# --------------------------------------------------

@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    confidence: float = Form(
        default=DEFAULT_CONFIDENCE,
        ge=0.0,
        le=1.0
    ),
    model_id: Literal["nano", "medium"] = Form(
        default=DEFAULT_MODEL
    )
):

    validate_model(model_id)

    filename, upload_id, image_path = (
        await save_upload(file)
    )

    annotated_path = (
        RESULT_DIR / f"{upload_id}_{model_id}.jpg"
    )

    try:

        result = await run_in_threadpool(
            analyze_image,
            image_path,
            annotated_path,
            confidence,
            model_id
        )

        with closing(connect()) as conn:

            with conn:

                response = store_analysis(
                    conn,
                    filename,
                    image_path,
                    annotated_path,
                    result
                )

        return response

    except Exception as exc:

        image_path.unlink(missing_ok=True)
        annotated_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {exc}"
        )


# --------------------------------------------------
# NANO VS MEDIUM COMPARISON
# --------------------------------------------------

@app.post("/api/compare")
async def compare(
    file: UploadFile = File(...),
    confidence: float = Form(
        default=DEFAULT_CONFIDENCE,
        ge=0.0,
        le=1.0
    )
):

    validate_model("nano")
    validate_model("medium")

    filename, upload_id, image_path = (
        await save_upload(file)
    )

    comparison_id = uuid4().hex

    nano_output = (
        RESULT_DIR / f"{upload_id}_nano.jpg"
    )

    medium_output = (
        RESULT_DIR / f"{upload_id}_medium.jpg"
    )

    try:

        comparison = await run_in_threadpool(
            compare_models,
            image_path,
            nano_output,
            medium_output,
            confidence
        )

        with closing(connect()) as conn:

            # Both records are committed together.
            with conn:

                nano = store_analysis(
                    conn,
                    filename,
                    image_path,
                    nano_output,
                    comparison["nano"],
                    comparison_id
                )

                medium = store_analysis(
                    conn,
                    filename,
                    image_path,
                    medium_output,
                    comparison["medium"],
                    comparison_id
                )

        nano_ms = nano["inference_ms"]
        medium_ms = medium["inference_ms"]

        return {
            "mode": "comparison",
            "comparison_id": comparison_id,
            "filename": filename,
            "device": comparison["device"],
            "confidence_threshold": confidence,
            "comparison_ms": comparison["comparison_ms"],
            "nano": nano,
            "medium": medium,
            "metrics": {
                "detection_difference": (
                    medium["total_detections"]
                    - nano["total_detections"]
                ),
                "confidence_difference": round(
                    medium["mean_confidence"]
                    - nano["mean_confidence"],
                    4
                ),
                "inference_difference_ms": round(
                    medium_ms - nano_ms,
                    2
                ),
                "medium_latency_ratio": (
                    round(medium_ms / nano_ms, 2)
                    if nano_ms > 0
                    else None
                )
            }
        }

    except Exception as exc:

        image_path.unlink(missing_ok=True)
        nano_output.unlink(missing_ok=True)
        medium_output.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail=f"Comparison failed: {exc}"
        )


# --------------------------------------------------
# ANNOTATED IMAGE
# --------------------------------------------------

@app.get("/api/image/{analysis_id}")
def get_image(analysis_id: int):

    with closing(connect()) as conn:

        row = conn.execute(
            """
            SELECT annotated_path
            FROM analyses
            WHERE id = ?
            """,
            (analysis_id,)
        ).fetchone()

    if not row or not row["annotated_path"]:

        raise HTTPException(
            status_code=404,
            detail="Annotated image not found."
        )

    image_path = Path(row["annotated_path"])

    if not image_path.is_file():

        raise HTTPException(
            status_code=404,
            detail="Annotated image file not found."
        )

    return FileResponse(
        image_path,
        media_type="image/jpeg"
    )


# --------------------------------------------------
# ANALYSIS HISTORY
# --------------------------------------------------

@app.get("/api/history")
def history(
    limit: int = 20,
    model_id: Literal["nano", "medium"] | None = None
):

    limit = max(1, min(limit, 100))

    query = """
        SELECT
            id,
            filename,
            created_at,
            mode,
            total_detections,
            species_json,
            model_id,
            model_name,
            device,
            confidence_threshold,
            mean_confidence,
            inference_ms,
            processing_ms,
            model_load_ms,
            prediction_ms,
            comparison_id
        FROM analyses
    """

    parameters = []

    if model_id:

        query += " WHERE model_id = ?"
        parameters.append(model_id)

    query += " ORDER BY id DESC LIMIT ?"
    parameters.append(limit)

    with closing(connect()) as conn:

        rows = conn.execute(
            query,
            parameters
        ).fetchall()

    results = []

    for row in rows:

        item = dict(row)

        item["species_counts"] = json.loads(
            item.pop("species_json")
        )

        item["annotated_image_url"] = (
            f"/api/image/{item['id']}"
        )

        results.append(item)

    return results


# --------------------------------------------------
# DASHBOARD SUMMARY
# --------------------------------------------------

@app.get("/api/summary")
def summary():

    with closing(connect()) as conn:

        totals = conn.execute(
            """
            SELECT
                COUNT(*) AS analyses,
                COALESCE(
                    SUM(total_detections), 0
                ) AS detections,
                COUNT(
                    DISTINCT comparison_id
                ) AS comparisons
            FROM analyses
            """
        ).fetchone()

        modes = conn.execute(
            """
            SELECT mode, COUNT(*) AS count
            FROM analyses
            GROUP BY mode
            """
        ).fetchall()

        models = conn.execute(
            """
            SELECT
                model_id,
                COUNT(*) AS analyses,
                SUM(total_detections) AS detections,
                AVG(inference_ms) AS avg_inference_ms,
                AVG(processing_ms) AS avg_processing_ms,
                AVG(mean_confidence) AS avg_confidence
            FROM analyses
            GROUP BY model_id
            """
        ).fetchall()

    model_statistics = {}

    for row in models:

        item = dict(row)

        key = item.pop("model_id") or "legacy"

        for field in (
            "avg_inference_ms",
            "avg_processing_ms",
            "avg_confidence"
        ):

            if item[field] is not None:
                item[field] = round(item[field], 4)

        model_statistics[key] = item

    return {
        "analyses": totals["analyses"],
        "detections": totals["detections"],
        "comparisons": totals["comparisons"],
        "model": model_status(),
        "modes": {
            row["mode"]: row["count"]
            for row in modes
        },
        "model_statistics": model_statistics
    }


# --------------------------------------------------
# TRAINING AND EVALUATION BENCHMARKS
# --------------------------------------------------

def read_benchmark_csv(filename):

    path = BENCHMARK_DIR / filename

    if not path.is_file():
        return None

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


def read_benchmark_json(filename):

    path = BENCHMARK_DIR / filename

    if not path.is_file():
        return None

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


@app.get("/api/benchmarks")
def benchmarks():

    return {
        "evaluation": read_benchmark_json(
            "model_comparison.json"
        ),
        "training": read_benchmark_csv(
            "training_comparison.csv"
        ),
        "cloud_gpu": read_benchmark_json(
            "single_image_gpu_benchmark.json"
        ),
        "local_gpu": read_benchmark_csv(
            "local_gpu_benchmark.csv"
        ),
        "notes": {
            "evaluation": (
                "Held-out test dataset evaluation."
            ),
            "cloud_gpu": (
                "Tesla T4 single-image inference benchmark."
            ),
            "local_gpu": (
                "GTX 1650 synthetic-image feasibility test."
            ),
            "confidence": (
                "Detection confidence is not model accuracy."
            )
        }
    }


# --------------------------------------------------
# CSV EXPORT
# --------------------------------------------------

@app.get("/api/export.csv")
def export_csv():

    columns = [
        "id",
        "filename",
        "created_at",
        "mode",
        "total_detections",
        "species_json",
        "model_id",
        "model_name",
        "device",
        "confidence_threshold",
        "mean_confidence",
        "inference_ms",
        "processing_ms",
        "model_load_ms",
        "prediction_ms",
        "comparison_id"
    ]

    with closing(connect()) as conn:

        rows = conn.execute(
            f"""
            SELECT {", ".join(columns)}
            FROM analyses
            ORDER BY id DESC
            """
        ).fetchall()

    def safe_csv_value(value):

        if isinstance(value, str):

            if value.lstrip().startswith(
                ("=", "+", "-", "@", "\t", "\r", "\n")
            ):
                return "'" + value

        return value

    def generate():

        buffer = io.StringIO()
        writer = csv.writer(buffer)

        writer.writerow([
            "species_counts" if c == "species_json"
            else c
            for c in columns
        ])

        yield buffer.getvalue()

        buffer.seek(0)
        buffer.truncate(0)

        for row in rows:

            writer.writerow([
                safe_csv_value(row[column])
                for column in columns
            ])

            yield buffer.getvalue()

            buffer.seek(0)
            buffer.truncate(0)

    return StreamingResponse(
        generate(),
        media_type="text/csv",
        headers={
            "Content-Disposition": (
                "attachment; "
                "filename=oceanvision-v3-report.csv"
            )
        }
    )
