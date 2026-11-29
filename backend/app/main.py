
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from .db import connect, init_db, DATA_DIR
from .inference import (
    analyze_image,
    model_status,
    initialize_model
)


UPLOAD_DIR = DATA_DIR / "uploads"
RESULT_DIR = DATA_DIR / "results"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


app = FastAPI(
    title="OceanVision AI API",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Initialize database and AI model
@app.on_event("startup")
def startup():
    init_db()
    initialize_model()


# Health and model status
@app.get("/health")
def health():
    return {
        "status": "ok",
        **model_status()
    }


# Analyze uploaded image
@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    confidence: float = Form(
        default=0.35,
        ge=0.0,
        le=1.0
    )
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload an image file."
        )

    suffix = Path(
        file.filename or "upload.jpg"
    ).suffix.lower()

    if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise HTTPException(
            status_code=400,
            detail="Supported formats: JPG, PNG, WEBP."
        )

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d%H%M%S%f"
    )

    safe_name = f"{stamp}{suffix}"

    image_path = UPLOAD_DIR / safe_name
    annotated_path = RESULT_DIR / f"{stamp}_annotated.jpg"

    content = await file.read(15 * 1024 * 1024 + 1)

    if len(content) > 15 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Maximum upload size is 15 MB."
        )

    image_path.write_bytes(content)

    try:
        from PIL import Image

        with Image.open(image_path) as im:
            im.verify()

        result = await run_in_threadpool(
            analyze_image,
            image_path,
            annotated_path,
            confidence
        )

    except Exception as exc:
        image_path.unlink(missing_ok=True)
        annotated_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=422,
            detail=f"Could not process image: {exc}"
        )

    # Count detected fish by label
    counts = {}

    for item in result["detections"]:
        label = item["label"]
        counts[label] = counts.get(label, 0) + 1

    created_at = datetime.now(timezone.utc).isoformat()

    # Store analysis in database
    with connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO analyses
            (
                filename,
                created_at,
                mode,
                total_detections,
                species_json,
                image_path,
                annotated_path
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                file.filename or safe_name,
                created_at,
                result["mode"],
                len(result["detections"]),
                json.dumps(counts),
                str(image_path),
                str(annotated_path)
            )
        )

        analysis_id = cur.lastrowid
        conn.commit()

    # Return segmentation results
    return {
        "id": analysis_id,
        "filename": file.filename or safe_name,
        "created_at": created_at,
        "mode": result["mode"],
        "model": result["model"],
        "device": result["device"],
        "confidence_threshold": result["confidence_threshold"],
        "inference_ms": result["inference_ms"],
        "processing_ms": result["processing_ms"],
        "total_detections": len(result["detections"]),
        "species_counts": counts,
        "detections": result["detections"],
        "annotated_image_url": f"/api/image/{analysis_id}"
    }


# Retrieve annotated image
@app.get("/api/image/{analysis_id}")
def get_image(analysis_id: int):

    with connect() as conn:
        row = conn.execute(
            """
            SELECT annotated_path
            FROM analyses
            WHERE id = ?
            """,
            (analysis_id,)
        ).fetchone()

    if (
        not row
        or not row["annotated_path"]
        or not Path(row["annotated_path"]).exists()
    ):
        raise HTTPException(
            status_code=404,
            detail="Annotated image not found."
        )

    return FileResponse(
        row["annotated_path"],
        media_type="image/jpeg"
    )


# Retrieve analysis history
@app.get("/api/history")
def history(limit: int = 20):

    limit = max(1, min(limit, 100))

    with connect() as conn:
        rows = conn.execute(
            """
            SELECT
                id,
                filename,
                created_at,
                mode,
                total_detections,
                species_json
            FROM analyses
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()

    return [
        {
            "id": row["id"],
            "filename": row["filename"],
            "created_at": row["created_at"],
            "mode": row["mode"],
            "total_detections": row["total_detections"],
            "species_counts": json.loads(row["species_json"])
        }
        for row in rows
    ]


# Dashboard summary
@app.get("/api/summary")
def summary():

    with connect() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS analyses,
                COALESCE(
                    SUM(total_detections), 0
                ) AS detections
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

    return {
        "analyses": row["analyses"],
        "detections": row["detections"],
        "model": model_status(),
        "modes": {
            row["mode"]: row["count"]
            for row in modes
        }
    }


# Export analysis history as CSV
@app.get("/api/export.csv")
def export_csv():

    with connect() as conn:
        rows = conn.execute(
            """
            SELECT
                id,
                filename,
                created_at,
                mode,
                total_detections,
                species_json
            FROM analyses
            ORDER BY id DESC
            """
        ).fetchall()

    def generate():
        import io

        buffer = io.StringIO()
        writer = csv.writer(buffer)

        writer.writerow([
            "id",
            "filename",
            "created_at",
            "mode",
            "total_detections",
            "species_counts"
        ])

        yield buffer.getvalue()

        buffer.seek(0)
        buffer.truncate(0)

        for row in rows:
            writer.writerow([
                row["id"],
                row["filename"],
                row["created_at"],
                row["mode"],
                row["total_detections"],
                row["species_json"]
            ])

            yield buffer.getvalue()

            buffer.seek(0)
            buffer.truncate(0)

    return StreamingResponse(
        generate(),
        media_type="text/csv",
        headers={
            "Content-Disposition":
                "attachment; filename=oceanvision-report.csv"
        }
    )
