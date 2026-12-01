import sqlite3

from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[1] / "data"

DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DB_PATH = DATA_DIR / "oceanvision.db"


def connect():

    conn = sqlite3.connect(
        DB_PATH,
        timeout=30
    )

    conn.row_factory = sqlite3.Row

    return conn


def init_db():

    with connect() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                created_at TEXT NOT NULL,
                mode TEXT NOT NULL,
                total_detections INTEGER NOT NULL,
                species_json TEXT NOT NULL,
                image_path TEXT,
                annotated_path TEXT,
                model_id TEXT,
                model_name TEXT,
                device TEXT,
                confidence_threshold REAL,
                mean_confidence REAL,
                inference_ms REAL,
                processing_ms REAL,
                model_load_ms REAL,
                prediction_ms REAL,
                comparison_id TEXT
            )
        """)

        # Backward-compatible migration
        existing_columns = {
            row["name"]
            for row in conn.execute(
                "PRAGMA table_info(analyses)"
            ).fetchall()
        }

        new_columns = {
            "model_id": "TEXT",
            "model_name": "TEXT",
            "device": "TEXT",
            "confidence_threshold": "REAL",
            "mean_confidence": "REAL",
            "inference_ms": "REAL",
            "processing_ms": "REAL",
            "model_load_ms": "REAL",
            "prediction_ms": "REAL",
            "comparison_id": "TEXT"
        }

        for column, data_type in new_columns.items():

            if column not in existing_columns:

                conn.execute(
                    f"ALTER TABLE analyses "
                    f"ADD COLUMN {column} {data_type}"
                )

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_analyses_model_id
            ON analyses(model_id)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_analyses_comparison_id
            ON analyses(comparison_id)
        """)

        conn.commit()