import argparse
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "predictions.db"
MODEL_PATH = BASE_DIR / "model.joblib"
LOG_PATH = BASE_DIR / "batch_pipeline.log"

FEATURE_COLUMNS = [
    "pelvic_incidence",
    "pelvic_tilt",
    "lumbar_lordosis_angle",
    "sacral_slope",
    "pelvic_radius",
    "grade_of_spondylolisthesis",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_PATH, encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


def load_unprocessed_data(conn: sqlite3.Connection, predict_all: bool = False) -> pd.DataFrame:
    cols = ", ".join(f"i.{col}" for col in FEATURE_COLUMNS)
    if predict_all:
        query = f"SELECT i.id, {cols} FROM input_data i ORDER BY i.id"
    else:
        query = f"""
            SELECT i.id, {cols}
            FROM input_data i
            LEFT JOIN predictions p ON i.id = p.id
            WHERE p.id IS NULL
            ORDER BY i.id
        """
    return pd.read_sql_query(query, conn)


def run_batch_prediction(predict_all: bool = False) -> int:
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found at {DB_PATH}. Run 'python init_db.py' first."
        )
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run 'python train.py' first."
        )

    logger.info("Starting batch prediction run...")

    with sqlite3.connect(DB_PATH) as conn:
        input_df = load_unprocessed_data(conn, predict_all=predict_all)

        if input_df.empty:
            logger.info("No new input rows found. Skipping prediction.")
            return 0

        model = joblib.load(MODEL_PATH)
        preds = model.predict(input_df[FEATURE_COLUMNS])
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        records = [
            (int(row_id), str(pred), timestamp)
            for row_id, pred in zip(input_df["id"], preds)
        ]

        cursor = conn.cursor()
        cursor.executemany(
            """
            INSERT OR REPLACE INTO predictions (id, prediction, prediction_timestamp)
            VALUES (?, ?, ?)
            """,
            records,
        )
        conn.commit()

    logger.info("Saved %d predictions to %s.", len(records), DB_PATH.name)
    return len(records)


def main():
    parser = argparse.ArgumentParser(
        description="Run batch predictions on rows stored in SQLite input_data table."
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Re-run predictions for all rows in input_data instead of only new rows.",
    )
    args = parser.parse_args()
    run_batch_prediction(predict_all=args.all)


if __name__ == "__main__":
    main()
