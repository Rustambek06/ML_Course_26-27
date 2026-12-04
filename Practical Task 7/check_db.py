import sqlite3
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "predictions.db"


def main():
    if not DB_PATH.exists():
        print(f"Database not found: {DB_PATH.name}. Run 'python init_db.py' first.")
        return

    with sqlite3.connect(DB_PATH) as conn:
        input_count = pd.read_sql_query("SELECT COUNT(*) AS cnt FROM input_data", conn)["cnt"].iloc[0]
        pred_count = pd.read_sql_query("SELECT COUNT(*) AS cnt FROM predictions", conn)["cnt"].iloc[0]

        print(f"Database: {DB_PATH.name}")
        print(f"Rows in input_data : {input_count}")
        print(f"Rows in predictions: {pred_count}\n")

        if pred_count > 0:
            summary = pd.read_sql_query(
                """
                SELECT prediction, COUNT(*) AS count
                FROM predictions
                GROUP BY prediction
                ORDER BY count DESC
                """,
                conn,
            )
            print("Prediction breakdown:")
            print(summary.to_string(index=False))
            print("\nLatest 10 predictions:")
            latest = pd.read_sql_query(
                """
                SELECT id, prediction, prediction_timestamp
                FROM predictions
                ORDER BY id DESC
                LIMIT 10
                """,
                conn,
            )
            print(latest.to_string(index=False))


if __name__ == "__main__":
    main()
