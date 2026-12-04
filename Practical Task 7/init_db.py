import argparse
import sqlite3
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "predictions.db"
DATA_PATH = BASE_DIR / "vertebral_column.csv"

FEATURE_COLUMNS = [
    "pelvic_incidence",
    "pelvic_tilt",
    "lumbar_lordosis_angle",
    "sacral_slope",
    "pelvic_radius",
    "grade_of_spondylolisthesis",
]


def create_tables(conn: sqlite3.Connection) -> None:
    cursor = conn.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS input_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pelvic_incidence REAL NOT NULL,
            pelvic_tilt REAL NOT NULL,
            lumbar_lordosis_angle REAL NOT NULL,
            sacral_slope REAL NOT NULL,
            pelvic_radius REAL NOT NULL,
            grade_of_spondylolisthesis REAL NOT NULL
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY,
            prediction TEXT NOT NULL,
            prediction_timestamp TEXT NOT NULL,
            FOREIGN KEY (id) REFERENCES input_data(id)
        )
        """
    )

    conn.commit()


def insert_sample_rows(conn: sqlite3.Connection, count: int) -> int:
    df = pd.read_csv(DATA_PATH)[FEATURE_COLUMNS]
    # Shuffle deterministically so each batch contains a mix of all 3 classes
    shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM input_data")
    existing_count = cursor.fetchone()[0]

    rows_to_insert = []
    for i in range(count):
        row = shuffled.iloc[(existing_count + i) % len(shuffled)]
        rows_to_insert.append(tuple(float(row[col]) for col in FEATURE_COLUMNS))

    cursor.executemany(
        """
        INSERT INTO input_data (
            pelvic_incidence,
            pelvic_tilt,
            lumbar_lordosis_angle,
            sacral_slope,
            pelvic_radius,
            grade_of_spondylolisthesis
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        rows_to_insert,
    )
    conn.commit()
    return len(rows_to_insert)


def main():
    parser = argparse.ArgumentParser(
        description="Initialize SQLite database and load sample rows into input_data."
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=30,
        help="Number of initial sample rows to insert if input_data is empty (default: 30).",
    )
    parser.add_argument(
        "--add-rows",
        type=int,
        default=0,
        help="Append N new sample rows into input_data to simulate incoming data.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Drop existing tables and recreate the database from scratch.",
    )
    args = parser.parse_args()

    if args.reset and DB_PATH.exists():
        DB_PATH.unlink()
        print(f"Removed old database: {DB_PATH.name}")

    with sqlite3.connect(DB_PATH) as conn:
        create_tables(conn)

        if args.add_rows > 0:
            added = insert_sample_rows(conn, args.add_rows)
            print(f"Added {added} new rows to input_data.")
        else:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM input_data")
            existing = cursor.fetchone()[0]
            if existing == 0:
                added = insert_sample_rows(conn, args.rows)
                print(f"Created tables and inserted {added} initial rows into input_data.")
            else:
                print(f"Database already initialized ({existing} rows in input_data).")


if __name__ == "__main__":
    main()
