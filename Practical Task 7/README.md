# Practical Task 7: Batch Prediction Pipeline

In this task, I designed and implemented a **batch prediction pipeline** that simulates a real-world ML workflow using **SQLite**, **scikit-learn**, and a **Python scheduler** (`schedule`).

To stay consistent with **Practical Task 6**, I reused the **UCI Vertebral Column** dataset (`vertebral_column.csv`) and the trained `RandomForestClassifier` pipeline (`model.joblib`).

## Pipeline Overview

```text
vertebral_column.csv
        │
        ▼ (init_db.py)
  SQLite: predictions.db
   ┌──────────────────────┐
   │      input_data      │  (id + 6 biomechanical features)
   └──────────┬───────────┘
              │  read unprocessed rows
              ▼
   batch_predict.py  ◄── loads model.joblib
              │  (triggered automatically every 5 minutes by scheduler.py)
              ▼
   ┌──────────────────────┐
   │     predictions      │  (id, prediction, prediction_timestamp)
   └──────────────────────┘
```

## Database Schema (`predictions.db`)

I used **SQLite** to keep the setup lightweight and portable:

- **`input_data`**
  - `id` (`INTEGER PRIMARY KEY AUTOINCREMENT`)
  - `pelvic_incidence` (`REAL`)
  - `pelvic_tilt` (`REAL`)
  - `lumbar_lordosis_angle` (`REAL`)
  - `sacral_slope` (`REAL`)
  - `pelvic_radius` (`REAL`)
  - `grade_of_spondylolisthesis` (`REAL`)
- **`predictions`**
  - `id` (`INTEGER PRIMARY KEY`, foreign key to `input_data.id`)
  - `prediction` (`TEXT`: `Normal`, `Disk Hernia`, or `Spondylolisthesis`)
  - `prediction_timestamp` (`TEXT`, UTC timestamp)

On each run, `batch_predict.py` queries only rows from `input_data` that do not yet have a corresponding entry in `predictions` (using a `LEFT JOIN ... WHERE p.id IS NULL`), so repeated scheduled runs process only new incoming records without duplicating work.

## Project Structure

```text
Practical Task 7/
├── init_db.py             # Creates SQLite tables and inserts sample rows into input_data
├── batch_predict.py       # Reads new rows from SQLite, runs model.joblib, saves predictions
├── scheduler.py           # Runs batch_predict.py automatically every 5 minutes
├── check_db.py            # Prints row counts, prediction breakdown, and latest predictions
├── train.py               # Training script from Practical Task 6 (kept to make the folder self-contained)
├── model.joblib           # Trained RandomForest pipeline reused from Practical Task 6
├── vertebral_column.csv   # UCI Vertebral Column dataset (310 patient records)
├── predictions.db         # SQLite database with input_data and predictions tables
├── requirements.txt       # Python dependencies
└── README.md              # Project overview and usage instructions
```

## How to Run Locally

Open a terminal inside the `Practical Task 7` directory:

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Initialize the SQLite database

```bash
python init_db.py
```

This creates `predictions.db` with the `input_data` and `predictions` tables and inserts 30 initial unlabeled patient records into `input_data`.

Useful options:
- Add more incoming rows to simulate new data arriving later:
  ```bash
  python init_db.py --add-rows 10
  ```
- Reset the database from scratch:
  ```bash
  python init_db.py --reset --rows 30
  ```

### 3. Run the batch prediction script manually

```bash
python batch_predict.py
```

To re-run predictions for all rows in `input_data`:
```bash
python batch_predict.py --all
```

### 4. Inspect the database results

```bash
python check_db.py
```

Example output:
```text
Database: predictions.db
Rows in input_data : 40
Rows in predictions: 40

Prediction breakdown:
       prediction  count
Spondylolisthesis     23
      Disk Hernia     10
           Normal      7

Latest 10 predictions:
 id        prediction    prediction_timestamp
 40 Spondylolisthesis 2026-12-04 17:43:06 UTC
 39 Spondylolisthesis 2026-12-04 17:43:06 UTC
 38       Disk Hernia 2026-12-04 17:43:06 UTC
 ...
```

### 5. Run automatically on a schedule

Start the Python scheduler (runs immediately once, then every **5 minutes** by default):

```bash
python scheduler.py
```

You can also customize the interval (in minutes) — for example, every 10 minutes:
```bash
python scheduler.py --interval 10
```

Logs for every run are printed to the terminal and saved to `batch_pipeline.log`.

#### Alternative: Scheduling with `cron` (Linux / macOS)

If running on a Unix system, the standalone script `batch_predict.py` can also be scheduled directly with `cron` every 5 minutes:

```cron
*/5 * * * * cd /path/to/"Practical Task 7" && /usr/bin/python3 batch_predict.py >> batch_pipeline.log 2>&1
```
