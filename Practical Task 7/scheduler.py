import argparse
import time
import schedule
from batch_predict import logger, run_batch_prediction


def job():
    try:
        run_batch_prediction()
    except Exception as exc:
        logger.error("Batch prediction job failed: %s", exc)


def main():
    parser = argparse.ArgumentParser(
        description="Schedule periodic execution of the batch prediction pipeline."
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help="Run interval in minutes (default: 5 minutes).",
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        default=0,
        help="Optional maximum number of scheduled runs before exiting (0 = run indefinitely).",
    )
    args = parser.parse_args()

    logger.info("Scheduler started (interval: every %g minute(s)). Press Ctrl+C to stop.", args.interval)

    # Run once right away on startup so we don't have to wait for the first interval
    job()
    runs_completed = 1

    if args.max_runs > 0 and runs_completed >= args.max_runs:
        logger.info("Reached max runs (%d). Exiting.", args.max_runs)
        return

    def scheduled_job():
        nonlocal runs_completed
        job()
        runs_completed += 1

    schedule.every(args.interval).minutes.do(scheduled_job)

    try:
        while True:
            schedule.run_pending()
            if args.max_runs > 0 and runs_completed >= args.max_runs:
                logger.info("Reached max runs (%d). Exiting.", args.max_runs)
                break
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Scheduler stopped by user.")


if __name__ == "__main__":
    main()
