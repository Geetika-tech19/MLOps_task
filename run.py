"""Small batch job for the ML/MLOps internship technical task.

The script reads OHLCV data, calculates a rolling mean on the close price,
creates a simple trading-style signal, and saves metrics plus logs.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import yaml


REQUIRED_CONFIG_FIELDS = {"seed", "window", "version"}


def setup_logger(log_file: str) -> logging.Logger:
    """Create a file logger for the job run."""
    logger = logging.getLogger("mlops_task")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def write_metrics(output_path: str, metrics: Dict[str, Any]) -> None:
    """Write metrics in a machine-readable JSON format."""
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load and validate the YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Invalid config structure. Expected a YAML dictionary.")

    missing_fields = REQUIRED_CONFIG_FIELDS - set(config.keys())
    if missing_fields:
        missing = ", ".join(sorted(missing_fields))
        raise ValueError(f"Missing required config field(s): {missing}")

    try:
        config["seed"] = int(config["seed"])
        config["window"] = int(config["window"])
        config["version"] = str(config["version"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Config fields have invalid types.") from exc

    if config["window"] <= 0:
        raise ValueError("Config value 'window' must be greater than 0.")

    return config


def load_dataset(input_path: str) -> pd.DataFrame:
    """Read and validate the input CSV file."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        data = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("Input CSV is empty.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError("Input CSV format is invalid.") from exc

    if data.empty:
        raise ValueError("Input CSV has no rows.")

    if "close" not in data.columns:
        raise ValueError("Required column 'close' is missing from input CSV.")

    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    if data["close"].isna().all():
        raise ValueError("Column 'close' does not contain valid numeric values.")

    return data


def build_signal(data: pd.DataFrame, window: int) -> pd.DataFrame:
    """Calculate rolling mean and binary signal.

    The first window-1 rows do not have a complete rolling window. To keep the
    rule consistent, those early rows are excluded from signal calculation.
    """
    result = data.copy()
    result["rolling_mean"] = result["close"].rolling(window=window).mean()

    valid_rows = result.dropna(subset=["rolling_mean"]).copy()
    valid_rows["signal"] = (valid_rows["close"] > valid_rows["rolling_mean"]).astype(int)

    return valid_rows


def run_job(args: argparse.Namespace) -> int:
    """Run the batch job and return a process exit code."""
    start_time = time.perf_counter()
    logger = setup_logger(args.log_file)
    version = "unknown"

    logger.info("Job started")

    try:
        config = load_config(args.config)
        version = config["version"]
        np.random.seed(config["seed"])
        logger.info(
            "Config loaded and validated: seed=%s, window=%s, version=%s",
            config["seed"],
            config["window"],
            config["version"],
        )

        data = load_dataset(args.input)
        logger.info("Rows loaded: %s", len(data))

        logger.info("Calculating rolling mean using window=%s", config["window"])
        processed = build_signal(data, config["window"])
        logger.info("Signal generated for %s rows", len(processed))

        latency_ms = int((time.perf_counter() - start_time) * 1000)
        signal_rate = float(processed["signal"].mean()) if not processed.empty else 0.0

        metrics = {
            "version": config["version"],
            "rows_processed": int(len(data)),
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": config["seed"],
            "status": "success",
        }

        write_metrics(args.output, metrics)
        logger.info("Metrics summary: %s", metrics)
        logger.info("Job ended with status=success")
        print(json.dumps(metrics, indent=2))
        return 0

    except Exception as exc:  # keeps failures visible and also writes metrics.json
        logger.exception("Job failed: %s", exc)
        error_metrics = {
            "version": version,
            "status": "error",
            "error_message": str(exc),
        }
        write_metrics(args.output, error_metrics)
        logger.info("Job ended with status=error")
        print(json.dumps(error_metrics, indent=2))
        return 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a small MLOps batch job.")
    parser.add_argument("--input", required=True, help="Path to the input OHLCV CSV file")
    parser.add_argument("--config", required=True, help="Path to the YAML config file")
    parser.add_argument("--output", required=True, help="Path where metrics JSON will be saved")
    parser.add_argument("--log-file", required=True, help="Path where the run log will be saved")
    return parser.parse_args()


if __name__ == "__main__":
    sys.exit(run_job(parse_args()))
