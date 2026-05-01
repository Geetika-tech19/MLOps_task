# ML/MLOps Engineering Internship — Task 0

This repository contains my solution for the Task 0 technical assessment.  
The project is intentionally small, but it follows the basic MLOps style expected in the assignment: configuration-driven execution, deterministic behavior, validation, logging, metrics output, and Docker support.

## What this project does

The batch job performs the following steps:

1. Reads settings from `config.yaml`
2. Loads OHLCV data from `data.csv`
3. Uses the `close` column to calculate a rolling mean
4. Creates a binary signal:
   - `1` when `close > rolling_mean`
   - `0` otherwise
5. Writes final metrics to `metrics.json`
6. Writes detailed execution logs to `run.log`

For the first `window - 1` rows, the rolling mean is not available because there is not enough history. I excluded those rows from signal calculation so that the signal is generated only when a complete rolling window exists.

## Project structure

```text
.
├── run.py
├── config.yaml
├── data.csv
├── requirements.txt
├── Dockerfile
├── README.md
├── metrics.json
└── run.log
```

## Local setup

Install the required Python packages:

```bash
pip install -r requirements.txt
```

Run the job locally:

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

After the run finishes, the script prints the final metrics JSON to the terminal and also saves it in `metrics.json`.

## Docker run

Build the Docker image:

```bash
docker build -t mlops-task .
```

Run the container:

```bash
docker run --rm mlops-task
```

The Docker container includes `data.csv` and `config.yaml`, runs the same command, creates `metrics.json` and `run.log`, and prints the final metrics JSON to stdout.

## Example metrics.json

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.5017,
  "latency_ms": 11,
  "seed": 42,
  "status": "success"
}
```

`latency_ms` may change slightly from one machine to another because runtime depends on the system.

## Error handling

The script writes a metrics file even when the job fails. For example:

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' is missing from input CSV."
}
```

The log file also records validation errors and exceptions, which makes debugging easier.
