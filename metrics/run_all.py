"""
Run the blow-up, loss-of-seasonality and small-scale exceedance metrics for every rollout of the study
that is not yet in outputs/, many rollouts in parallel on one compute node.

Each task (metric, model, initial time) runs metrics/blowup_time.py,
metrics/loss_seasonality.py or metrics/smallscale_exceedance.py in its own process with its own --output_dir
(outputs/parts/<metric>/<model>_<initial_time>), so that parallel tasks never
write the same CSV. The part CSVs are then merged into
outputs/<metric>_metrics_<initial_time>.csv (under a file lock, rows of other
models are kept). Rerunning skips the tasks already done, so a job that hits
its time limit can simply be resubmitted.

Skipped: rows already in the output CSV or in a part CSV, rollouts that are
missing or still being written, and seasonality tasks whose rollout period is
not covered by the ERA5 dataset (ERA5_PATH).

Usage
-----
    python metrics/run_all.py --dry_run             # task table only (fine on the login node)
    python metrics/run_all.py --nproc 24 --threads_per_task 8
    python metrics/run_all.py --shard 0 --nshards 3 # one third of the tasks
    python metrics/run_all.py --merge_only
"""
import os
import sys
from pathlib import Path

import argparse
import fcntl
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils import DEFAULT_VARIABLES, ROLLOUT_ROOT, ERA5_PATH

OUTPUT_DIR   = REPO / "outputs"
PARTS_DIR    = OUTPUT_DIR / "parts"

N_STEPS = 2928   # 6-hourly steps used by the metrics (2 years)
STEP    = pd.Timedelta(hours=6)

ARCO_DATES = ["2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01", "2023-01-01",
              "2023-04-01", "2023-07-01", "2023-10-01", "2024-01-01", "2024-04-01"]
TARGETS = {
    "Aurora":      ARCO_DATES,
    "SFNO":        ARCO_DATES,
    "Pangu6":      ARCO_DATES,
    "AIFS":        ARCO_DATES,
    "GraphCast":   ARCO_DATES,
    "DLESyM":      ARCO_DATES,
    "FuXi":        ["2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01", "2023-01-01"],  # WB2
    "FourCastNet": ["2023-07-01", "2023-10-01", "2024-01-01", "2024-04-01"],                # custom, 240 steps
}
METRICS = {  # metric -> (script, prefix of the output CSV)
    "seasonality": ("metrics/loss_seasonality.py", "seasonality_metrics"),
    "blowup":      ("metrics/blowup_time.py",      "blowup_metrics"),
    "smallscale":  ("metrics/smallscale_exceedance.py", "smallscale_metrics"),
}


def rollout_path(model_name: str, init_date: str) -> Path:
    """Same file names as rollout_path() in blowup_time.py / loss_seasonality.py."""
    root = ROLLOUT_ROOT / model_name
    if model_name == 'FourCastNet':
        return root / f"rollout_pred_{model_name}_custom_{init_date}x1_240steps_tmp.zarr"
    if model_name == 'DLESyM':
        path = root / f"rollout_pred_{model_name}_ARCO_{init_date}T00x1_183steps_tmp.zarr"
        return path if path.exists() else root / f"rollout_pred_{model_name}_ARCO_{init_date}T00x1_732steps_tmp.zarr"
    if model_name == 'FuXi':
        return root / f"rollout_pred_{model_name}_WB2_{init_date}T00x1_2928steps_tmp.zarr"
    return root / f"rollout_pred_{model_name}_ARCO_{init_date}T00x1_2928steps_tmp.zarr"


def written_leads(path: Path, var: str = "t2m") -> tuple[int, int]:
    """(number of lead times written, number of lead times) of `var` in a zarr v3 store
    with one chunk per lead time (dims time, lead_time, lat, lon)."""
    meta = json.loads((path / var / "zarr.json").read_text())
    n_leads = meta["shape"][1]
    chunk_dir = path / var / "c" / "0"
    n_written = len(os.listdir(chunk_dir)) if chunk_dir.exists() else 0
    return n_written, n_leads


def rollout_status(model: str, date: str) -> tuple[bool, int, str]:
    """(complete, number of 6-hourly steps used by the metrics, message)."""
    path = rollout_path(model, date)
    if not (path / "t2m" / "zarr.json").exists():
        return False, 0, "no rollout"
    n_written, n_leads = written_leads(path)
    n_used = min(n_leads, N_STEPS + 1)
    if n_written < n_used - 1:  # accumulated variables have no lead 0
        return False, 0, f"incomplete ({n_written}/{n_used})"
    return True, n_used - 1, "ok"


def era5_coverage() -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Valid-time interval covered by the ERA5 dataset (ERA5_PATH), empty if it is missing."""
    if not ERA5_PATH.exists():
        return []
    import xarray as xr
    ds = xr.open_zarr(ERA5_PATH)
    start, end = pd.Timestamp(ds.time.values[0]), pd.Timestamp(ds.time.values[-1])
    # ARCO-ERA5 has a time axis longer than its data: valid dates in attributes
    if "valid_time_start" in ds.attrs:
        start = max(start, pd.Timestamp(ds.attrs["valid_time_start"]))
    if "valid_time_stop" in ds.attrs:
        end = min(end, pd.Timestamp(ds.attrs["valid_time_stop"]) + pd.Timedelta(hours=23))
    return [(start, end)]


def done_models(metric: str, date: str) -> set[str]:
    """Models with a row in the output CSV or in a part CSV of `metric` at `date`."""
    prefix = METRICS[metric][1]
    done = set()
    out_csv = OUTPUT_DIR / f"{prefix}_{date}.csv"
    if out_csv.exists():
        done |= set(pd.read_csv(out_csv, index_col=0).index)
    for part in PARTS_DIR.glob(f"{metric}/*_{date}/{prefix}_{date}.csv"):
        done |= set(pd.read_csv(part, index_col=0).index)
    return done


def list_tasks(metrics=tuple(METRICS)) -> tuple[list[tuple[str, str, str]], list[str]]:
    """(tasks to run, reasons for the skipped targets) of `metrics`."""
    coverage = era5_coverage()
    tasks, skipped = [], []
    for metric in metrics:
        for model, dates in TARGETS.items():
            for date in dates:
                if model in done_models(metric, date):
                    continue
                complete, n_steps, msg = rollout_status(model, date)
                if not complete:
                    skipped.append(f"{metric:12s} {model:12s} {date}: {msg}")
                    continue
                if metric == "seasonality":
                    t0 = pd.Timestamp(date)
                    t1 = t0 + n_steps * STEP
                    if not any(start <= t0 and t1 <= end for start, end in coverage):
                        skipped.append(f"{metric:12s} {model:12s} {date}: ERA5 reference does not cover {t0} -> {t1}")
                        continue
                tasks.append((metric, model, date))
    # Seasonality first (slowest), FourCastNet (240 steps) last
    tasks.sort(key=lambda t: (t[1] == "FourCastNet", t[0] != "seasonality", t[2], t[1]))
    return tasks, skipped


def run_task(task, threads_per_task):
    metric, model, date = task
    script = METRICS[metric][0]
    out_dir = PARTS_DIR / metric / f"{model}_{date}"
    log = PARTS_DIR / "logs" / f"{metric}_{model}_{date}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, DASK_NUM_WORKERS=str(threads_per_task), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    cmd = [sys.executable, script, "--model_name", model, "--initial_time", date,
           "--output_dir", str(out_dir), "--save_plot"]
    t_start = time.time()
    with open(log, "w") as f:
        rc = subprocess.run(cmd, cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    minutes = (time.time() - t_start) / 60
    print(f"[{time.strftime('%H:%M:%S')}] {metric:12s} {model:12s} {date}: "
          f"{'done' if rc == 0 else f'FAILED (rc {rc}, see {log})'} in {minutes:.1f} min", flush=True)
    return rc


def merge_parts():
    """Merge the part CSVs into outputs/<prefix>_<date>.csv (rows of other models kept)."""
    for metric, (_, prefix) in METRICS.items():
        for part in sorted(PARTS_DIR.glob(f"{metric}/*/{prefix}_*.csv")):
            out_csv = OUTPUT_DIR / part.name
            df_part = pd.read_csv(part, index_col=0)
            with open(OUTPUT_DIR / ".merge.lock", "w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if out_csv.exists():
                    df = pd.read_csv(out_csv, index_col=0)
                else:
                    df = pd.DataFrame(columns=DEFAULT_VARIABLES, dtype=float)
                for var in df_part.columns:
                    if var not in df.columns:
                        df[var] = float("nan")
                for model in df_part.index:
                    df.loc[model, df_part.columns] = df_part.loc[model]
                df.to_csv(out_csv)
            print(f"Merged {part.relative_to(REPO)} → {out_csv.relative_to(REPO)}")


def main():
    parser = argparse.ArgumentParser(description="Run the missing blow-up / seasonality metrics in parallel.")
    parser.add_argument("--nproc", type=int, default=24, help="Number of tasks run at the same time.")
    parser.add_argument("--threads_per_task", type=int, default=8, help="Dask threads of each task.")
    parser.add_argument("--metrics", nargs="+", choices=list(METRICS), default=list(METRICS),
                        help="Metrics to run (default: all).")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--nshards", type=int, default=1)
    parser.add_argument("--dry_run", action="store_true", help="Only print the tasks.")
    parser.add_argument("--merge_only", action="store_true", help="Only merge the part CSVs.")
    args = parser.parse_args()

    if args.merge_only:
        merge_parts()
        return

    tasks, skipped = list_tasks(args.metrics)
    tasks = tasks[args.shard::args.nshards]
    print(f"Skipped ({len(skipped)}):")
    for line in skipped:
        print(f"  {line}")
    print(f"To run (shard {args.shard}/{args.nshards}): {len(tasks)}")
    for task in tasks:
        print("  {:12s} {:12s} {}".format(*task))
    if args.dry_run or not tasks:
        return

    with ThreadPoolExecutor(args.nproc) as pool:
        rcs = list(pool.map(lambda t: run_task(t, args.threads_per_task), tasks))
    merge_parts()
    n_failed = sum(rc != 0 for rc in rcs)
    print(f"{len(tasks) - n_failed}/{len(tasks)} tasks done, {n_failed} failed")
    sys.exit(1 if n_failed else 0)


if __name__ == "__main__":
    main()
