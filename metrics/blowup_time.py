"""
Metric 1 — Time of blow-up.

Detects exponential growth in the spatial min/max time series of each
variable. Uses a rolling log-linear regression; growth is declared when
R² exceeds a threshold and the series leaves the range of ERA5 1979-2020
(widened by a margin) for at least ERA5_MIN_STEPS consecutive steps shortly
after the onset. If a detected segment fails
these checks, the scan continues to later segments. 

Operates on the physical zarr rollout. Illustration in: notebooks/04_blowup_diagnostic.ipynb.

Usage
-----
    python metrics/blowup_time.py \\
        --model_name   GraphCast \\
        --initial_time 2024-01-01 \\
        --variables    t2m z500 \\
        --output_dir   outputs \\
        --save_plot

Output
------
    <output_dir>/blowup_metrics_<initial_time>.csv

    Rows: models, columns: variables. Values are the first day of blow-up
    (6-hourly onset step // 4); NO_BLOWUP_DAYS means no blow-up was detected,
    NaN means the variable is not in the rollout. Rows of other models
    already in the file are kept.

    With --save_plot: plots/blowup/blowup_<model>_<var>_<initial_time>.png
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

import dask
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.linear_model import LinearRegression

from utils import DEFAULT_VARIABLES, VARS_LATEX, COLOR_MODEL, rollout_path

PLOT_DIR    = Path(__file__).resolve().parents[1] / "plots" / "blowup"

NO_BLOWUP_DAYS = 730    # value written when no blow-up is detected (2-year rollout)
N_STEPS        = 2928   # 6-hourly steps kept from each rollout (2 years)

WINDOW_SIZE  = 4 * 30   # steps (30 days at 6-hourly)
R2_THRESHOLD = 0.90     # minimum coefficient of determination
SLOPE_MIN    = 0.001    # minimum slope
SLOPE_MIN_VAR = {"q100": 0.005}   # per-variable minimum slope (q100 fluctuates by a factor 2)
SMOOTH       = 16       # steps of the centred rolling mean applied to the min/max series

# Range (min, max) of ERA5 1979-2020, of the SMOOTH-step rolling mean of the 6-hourly spatial min / max series.
# A detected onset only counts if the smoothed series leaves this range, widened by ERA5_MARGIN times its width on each side, within ERA5_HORIZON
# windows of the onset (a single window delays slow-growing blow-ups until the window reaches the bound).
ERA5_RANGE = {
    "t2m":  (191.562, 321.091),
    "u10m": (-36.6336, 32.8142),
    "msl":  (92239.5, 107169),
    "z500": (43153.6, 59050.5),
    "t500": (215.162, 281.828),
    "q500": (-2.23585e-05, 0.00962377),
    "u300": (-72.2898, 111.808),
    "t100": (179.63, 245),
    "q100": (-1.02974e-05, 2.31922e-05),
}
ERA5_MARGIN  = 0.20     # extends the ERA5 min ; max bounds
ERA5_HORIZON_LEAVE = 480      # the series should leave the ERA5 range within ERA5_HORIZON_LEAVE steps after the onset
ERA5_MIN_STEPS = 12   # consecutive steps (3 days) the series must stay outside the range

# Bounds for plotting only, not used in the blow-up detection
BOUNDS = {"t2m": [90, 600],
        "u10m": [-80, 75],
        "msl": [80000, 150000],
        "z500": [22000, 118000],
        "t500": [100, 550],
        "q500": [-0.05, 0.025],
        "u300": [-140, 230],
        "t100": [90, 480],
        "q100": [-4e-5, 5e-5]
        }


def detect_exponential_onset(
    y: np.ndarray,
    window_size: int = WINDOW_SIZE,
    r2_threshold: float = R2_THRESHOLD,
    slope_min: float = SLOPE_MIN,
    is_valid=None,
) -> tuple[np.ndarray, int | None]:
    """
    Detect when exponential growth begins in a 1-D time series.

    `is_valid(onset)` optionally rejects a detected onset, in which case the
    scan continues with the next windows.

    Returns onset_index, the index into the original (NaN-including) array, or None if no growth was detected.
    """
    y = np.array(y, dtype=float)

    valid = ~np.isnan(y)
    orig_idx = np.where(valid)[0]
    y = y[valid]

    for i in range(window_size, len(y)):
        seg = y[i - window_size : i]
        if seg.min() < 0:                # shift the values to take the log of positive values
            seg = seg - 1.1 * seg.min()
        window = np.log(np.abs(seg) + 1e-10)
        X = np.arange(window_size).reshape(-1, 1)
        reg = LinearRegression().fit(X, window)
        r2 = reg.score(X, window)
        if np.abs(reg.coef_[0]) > slope_min and r2 > r2_threshold:
            onset = orig_idx[i - window_size]
            if is_valid is None or is_valid(onset):
                return onset

    return None


def is_sustained(series: xr.DataArray, onset: int, window_size: int,
                 growing: bool) -> bool:
    """
    This function tests whether the timeseries stays past the midpoint of the segment detected as exploding:
    above the midpoint for the spatial max (`growing`), below it for the spatial min.

    It is not used in the current version because the `leaves_range` check plays a similar role. The function is
    kept for future exploration of alternative settings 
    """
    end = onset + window_size
    if end >= series.size:
        return True   # the segment runs to the end of the record; nothing follows

    midpoint = 0.5 * (float(series[onset]) + float(series[end]))
    tail = series[end:]

    # DataArray.min/max skip NaNs, which the centred rolling mean leaves at the
    # ends of the series.
    return float(tail.min()) > midpoint if growing else float(tail.max()) < midpoint


def era5_bounds(var: str, margin: float = ERA5_MARGIN) -> tuple[float, float]:
    """ERA5 1979-2020 range of `var` widened by `margin` times its width on each side
    (-inf, inf if the variable has no ERA5 range)."""
    if var not in ERA5_RANGE:
        return -np.inf, np.inf
    lo, hi = ERA5_RANGE[var]
    return lo - margin * (hi - lo), hi + margin * (hi - lo)


def leaves_range(series: xr.DataArray, onset: int, window_size: int, bound: float,
                 growing: bool, horizon: int = ERA5_HORIZON_LEAVE) -> bool:
    """
    Whether the series leaves the ERA5 range within `horizon` steps of the onset and
    stays outside for at least ERA5_MIN_STEPS consecutive steps: above `bound` for the
    spatial max (`growing`), below it for the spatial min.
    """
    tail = series.values[onset:]
    outside = np.concatenate([[False], tail > bound if growing else tail < bound, [False]])
    starts = np.where(np.diff(outside.astype(int)) == 1)[0]
    ends = np.where(np.diff(outside.astype(int)) == -1)[0]
    return bool(np.any((starts < horizon) & (ends - starts >= ERA5_MIN_STEPS)))


def detect_blowup(p_min: xr.DataArray, p_max: xr.DataArray,
                  window_size: int = WINDOW_SIZE,
                  r2_threshold: float = R2_THRESHOLD,
                  slope_min: float = SLOPE_MIN,
                  sustained: bool = True,
                  bounds: tuple[float, float] = (-np.inf, np.inf),
                  horizon: float = ERA5_HORIZON_LEAVE) -> tuple[int | None, int | None]:
    """
    Onset steps (it_min, it_max) of the blow-up of the spatial min and max
    series (dim `lead_time`), None where no blow-up is detected. `bounds` is the
    (lower, upper) value the min / max series has to cross within `horizon` windows of the onset.
    """
    p_min_smooth = p_min.rolling(lead_time=SMOOTH, center=True).mean()
    p_max_smooth = p_max.rolling(lead_time=SMOOTH, center=True).mean()

    # Detect the exponential onset, check if it leaves the ERA5 range (and is sustained, if requested),
    # and continue searching for later onsets if not
    it_min = detect_exponential_onset(
        p_min_smooth.values, window_size=window_size,
        r2_threshold=r2_threshold, slope_min=slope_min,
        is_valid=lambda it: (leaves_range(p_min_smooth, it, window_size, bounds[0], growing=False, horizon=horizon)
                             and (not sustained or is_sustained(p_min_smooth, it, window_size, growing=False))),
    )
    it_max = detect_exponential_onset(
        p_max_smooth.values, window_size=window_size,
        r2_threshold=r2_threshold, slope_min=slope_min,
        is_valid=lambda it: (leaves_range(p_max_smooth, it, window_size, bounds[1], growing=True, horizon=horizon)
                             and (not sustained or is_sustained(p_max_smooth, it, window_size, growing=True))),
    )
    return it_min, it_max



def plot_blowup(var, model_name, t_pred, p_min, p_max, p_mean, t_era5, era5_min, era5_max,
                era5_mean, it_exp_min, it_exp_max, window_size, out_path):
    """Spatial min-max envelope of the rollout and of ERA5 against valid time, with the
    detected exploding segments and the ERA5 1979-2020 range (as in the notebook)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p_min_smooth = p_min.rolling(lead_time=SMOOTH, center=True).mean()
    p_max_smooth = p_max.rolling(lead_time=SMOOTH, center=True).mean()
    color = COLOR_MODEL.get(model_name, 'tab:blue')

    fig, ax = plt.subplots(figsize=(9, 3.5))

    ax.fill_between(
        t_era5,
        era5_min,
        era5_max,
        color=COLOR_MODEL['ERA5'], alpha=0.12, label='ERA5 spatial min-max',
    )
    ax.plot(
        t_era5, era5_mean,
        color=COLOR_MODEL['ERA5'], lw=0.8, label='ERA5 spatial mean',
    )

    ax.fill_between(
        t_pred,
        p_min.values,
        p_max.values,
        color=color, alpha=0.12, label=f'{model_name} spatial min-max',
    )
    ax.plot(
        t_pred, p_mean.values,
        color=color, lw=0.8, label=f'{model_name} spatial mean',
    )

    if it_exp_min is not None:
        ax.plot(t_pred, p_min_smooth.values, color='tab:red', alpha=0.35, lw=0.8,
                label=f'{model_name} rolling spatial min')
        ax.plot(
            t_pred[it_exp_min : it_exp_min + window_size],
            p_min.values[it_exp_min : it_exp_min + window_size],
            'r--', lw=2,
            label=f'Onset (min) → {np.datetime_as_string(t_pred[it_exp_min], unit="D")}',
        )

    if it_exp_max is not None:
        ax.plot(t_pred, p_max_smooth.values, color='tab:blue', alpha=0.35, lw=0.8,
                label=f'{model_name} rolling spatial max')
        ax.plot(
            t_pred[it_exp_max : it_exp_max + window_size],
            p_max.values[it_exp_max : it_exp_max + window_size],
            'b--', lw=2,
            label=f'Onset (max) → {np.datetime_as_string(t_pred[it_exp_max], unit="D")}',
        )

    it_exp = min((v for v in [it_exp_min, it_exp_max] if v is not None), default=None)
    blowup_days = it_exp / 4 if it_exp is not None else None
    title_suffix = f'blow-up at {blowup_days:.0f} days' if blowup_days else 'no blow-up'

    if var in ERA5_RANGE:
        for i, y in enumerate(era5_bounds(var)):
            ax.axhline(y, color='tab:gray', ls=':', lw=1,
                       label=f'ERA5 min ; max range ± {ERA5_MARGIN:.0%}' if i == 0 else None)

    if var in BOUNDS:
        ylims = ax.get_ylim()
        ylims = [max(ylims[0], BOUNDS[var][0]), min(ylims[1], BOUNDS[var][1])]
        ax.set_ylim(ylims)
    ax.set_xlim(t_pred[0], t_pred[-1])
    ax.set_xlabel('Date')
    ax.set_ylabel(var.replace('_', ' '))
    ax.set_title(f'{VARS_LATEX.get(var, var)} — {model_name} — {title_suffix}')
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main(model_name=None, variables=None, initial_time=None, output_dir="outputs", save_plot=False):
    if model_name is None:  # called from CLI
        parser = argparse.ArgumentParser()
        parser.add_argument("--model_name",   required=True,
                            help="Model directory name under ROLLOUT_ROOT, e.g. GraphCast.")
        parser.add_argument("--variables",    nargs="+", default=DEFAULT_VARIABLES)
        parser.add_argument("--initial_time", required=True,
                            help="Initial date of the rollout, YYYY-MM-DD.")
        parser.add_argument("--output_dir",   default="outputs")
        parser.add_argument("--save_plot",    action="store_true",
                            help=f"Save one diagnostic plot per variable in {PLOT_DIR}.")
        args = parser.parse_args()
        model_name   = args.model_name
        variables    = args.variables
        initial_time = args.initial_time
        output_dir   = args.output_dir
        save_plot    = args.save_plot
    variables = variables or DEFAULT_VARIABLES

    pred_path = rollout_path(model_name, initial_time)

    print(f"Opening {pred_path} …")
    ds_pred = xr.open_zarr(pred_path, consolidated=False)
    if model_name == 'DLESyM':  # drop the input steps (msl is zero-filled there)
        ds_pred = ds_pred.sel(lead_time=ds_pred.lead_time >= np.timedelta64(0, 'h'))
    ds_pred = ds_pred.isel(lead_time=slice(0, N_STEPS))
    if save_plot:
        from utils import open_era5
        ds_era5 = open_era5()

    out_path = Path(output_dir) / f"blowup_metrics_{initial_time}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        df_blowup = pd.read_csv(out_path, index_col=0)
    else:
        df_blowup = pd.DataFrame(columns=DEFAULT_VARIABLES, dtype=float)
    for var in variables:
        if var not in df_blowup.columns:
            df_blowup[var] = np.nan
    df_blowup.loc[model_name, variables] = np.nan  # reset the variables recomputed now

    for var in variables:
        if var not in ds_pred:
            print(f'{var}: not found in the rollout, skipping.')
            continue

        pred = ds_pred[var].isel(time=0)
        params = dict(window_size=WINDOW_SIZE, 
                        r2_threshold=R2_THRESHOLD,
                        slope_min=SLOPE_MIN_VAR.get(var, SLOPE_MIN),
                        sustained=False, # option is left for exploration of alternative settings
                        horizon=ERA5_HORIZON_LEAVE)
        if model_name == 'FourCastNet':  # blow-up is too early for a 30-day window
            params.update(window_size=4 * 6, horizon=30)

        # Spatial min / max; most of the time is spent loading the data here
        p_min, p_max = dask.compute(pred.min(dim=['lat', 'lon']), pred.max(dim=['lat', 'lon']))

        it_exp_min, it_exp_max = detect_blowup(p_min, p_max, bounds=era5_bounds(var), **params)
        it_exp = min((v for v in [it_exp_min, it_exp_max] if v is not None), default=None)

        if it_exp is None:
            print(f'{model_name} {VARS_LATEX.get(var, var)}: no blow-up detected')
            df_blowup.loc[model_name, var] = NO_BLOWUP_DAYS
        else:
            print(f'{model_name} {VARS_LATEX.get(var, var)}: blow-up at day {int(it_exp / 4)}')
            df_blowup.loc[model_name, var] = int(it_exp / 4)

        if save_plot:
            p_mean = pred.mean(dim=['lat', 'lon']).compute()
            # ERA5 at the valid times of the rollout
            t_pred = pred.time.values + pred.lead_time.values
            era5 = ds_era5[var].sel(time=ds_era5.time.values[np.isin(ds_era5.time.values, t_pred)])
            era5_min, era5_max, era5_mean = dask.compute(
                era5.min(dim=['lat', 'lon']), era5.max(dim=['lat', 'lon']), era5.mean(dim=['lat', 'lon']))
            plot_blowup(var, model_name, t_pred, p_min, p_max, p_mean, era5.time.values,
                        era5_min.values, era5_max.values, era5_mean.values,
                        it_exp_min, it_exp_max, params["window_size"],
                        PLOT_DIR / f"blowup_{model_name}_{var}_{initial_time}.png")

    df_blowup.to_csv(out_path)
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
