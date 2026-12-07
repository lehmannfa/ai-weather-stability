"""
Metric 2 — Time of loss of seasonality.

Decomposes the latitude-weighted MSE of the rollout against ERA5 into the
forecast-anomaly variance, the observation-anomaly variance and their
covariance, with anomalies taken against the ERA5 1990–2019 climatology.
Seasonality is declared lost at the first lead time where the ratio
var_fc / var_obs exceeds a per-variable threshold computed from shifted
ERA5 time series.

Operates on the physical zarr rollout. Illustration: notebooks/05_seasonality_loss.ipynb.

Usage
-----
    python metrics/loss_seasonality.py \\
        --model_name   GraphCast \\
        --initial_time 2024-01-01 \\
        --variables    t2m z500 \\
        --output_dir   outputs \\
        --save_plot

Output
------
    <output_dir>/seasonality_metrics_<initial_time>.csv

    Rows: models, columns: variables. Values are the first day at which
    var_fc / var_obs exceeds the ERA5 threshold; NO_EXCEEDANCE_DAYS means the
    threshold is never exceeded, NaN means the variable is not in the rollout.
    Rows of other models already in the file are kept.

    With --save_plot: plots/seasonality/seasonality_<model>_<var>_<initial_time>.png
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

from utils import DEFAULT_VARIABLES, VARS_LATEX, COLOR_MODEL, ERA5_NAMES, rollout_path, open_era5, WB2_CLIM_PATH

CLIM_PATH   = WB2_CLIM_PATH
PLOT_DIR     = Path(__file__).resolve().parents[1] / "plots" / "seasonality"

NO_EXCEEDANCE_DAYS = 730    # value written when the threshold is never exceeded (2-year rollout)
N_STEPS            = 2928   # 6-hourly steps kept from each rollout (2 years)

# Thresholds to detect loss of seasonality, computed from shifted ERA5 time series
ERA5_THRESHOLDS = {
    "t2m":  5.462685,
    "u10m": 1.873122,
    "msl":  2.527491,
    "z500": 2.784388,
    "t500": 2.691704,
    "q500": 1.761883,
    "u300": 1.893657,
    "t100": 6.065977,
    "q100": 6.304902,
}




def open_climatology(variables: list[str]) -> xr.Dataset:
    """ERA5 1990-2019 6-hourly climatology of `variables`, renamed to the short names."""
    ds_clim = xr.open_zarr(CLIM_PATH)
    ds_clim = ds_clim.rename({'latitude': 'lat', 'longitude': 'lon'})
    return xr.Dataset({
        v: ds_clim[name] if level is None else ds_clim[name].sel(level=level, drop=True)
        for v, (name, level) in ERA5_NAMES.items() if v in variables
    })


def mse_decomposition(fc: xr.DataArray, obs: xr.DataArray,
                      clim: xr.DataArray) -> xr.Dataset:
    """Latitude-weighted decomposition of the MSE into forecast-anomaly variance,
    observation-anomaly variance and their covariance:

        MSE = <(f-c)^2> + <(o-c)^2> - 2 <(f-c)(o-c)>

    where f (`fc`) is the model forecast, o (`obs`) is the ERA5 reference, c (`clim`) is the climatology 

    Returns an xr.Dataset with the three terms plus their sum (the MSE).
    """
    a_f = fc - clim
    a_o = obs - clim
    dims = ('lat', 'lon')

    w = np.cos(np.deg2rad(fc.lat))
    w = w / w.mean()          # normalized so that the weighted mean is a true mean

    var_f = (w * a_f**2).mean(dims)
    var_o = (w * a_o**2).mean(dims)
    cov   = (w * a_f * a_o).mean(dims)

    return xr.Dataset({'var_fc': var_f,
                       'var_obs': var_o,
                       'cov': cov,
                       'mse': var_f + var_o - 2 * cov})


def compute_mse(ds_pred: xr.Dataset, ds_era5: xr.Dataset, ds_clim: xr.Dataset,
                variables: list[str], stride: int = 2) -> xr.Dataset:
    """
    MSE decomposition of every `stride`-th lead time of the rollout, with
    dims (lead_time, variable).
    `stride` is only used to reduce the computational time
    """
    dt_vec = ds_pred.lead_time.values[::stride]
    t0 = ds_pred.time.values[0]

    mse_list = []
    for dt in tqdm(dt_vec):
        t = t0 + dt
        ts = pd.Timestamp(t)

        # Most of the time is spent loading the data here
        fc_all = ds_pred[variables].sel(lead_time=dt).isel(time=0).drop_vars('time').load()
        obs_all = ds_era5[variables].sel(time=t).drop_vars('time').load()
        clim_all = ds_clim.sel(dayofyear=ts.dayofyear, hour=ts.hour).drop_vars(['dayofyear', 'hour']).load()

        per_var = [mse_decomposition(fc_all[v], obs_all[v], clim_all[v]) for v in variables]
        mse_list.append(xr.concat(per_var, dim=pd.Index(variables, name='variable')))

    return xr.concat(mse_list, dim='lead_time')


def first_exceedance_time(ds_mse: xr.Dataset, max_ratio: float,
                          min_days: float = 15) -> float | None:
    """
    Start `lead_time` (in days) of the first run of consecutive samples where
    var_fc / var_obs exceeds `max_ratio` for at least `min_days` (a run still open
    at the end of the record counts if it is that long), or None if there is none.
    """
    ratio = ds_mse['var_fc'] / ds_mse['var_obs']
    above = (ratio > max_ratio).values
    days = ds_mse.lead_time.values / np.timedelta64(1, 'D')
    dt = days[1] - days[0] if days.size > 1 else 0.5   # one sample spacing

    start = None
    for i, a in enumerate(above):
        if a and start is None:
            start = i
        if start is not None and (not a or i == above.size - 1):
            end = i if a else i - 1
            if days[end] - days[start] + dt >= min_days:
                return days[start]
            start = None
    return None


def plot_seasonality(ds_var, var, model_name, t0, t_end, out_path):
    """Anomaly variance ratio of one variable with its threshold and first exceedance,
    from the first to the final date `t0` -> `t_end` of the rollout (as in the notebook)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    color = COLOR_MODEL.get(model_name, 'k')
    ratio = ds_var['var_fc'] / ds_var['var_obs']
    days_exc = first_exceedance_time(ds_var, ERA5_THRESHOLDS[var])
    if model_name == 'DLESyM':  # fields are zero before and at the initial time (e.g. msl)
        ratio = ratio.sel(lead_time=ratio.lead_time > np.timedelta64(0, 'h'))

    fig, ax = plt.subplots(figsize=(9, 3.5))

    ax.plot(t0 + ratio.lead_time.values, ratio, color=color, lw=0.8, label=model_name)
    ax.axhline(ERA5_THRESHOLDS[var], color='tab:grey', ls='--', lw=1, label='ERA5 threshold')

    if days_exc is None:
        title_suffix = 'no exceedance'
    else:
        t_exc = t0 + pd.Timedelta(days=days_exc)
        ax.axvline(t_exc, color='tab:red', ls='--', lw=1,
                   label=f'First exceedance → {np.datetime_as_string(np.datetime64(t_exc), unit="D")}')
        title_suffix = f'first exceedance after {days_exc:.0f} days'

    ylims = ax.get_ylim()
    ax.set_ylim(max(0, ylims[0]), min(100, ylims[1]))
    ax.set_xlim(t0, t_end)
    ax.set_xlabel('Date')
    ax.set_ylabel(r"$\sigma^2_{fc} / \sigma^2_{obs}$")
    ax.set_title(f'{VARS_LATEX.get(var, var)} — {model_name} — {title_suffix}')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc='upper left')
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main(model_name=None, variables=None, initial_time=None, output_dir="outputs",
         save_plot=False):
    if model_name is None:  # called from CLI
        parser = argparse.ArgumentParser()
        parser.add_argument("--model_name",   required=True,
                            help="Model directory name under ROLLOUT_ROOT, e.g. GraphCast.")
        parser.add_argument("--variables",    nargs="+", default=DEFAULT_VARIABLES)
        parser.add_argument("--initial_time", required=True,
                            help="Initial date of the rollout, YYYY-MM-DD.")
        parser.add_argument("--output_dir",   default="outputs")
        parser.add_argument("--save_plot",    action="store_true",
                            help=f"Save one diagnostic plot per model in {PLOT_DIR}.")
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

    out_path = Path(output_dir) / f"seasonality_metrics_{initial_time}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        df_season = pd.read_csv(out_path, index_col=0)
    else:
        df_season = pd.DataFrame(columns=DEFAULT_VARIABLES, dtype=float)
    for var in variables:
        if var not in df_season.columns:
            df_season[var] = np.nan
    df_season.loc[model_name, variables] = np.nan  # reset the variables recomputed now

    for var in variables:
        if var not in ds_pred:
            print(f'{var}: not found in the rollout, skipping.')
    variables_found = [v for v in variables if v in ds_pred]

    if variables_found:
        ds_era5 = open_era5()
        ds_clim = open_climatology(variables_found)
        ds_mse = compute_mse(ds_pred, ds_era5, ds_clim, variables_found)

        for var in variables_found:
            days_exc = first_exceedance_time(ds_mse.sel(variable=var), ERA5_THRESHOLDS[var])

            if days_exc is None:
                print(f'{model_name} {VARS_LATEX.get(var, var)}: no exceedance detected')
                df_season.loc[model_name, var] = NO_EXCEEDANCE_DAYS
            else:
                print(f'{model_name} {VARS_LATEX.get(var, var)}: first exceedance at day {int(days_exc)}')
                df_season.loc[model_name, var] = int(days_exc)

        if save_plot:
            t0 = ds_pred.time.values[0]
            t_end = t0 + ds_pred.lead_time.values[-1]
            for var in variables_found:
                plot_seasonality(ds_mse.sel(variable=var), var, model_name, t0, t_end,
                                 PLOT_DIR / f"seasonality_{model_name}_{var}_{initial_time}.png")

    df_season.to_csv(out_path)
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
