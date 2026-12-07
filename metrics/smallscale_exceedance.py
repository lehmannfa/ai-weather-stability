"""
Metric 3 — Small-scale exceedance.

First lead day at which the small-scale energy of the rollout leaves the range
reached by ERA5. This range is defined by the zonal Fourier spectrum averaged over the small-scale band
(SMALL_BANDS, 10-400 km by default). 

An exceedance only counts if it is sustained for MIN_SUSTAIN steps, and a rollout that already exceeds
the threshold within MAX_SPINUP is flagged (SPINUP_EXCEEDANCE_DAYS) rather than
dated. Non-finite spectra (blown-up fields) count as exceeding.

The spectra of each rollout (all wavenumbers, every 6-hourly step) are computed once
and cached in SPECTRA_DIR, so changing the band or the ERA5 reference only re-reads
the cache. The ERA5 reference per-variable spectra (1990-2019) is computed in spectra/era5_spectra_years.py.

Usage
-----
    python metrics/smallscale_exceedance.py \\
        --model_name   GraphCast \\
        --initial_time 2024-01-01 \\
        --variables    t2m z500 \\
        --band         10 400 \\
        --output_dir   outputs \\
        --save_plot

Output
------
    <output_dir>/smallscale_metrics_<initial_time>.csv
    (smallscale_<lo>-<hi>km_metrics_<initial_time>.csv for a non-default band)

    Rows: models, columns: variables. Values are the lead day of the first sustained
    exceedance; NO_EXCEEDANCE_DAYS means no exceedance, SPINUP_EXCEEDANCE_DAYS means
    the threshold is already exceeded within MAX_SPINUP, NaN means the variable is not
    in the rollout. Rows of other models already in the file are kept.

    Cache: SPECTRA_DIR/<model>/spectrum_<model>_<initial_time>.nc (lead_time x wavenumber)
    With --save_plot: plots/smallscale/smallscale_<model>_<var>_<initial_time>.png
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

import numpy as np
import pandas as pd
import xarray as xr

from utils import DEFAULT_VARIABLES, VARS_LATEX, SMALL_BANDS, MEDIUM_BANDS, LARGE_BANDS, FOURIER_DIR, ERA5_NAMES
from metrics.blowup_time import rollout_path
from spectra.compute_spectra import calculate_energy_spectrum
from spectra.era5_spectra_years import era5_spectra_path

SPECTRA_DIR = FOURIER_DIR / "rollouts"
PLOT_DIR    = Path(__file__).resolve().parents[1] / "plots" / "smallscale"

# ERA5 reference spectra (1990-2019) of a variable (short name), source of the threshold
ERA5_REF_PATH = lambda var: era5_spectra_path(var, "1990-01-01", "2020-01-01", FOURIER_DIR)
# By default, use the maximum value of the 1990-2019 period, except for Q100 where we use the 99.9th percentile
THRESHOLD_QUANTILE = {"q100": 0.999}
# Plot only: ERA5 spectra over the period of the rollouts (spectra/era5_spectra_years.py
# --start 2021-01-01 --end 2026-06-01); the climatological envelope uses ERA5_REF_PATH
ERA5_TARGET_PATH = lambda var: era5_spectra_path(var, "2021-01-01", "2026-06-01", FOURIER_DIR)
R = 4   # temporal downsampling of the plots (one point per day)

COLOR_MODEL = {
    'ERA5':         'black',
    'Aurora':       'tab:cyan',
    'SFNO':         'tab:green',
    'Pangu6':       'tab:pink',
    'GraphCast':    'tab:purple',
    'FourCastNet':  'tab:olive',
    'FuXi':         'tab:brown',
    'AIFS':         'tab:red',
    'DLESyM':       'tab:orange',
}

NO_EXCEEDANCE_DAYS     = 730   # value written when the threshold is never exceeded (2-year rollout)
SPINUP_EXCEEDANCE_DAYS = 0     # value written when it is already exceeded within MAX_SPINUP
N_STEPS     = 2928                     # 6-hourly steps kept from each rollout (2 years)
BATCH       = 4 * 30                   # steps loaded at once to compute the spectra (only for the computational time, does not impact results)
MIN_SUSTAIN = np.timedelta64(30, 'D')  # an exceedance must last that long
MAX_SPINUP  = np.timedelta64(1, 'D')   # exceedance before that: broken from the start


def era5_name(var: str) -> str:
    """ERA5 long name of `var`, e.g. z500 -> geopotential_500 (plot titles)."""
    name, level = ERA5_NAMES[var]
    return name if level is None else f"{name}_{level}"


def band_mean(spect: xr.DataArray, band: list[int]) -> xr.DataArray:
    """Mean of the spectrum over the wavelengths band[0]-band[1] km."""
    return spect.sel(wavenumber=slice(1 / band[1], 1 / band[0])).mean(dim="wavenumber")


def era5_threshold(var: str, band: list[int]) -> float:
    """Maximum (THRESHOLD_QUANTILE for q100) over all 6-hourly 1990-2019 ERA5 steps
    of the band-mean spectrum."""
    with xr.open_dataset(ERA5_REF_PATH(var)) as ds:
        series = band_mean(ds[var], band).load()
    if var in THRESHOLD_QUANTILE:
        return float(series.quantile(THRESHOLD_QUANTILE[var]))
    return float(series.max())


def rollout_spectrum(pred: xr.DataArray) -> xr.DataArray:
    """Spectrum (lead_time, wavenumber) of a (lead_time, lat, lon) rollout, BATCH steps at a time."""
    pred = pred.rename({"lat": "latitude", "lon": "longitude"})
    spectra = []
    for i in range(0, pred.lead_time.size, BATCH):
        field = pred.isel(lead_time=slice(i, i + BATCH)).compute()
        spectra.append(calculate_energy_spectrum(field).astype("float32"))
    spect = xr.concat(spectra, dim="lead_time")
    spect.attrs = {}
    return spect


def load_spectra(model_name: str, initial_time: str, ds_pred: xr.Dataset,
                 variables: list[str]) -> xr.Dataset:
    """Cached spectra of the rollout; the variables not cached yet are computed and added."""
    path = SPECTRA_DIR / model_name / f"spectrum_{model_name}_{initial_time}.nc"
    ds_spect = xr.load_dataset(path) if path.exists() else xr.Dataset()
    missing = [v for v in variables if v in ds_pred and v not in ds_spect]
    if not missing:
        return ds_spect

    for var in missing:
        print(f"{model_name} {VARS_LATEX.get(var, var)}: computing spectra …", flush=True)
        ds_spect[var] = rollout_spectrum(ds_pred[var].isel(time=0))
    ds_spect.attrs = {"model": model_name, "initial_time": initial_time,
                      "source": str(rollout_path(model_name, initial_time))}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.nc")
    ds_spect.to_netcdf(tmp)
    tmp.rename(path)
    print(f"Saved spectra → {path}")
    return ds_spect


def exceedance_day(series: xr.DataArray, threshold: float,
                   min_sustain=MIN_SUSTAIN, max_spinup=MAX_SPINUP) -> int | None:
    """Lead day of the first exceedance of `threshold` sustained for `min_sustain`,
    SPINUP_EXCEEDANCE_DAYS if exceeded within `max_spinup`, None if never."""
    leads  = series.lead_time.values
    exceed = ~(series.values <= threshold)   # NaN / inf count as exceeding

    # The model must stay below the ERA5 maximum over the first `max_spinup`,
    # otherwise it is already broken at the start of the rollout and dating
    # the exceedance is not meaningful.
    if exceed[leads <= max_spinup].any():
        return SPINUP_EXCEEDANCE_DAYS

    for i in np.flatnonzero(exceed):
        if leads[-1] - leads[i] < min_sustain:
            break                                    # not enough data left to confirm
        window = (leads >= leads[i]) & (leads <= leads[i] + min_sustain)
        if exceed[window].all():
            return int(leads[i] / np.timedelta64(1, 'D'))
    return None


def clim_envelope(var: str) -> tuple[xr.DataArray, xr.DataArray]:
    """Climatological mean and range per (dayofyear, hour) of the smoothed 1990-2019 spectra."""
    with xr.open_dataset(ERA5_REF_PATH(var)) as ds:
        clim = ds[var].load()
    grouped = clim.rolling(time=16, center=True).mean().groupby(['time.dayofyear', 'time.hour'])
    return grouped.mean(), grouped.max() - grouped.min()


def era5_target(var: str) -> xr.DataArray:
    """ERA5 spectra (time, wavenumber) from 2021-01-01 to 2026-06-01."""
    with xr.open_dataset(ERA5_TARGET_PATH(var)) as ds:
        return ds[var].load()


def plot_smallscale(spect, day, threshold, var, model_name, initial_time, band, out_path):
    """Three-panel band-energy plot of notebooks/02_spectra_bands.ipynb (large / medium /
    small scales), with the exceedance day as a vertical line on every panel and the
    threshold as a horizontal line on the small-scale panel."""
    import matplotlib.pyplot as plt

    t0 = np.datetime64(initial_time)
    pred = spect.assign_coords(time=t0 + spect.lead_time).swap_dims(lead_time='time')
    xvalues_pred = pred.time[::R]
    clim_mean, clim_range = clim_envelope(var)
    target = era5_target(var)
    # ERA5 target where it covers the rollout
    xvalues = target.time.sel(time=slice(xvalues_pred.values[0], xvalues_pred.values[-1]))[::R]

    def _clim_band(sign, bands, times):
        """Climatological envelope (mean ± range) for a band, aligned to times."""
        return band_mean((clim_mean + sign * clim_range)
                         .sel(dayofyear=times.dt.dayofyear, hour=times.dt.hour), bands)

    small_title = (f'Small scales (< {band[1]} km)' if band[0] == SMALL_BANDS[0]
                   else f'Small scales ({band[0]}-{band[1]} km)')
    if day is None:
        day_str = f'$>$ {NO_EXCEEDANCE_DAYS}'
    elif day == SPINUP_EXCEEDANCE_DAYS:
        day_str = 'n/a'
    else:
        day_str = str(day)
    bands_titles = [
        (LARGE_BANDS,  f'Large scales (> {LARGE_BANDS[0]} km)'),
        (MEDIUM_BANDS, f'Medium scales ({MEDIUM_BANDS[0]}-{MEDIUM_BANDS[1]} km)'),
        (band,         small_title + f" - exceed = {day_str} days"),
    ]
    color = COLOR_MODEL.get(model_name, 'tab:blue')

    fig, axs = plt.subplots(3, 1, figsize=(8, 6.5), sharex=True, dpi=100)
    fig.subplots_adjust(left=0.1, bottom=0.1, right=0.95, top=0.85, hspace=0.25)

    for ax, (bands, title) in zip(axs, bands_titles):
        # Climatological envelope
        ax.fill_between(xvalues_pred, _clim_band(-1, bands, xvalues_pred), _clim_band(+1, bands, xvalues_pred),
                        color='tab:grey', alpha=0.3, label='Climatology' if ax == axs[0] else '_nolegend_')

        # ERA5 target
        ax.plot(xvalues, band_mean(target.sel(time=xvalues), bands),
                'k:', label='Reference ERA5' if ax == axs[0] else '_nolegend_')
        ylims_ref = ax.get_ylim()

        # Model prediction
        ax.plot(xvalues_pred, band_mean(pred.sel(time=xvalues_pred), bands),
                color=color, label=model_name if ax == axs[0] else '_nolegend_')
        ylims_pred = ax.get_ylim()

        # Small-scale exceedance day
        if day is not None:
            ax.axvline(t0 + np.timedelta64(day, 'D'), color='tab:red', ls='--', lw=1,
                       label='Small-scale exceedance' if ax == axs[0] else '_nolegend_')

        ylim_top = min(ylims_pred[1], 2 * ylims_ref[1])
        # Exceedance threshold (ERA5 maximum or quantile), kept in view
        if ax == axs[-1]:
            thr_label = (f'ERA5 {100 * THRESHOLD_QUANTILE[var]:g}th percentile'
                         if var in THRESHOLD_QUANTILE else 'ERA5 maximum')
            ax.axhline(threshold, color='tab:red', ls=':', lw=1, label=thr_label)
            ylim_top = max(ylim_top, 1.1 * threshold)
        ax.set_ylim([
            max(0, min(ylims_ref[0], ylims_pred[0])),
            ylim_top,
        ])
        ax.set_ylabel('Energy')
        ax.set_title(title)

    axs[-1].set_xlim([t0, pred.time.values[-1]])  # first and final date of the rollout
    fig.legend(loc='upper center', ncols=5, bbox_to_anchor=(0.5, 0.95), fontsize='small')

    parts = era5_name(var).rsplit('_', 1)
    if len(parts) == 2 and parts[1].isdigit():
        var_title = f"{parts[0].replace('_', ' ')} at {parts[1]} hPa"
    else:
        var_title = era5_name(var).replace('_', ' ')
    fig.suptitle(f"{model_name} - {var_title}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main(model_name=None, variables=None, initial_time=None, output_dir="outputs",
         band=None, save_plot=False):
    if model_name is None:  # called from CLI
        parser = argparse.ArgumentParser()
        parser.add_argument("--model_name",   required=True,
                            help="Model directory name under ROLLOUT_ROOT, e.g. GraphCast.")
        parser.add_argument("--variables",    nargs="+", default=DEFAULT_VARIABLES)
        parser.add_argument("--initial_time", required=True,
                            help="Initial date of the rollout, YYYY-MM-DD.")
        parser.add_argument("--output_dir",   default="outputs")
        parser.add_argument("--band",         nargs=2, type=int, default=SMALL_BANDS,
                            help="Wavelength band in km (min max).")
        parser.add_argument("--save_plot",    action="store_true",
                            help=f"Save one diagnostic plot per variable in {PLOT_DIR}.")
        args = parser.parse_args()
        model_name   = args.model_name
        variables    = args.variables
        initial_time = args.initial_time
        output_dir   = args.output_dir
        band         = args.band
        save_plot    = args.save_plot
    variables = variables or DEFAULT_VARIABLES
    band = list(band or SMALL_BANDS)

    pred_path = rollout_path(model_name, initial_time)
    print(f"Opening {pred_path} …")
    ds_pred = xr.open_zarr(pred_path, consolidated=False)
    # Drop the initial condition (and DLESyM's negative lead times)
    ds_pred = ds_pred.sel(lead_time=ds_pred.lead_time > np.timedelta64(0))
    ds_pred = ds_pred.isel(lead_time=slice(0, N_STEPS))

    ds_spect = load_spectra(model_name, initial_time, ds_pred, variables)

    tag = "" if band == list(SMALL_BANDS) else f"_{band[0]}-{band[1]}km"
    out_path = Path(output_dir) / f"smallscale{tag}_metrics_{initial_time}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        df_small = pd.read_csv(out_path, index_col=0)
    else:
        df_small = pd.DataFrame(columns=DEFAULT_VARIABLES, dtype=float)
    for var in variables:
        if var not in df_small.columns:
            df_small[var] = np.nan
    df_small.loc[model_name, variables] = np.nan  # reset the variables recomputed now

    for var in variables:
        if var not in ds_spect:
            print(f'{var}: not found in the rollout, skipping.')
            continue

        series = band_mean(ds_spect[var], band)
        threshold = era5_threshold(var, band)
        day = exceedance_day(series, threshold)

        if day is None:
            print(f'{model_name} {VARS_LATEX.get(var, var)}: no exceedance (threshold {threshold:.3g})')
            df_small.loc[model_name, var] = NO_EXCEEDANCE_DAYS
        else:
            print(f'{model_name} {VARS_LATEX.get(var, var)}: exceedance at day {day} (threshold {threshold:.3g})')
            df_small.loc[model_name, var] = day

        if save_plot:
            plot_smallscale(ds_spect[var], day, threshold, var, model_name, initial_time, band,
                            PLOT_DIR / f"smallscale{tag}_{model_name}_{var}_{initial_time}.png")

    df_small.to_csv(out_path)
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
