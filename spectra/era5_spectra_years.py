"""
ERA5 zonal Fourier spectra of one variable over a long period (e.g. 1990–2019),
the reference of the small-scale exceedance metric (metrics/smallscale_exceedance.py).

Reads the ERA5 dataset (AIWS_ERA5_PATH, WeatherBench2 format, see the README), keeps the 6-hourly steps and
computes the spectra month by month. Each month is written to its own
part file, which is skipped when it already exists: a job that hits its time limit
can simply be resubmitted. At the end, the parts are concatenated into one file.

Cost: the pressure-level fields of WB2 are stored with all 37 levels per chunk, so
one 6-hourly step of z500 / t500 / q500 / u300 / t100 / q100 reads ~150 MB, i.e.
~6.7 TB per variable for 1990–2019 (the surface variables are 37 times cheaper).
The 9 variables can be run in parallel, one process per variable.

Usage
-----
    python spectra/era5_spectra_years.py --variable z500 \\
        --start 1990-01-01 --end 2020-01-01 --threads 32

Output
------
    <out_dir>/Fourier_spectrum_era5_<start>-<end>_<variable>.nc
        DataArray <variable> (time, wavenumber), coordinate wavelength (km)
    <out_dir>/parts/<variable>/<first>-<last step>.nc   (one per month, kept for resuming)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

import dask
import pandas as pd
import xarray as xr

from spectra.compute_spectra import calculate_energy_spectrum
from utils import ERA5_NAMES, ERA5_PATH, FOURIER_DIR

ERA5_FILE = str(ERA5_PATH)
OUT_DIR   = str(FOURIER_DIR)


def era5_spectra_path(variable: str, start: str, end: str, out_dir: str = OUT_DIR) -> Path:
    """Final per-variable spectrum file written by this script."""
    return Path(out_dir) / f"Fourier_spectrum_era5_{start}-{end}_{variable}.nc"


def era5_field(variable: str) -> xr.DataArray:
    """ERA5 field of `variable` (short name), dims (time, latitude, longitude)."""
    name, level = ERA5_NAMES[variable]
    ds = xr.open_zarr(ERA5_FILE)
    return ds[name] if level is None else ds[name].sel(level=level, drop=True)


def month_spectrum(da: xr.DataArray, threads: int) -> xr.DataArray:
    """Spectrum of the 6-hourly fields of one month, float32."""
    with dask.config.set(scheduler="threads", num_workers=threads):
        field = da.compute()
    spect = calculate_energy_spectrum(field).astype("float32")
    spect.attrs = {}
    return spect


def main():
    parser = argparse.ArgumentParser(description="ERA5 spectra of one variable over a long period.")
    parser.add_argument("--variable", required=True, choices=list(ERA5_NAMES),
                        help="Short variable name, e.g. t2m or z500.")
    parser.add_argument("--start", default="1990-01-01", help="First day (included).")
    parser.add_argument("--end",   default="2020-01-01", help="Last day (excluded).")
    parser.add_argument("--out_dir", default=OUT_DIR)
    parser.add_argument("--threads", type=int, default=32, help="Dask threads used to read the fields.")
    args = parser.parse_args()

    da = era5_field(args.variable)

    parts_dir = Path(args.out_dir) / "parts" / args.variable
    parts_dir.mkdir(parents=True, exist_ok=True)

    t_vec = pd.date_range(args.start, args.end, freq="6h", inclusive="left")
    parts = []
    for month, t_month in t_vec.groupby(t_vec.to_period("M")).items():
        # Named after the steps it holds, so that a partial month (short test run) is never
        # reused as a full one
        part = parts_dir / f"{t_month[0]:%Y%m%dT%H}-{t_month[-1]:%Y%m%dT%H}.nc"
        parts.append(part)
        if part.exists():
            continue
        spect = month_spectrum(da.sel(time=t_month), args.threads)
        spect.name = args.variable
        tmp = part.with_suffix(".tmp.nc")
        spect.to_netcdf(tmp)
        tmp.rename(part)  # a part only exists once complete
        print(f"{args.variable} {month}: {len(t_month)} steps → {part}", flush=True)

    ds_out = xr.open_mfdataset(parts, combine="nested", concat_dim="time").load()
    ds_out.attrs = {
        "source":     ERA5_FILE,
        "time_start": args.start,
        "time_end":   args.end,
        "time_step":  "6h",
    }
    out_path = era5_spectra_path(args.variable, args.start, args.end, args.out_dir)
    ds_out.to_netcdf(out_path)
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
