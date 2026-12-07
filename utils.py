"""
Shared constants and helpers used across spectra and metrics scripts.
"""
import os
from pathlib import Path

import numpy as np
import xarray as xr

# ── Data locations ───────────────────────────────────────────────────────────
# Each location can be set with the environment variable given below; by default
# everything is looked up under data/ in the repository (see README, "Data locations").
REPO_DIR = Path(__file__).resolve().parent


def _env_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


DATA_DIR     = _env_path("AIWS_DATA_DIR", REPO_DIR / "data")
# Model rollouts: <ROLLOUT_ROOT>/<model_name>/rollout_pred_<model_name>_..._tmp.zarr (see rollout_path)
ROLLOUT_ROOT = _env_path("AIWS_ROLLOUT_ROOT", DATA_DIR / "rollouts")
# ERA5 in the WeatherBench2 format (0.25°, dims (time, level, latitude, longitude), ERA5 long variable
# names, at least 6-hourly): the single ERA5 dataset of the repository, read with open_era5
# (periods needed: see README, "Required data")
ERA5_PATH     = _env_path("AIWS_ERA5_PATH", DATA_DIR / "era5" / "era5_weatherbench_format.zarr")
# WeatherBench2 ERA5 climatology 1990-2019 (6-hourly), used by the loss of seasonality
WB2_CLIM_PATH = _env_path("AIWS_WB2_CLIM_PATH", DATA_DIR / "era5" / "ERA5-climatology-1990-2019-6h.zarr")
# Fourier spectra: ERA5 reference spectra, and rollout spectra cached in <FOURIER_DIR>/rollouts
FOURIER_DIR   = _env_path("AIWS_SPECTRA_DIR", DATA_DIR / "spectra")

# ── Spatial scale bands (km) ─────────────────────────────────────────────────
SMALL_BANDS        = [10,    400]
MEDIUM_BANDS       = [400,  1000]
MEDIUM_LARGE_BANDS = [1000, 5000]
LARGE_BANDS        = [5000, 50000]

# ── Variable display names ────────────────────────────────────────────────────
VARS_LATEX = {
    "t2m":  "T2m",
    "u10m": "U10m",
    "msl":  "MSLP",
    "t500": "T500",
    "q500": "Q500",
    "z500": "Z500",
    "u300": "U300",
    "t100": "T100",
    "q100": "Q100",
}

DEFAULT_VARIABLES = [
    "t2m",
    "u10m",
    "msl",
    "z500",
    "t500",
    "q500",
    "u300",
    "t100",
    "q100",
]

# Short name -> (ERA5 long name in the WeatherBench2 format, pressure level or None)
ERA5_NAMES = {
    "t2m":  ("2m_temperature", None),
    "u10m": ("10m_u_component_of_wind", None),
    "msl":  ("mean_sea_level_pressure", None),
    "z500": ("geopotential", 500),
    "t500": ("temperature", 500),
    "q500": ("specific_humidity", 500),
    "u300": ("u_component_of_wind", 300),
    "t100": ("temperature", 100),
    "q100": ("specific_humidity", 100),
}

COLOR_MODEL = {
    'ERA5':         'black',
    'Aurora':       'tab:cyan',
    'SFNO':         'tab:green',
    'Pangu':        'tab:pink',
    'Pangu6':       'tab:pink',
    'GraphCast':    'tab:purple',
    'FourCastNet':  'tab:olive',
    'FuXi':         'tab:brown',
    'AIFS':         'tab:red',
    'DLESyM':      'tab:orange',
}


def rollout_path(model_name: str, init_date: str) -> Path:
    """Path of the zarr rollout of `model_name` started at `init_date` (YYYY-MM-DD)."""
    root = ROLLOUT_ROOT / model_name
    if model_name == 'FourCastNet':
        return root / f"rollout_pred_{model_name}_custom_{init_date}x1_240steps_tmp.zarr"
    if model_name == 'DLESyM':  # 2-year rollouts (183 steps of 4 days), else the older 8-year ones
        path = root / f"rollout_pred_{model_name}_ARCO_{init_date}T00x1_183steps_tmp.zarr"
        return path if path.exists() else root / f"rollout_pred_{model_name}_ARCO_{init_date}T00x1_732steps_tmp.zarr"
    if model_name == 'FuXi':
        return root / f"rollout_pred_{model_name}_WB2_{init_date}T00x1_2928steps_tmp.zarr"
    return root / f"rollout_pred_{model_name}_ARCO_{init_date}T00x1_2928steps_tmp.zarr"


def open_era5(variables: list[str] = DEFAULT_VARIABLES) -> xr.Dataset:
    """ERA5 (ERA5_PATH) with the short variable names of the rollouts: dims (time, lat, lon),
    6-hourly (00, 06, 12, 18 UTC), latitudes from 90 to -90 as in the rollouts."""
    ds = xr.open_zarr(ERA5_PATH).rename({"latitude": "lat", "longitude": "lon"})
    ds_era5 = xr.Dataset({
        v: ds[name] if level is None else ds[name].sel(level=level, drop=True)
        for v, (name, level) in ERA5_NAMES.items() if v in variables
    })
    ds_era5 = ds_era5.sel(time=ds_era5.time.dt.hour % 6 == 0)
    return ds_era5.sortby("lat", ascending=False)


def era5_rollout(init_date: str, n_steps: int = 2928,
                 variables: list[str] = DEFAULT_VARIABLES) -> xr.Dataset:
    """ERA5 arranged like a rollout started at `init_date` (YYYY-MM-DD): dims (time=1, lead_time, lat, lon),
    6-hourly lead times 0 to n_steps. Used to run the notebooks with model_name = 'ERA5'."""
    t0 = np.datetime64(init_date, "ns")
    lead_time = np.arange(n_steps + 1) * np.timedelta64(6, "h")
    ds = open_era5(variables).sel(time=t0 + lead_time)
    ds = ds.assign_coords(lead_time=("time", lead_time)).swap_dims(time="lead_time").drop_vars("time")
    return ds.expand_dims(time=[t0])
