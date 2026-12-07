# Rollout Stability Metrics for AI Weather Models

Code for the paper [**Long-Rollout Stability in AI Weather Models: A Quantitative Benchmark and Analysis**](https://openreview.net/forum?id=GDBChfsv9N),
accepted at NeurIPS 2026 (Evaluations and Datasets Track).

**[Interactive plot viewer](https://lehmannfa.github.io/ai-weather-stability/)**: the diagnostic plots of the three
metrics for every model, variable and initial time of the paper.

![2 m temperature in the Arctic over 2-year rollouts of eight AI weather models, compared with ERA5: spatial mean and min / max range, with markers at the blow-up, loss of seasonality and small-scale artifacts](assets/t2m_arctic_overview.png)


This repository proposes three metrics to characterise the long-term stability
of autoregressive AI weather model rollouts over multi-year timescales.

| Metric | What it measures | Script |
|---|---|---|
| **Time of blow-up** | Onset of exponential growth of the spatial min / max of a field, leaving the ERA5 1979–2020 range | `metrics/blowup_time.py` |
| **Loss of seasonality** | First lead time at which the forecast-anomaly variance / ERA5-anomaly variance ratio exceeds an ERA5-based threshold | `metrics/loss_seasonality.py` |
| **Small-scale exceedance** | First lead time at which the small-scale (10–400 km) spectral energy leaves the range reached by ERA5 1990–2019 | `metrics/smallscale_exceedance.py` |

Each metric is given in days since the initial time, for each variable. 730 (the
length of the 2-year rollouts) means the event never happens; for the small-scale
exceedance, 0 means the threshold is already exceeded within the first day.

---

## Structure

```
ai-weather-stability/
├── utils.py                          # Data locations, constants, rollout file names, ERA5 reader
├── metrics/
│   ├── blowup_time.py                # Metric 1: time of blow-up
│   ├── loss_seasonality.py           # Metric 2: loss of seasonality
│   ├── smallscale_exceedance.py      # Metric 3: small-scale exceedance
│   └── run_all.py                    # Runs the three metrics for all rollouts of the study, in parallel
├── spectra/
│   ├── compute_spectra.py            # Zonal Fourier spectrum (calculate_energy_spectrum)
│   └── era5_spectra_years.py         # ERA5 reference spectra of one variable over a period
├── notebooks/                        # Figures of the paper (see below)
└── data/
    └── mse_era5_shifted/             # MSE decomposition of time-shifted ERA5 (seasonality threshold)
```

---

## Dependencies

```bash
pip install -r requirements.txt
```

---

## Required data

- **Model rollouts** as zarr stores in the format of Earth2Studio predictions:
  dimensions `(time, lead_time, lat, lon)`, with `time` of size 1 giving the initial
  time of the rollout and 6-hourly `lead_time`. Each variable is stored separately
  under its short name, with the pressure level in the name (`t2m`, `u10m`, `msl`,
  `z500`, `t500`, `q500`, `u300`, `t100`, `q100`). The metrics use the first 2 years
  (2928 steps). The file name of each rollout is given by `utils.rollout_path`.
- **ERA5 in the WeatherBench2 format**: a single zarr store at 0.25°, with dimensions
  `(time, level, latitude, longitude)` and the ERA5 long variable names
  (`2m_temperature`, `geopotential`, ...), at least 6-hourly. It is the only ERA5 dataset
  of the repository (read with `utils.open_era5`) and must cover:
  - **1990-01-01 to 2020-01-01**: the ERA5 reference spectra of the small-scale exceedance,
    computed with `spectra/era5_spectra_years.py`;
  - **2021-01-01 to 2026-06-01**: the period of the rollouts of the paper (initial times
    2022-01-01 to 2024-04-01, 2 years each), for the ERA5 reference of the loss of
    seasonality, the ERA5 target of the small-scale plots, the blow-up plots and the notebooks.

  The WeatherBench2 ERA5 store does not reach 2026; ARCO-ERA5 has the same format and
  covers both periods.
- **WeatherBench2 ERA5 climatology 1990–2019** (6-hourly, dimensions
  `(dayofyear, hour, latitude, longitude, level)`), used by the loss of seasonality.

The thresholds of the metrics (ERA5 range of the blow-up metric, ERA5 thresholds of the
loss of seasonality) are stored as constants at the top of the metric scripts, so the
metrics can be computed without recomputing them.


### Data locations

All input locations are defined in `utils.py`. By default they are looked up under
`data/` in the repository; each one can be changed with an environment variable:

| Variable | Default | Content |
|---|---|---|
| `AIWS_DATA_DIR` | `data/` | Parent folder of the defaults below |
| `AIWS_ROLLOUT_ROOT` | `data/rollouts/` | Model rollouts, `<model_name>/rollout_pred_<model_name>_..._tmp.zarr` (file names in `utils.rollout_path`) |
| `AIWS_ERA5_PATH` | `data/era5/era5_weatherbench_format.zarr` | ERA5 in the WeatherBench2 format (0.25°), see Required data |
| `AIWS_WB2_CLIM_PATH` | `data/era5/ERA5-climatology-1990-2019-6h.zarr` | WeatherBench2 ERA5 climatology 1990–2019 |
| `AIWS_SPECTRA_DIR` | `data/spectra/` | ERA5 reference spectra; rollout spectra are cached in `rollouts/` below it |

Set them in the environment before running the scripts or starting Jupyter, e.g.
`AIWS_ROLLOUT_ROOT=/path/to/rollouts python metrics/blowup_time.py ...`.

Metric CSVs are written to `outputs/` and plots to `plots/` in the repository.


---

## Computing the metrics

### Step 1 — ERA5 reference spectra (once)

Spectra of ERA5 1990–2019 for each variable: the threshold of the small-scale
exceedance and the climatological envelope of its plots. The script works month by
month and can be resubmitted if it stops (the months already done are skipped).

```bash
python spectra/era5_spectra_years.py --variable z500 \
    --start 1990-01-01 --end 2020-01-01 --threads 32
```

Output: `<AIWS_SPECTRA_DIR>/Fourier_spectrum_era5_1990-01-01-2020-01-01_z500.nc`.

The small-scale plots (`--save_plot` and notebooks 01–02) also show the ERA5 spectra
over the period of the rollouts, computed the same way:

```bash
python spectra/era5_spectra_years.py --variable z500 \
    --start 2021-01-01 --end 2026-06-01 --threads 32
```

Reading ERA5 is the expensive part (~6.7 TB per pressure-level variable with the
WeatherBench2 chunking, which stores all 37 levels together).

### Step 2 — The three metrics

Each metric is computed for one model and one initial time:

```bash
python metrics/blowup_time.py           --model_name GraphCast --initial_time 2024-01-01
python metrics/loss_seasonality.py      --model_name GraphCast --initial_time 2024-01-01
python metrics/smallscale_exceedance.py --model_name GraphCast --initial_time 2024-01-01
```

Common options:

- `--variables t2m z500 ...` — subset of the nine default variables (`utils.DEFAULT_VARIABLES`);
- `--output_dir outputs` — folder of the CSV files;
- `--save_plot` — also save one diagnostic figure per variable in `plots/<metric>/`;
- `--band 10 400` (small-scale exceedance only) — wavelength band in km.

Results are written to `<output_dir>/{blowup,seasonality,smallscale}_metrics_<initial_time>.csv`
(rows: models, columns: variables). Rows of other models already in the file are kept,
so the models can be run one by one. The small-scale exceedance caches the spectra of
each rollout in `<AIWS_SPECTRA_DIR>/rollouts/`.

`--save_plot` of the small-scale exceedance also needs the ERA5 spectra of 2021-01-01
to 2026-06-01 (Step 1).

### All rollouts of the study

`metrics/run_all.py` runs the three metrics for all models and initial times of the
paper (listed in the script) that are not yet in `outputs/`, many in parallel on one node,
and merges the results:

```bash
python metrics/run_all.py --dry_run          # list of the tasks only
python metrics/run_all.py --nproc 24 --threads_per_task 8
```

---

## Notebooks

Run the notebooks from the `notebooks/` folder, with the data locations set as above.
Set the model and initial time in the parameters cell.

**`01_spectra_loglog.ipynb`** — Log-log plot of the zonal power spectrum of each variable
at a chosen time step, compared with ERA5, with the large / medium / small scale bands.

**`02_spectra_bands.ipynb`** — Band-averaged spectral energy (large / medium / small
scales) as a function of time over the full rollout, with the ERA5 climatological
envelope and the threshold of the small-scale exceedance.

**`03_regional_timeseries.ipynb`** — Spatial min / mean / max of a field over the Arctic and
the Antarctic as a function of rollout time, compared with ERA5.

**`04_blowup_diagnostic.ipynb`** — Illustration of a blow-up: regional spatial min / mean / max
of a model rollout compared with ERA5 (paper figures of AIFS Z500 over the Arctic and North America).

**`05_seasonality_loss.ipynb`** — Illustration of the loss of seasonality: variance ratio
forecast / ERA5 with its threshold, and global spatial min / mean / max (paper figures of
Aurora and SFNO Q100); illustration of how the threshold was obtained from time-shifted ERA5
series (`data/mse_era5_shifted/`).

---

## Acknowledgments

The scientific content of this repository — the metric definitions, algorithmic
choices, and experimental results — was developed entirely by the authors.
The code was refactored and documented with the assistance of
[Claude](https://claude.ai) (Anthropic) to improve readability and
reproducibility. All scientific decisions, parameter choices, and
interpretations remain the authors' own.

---

## License

See `LICENSE`.

---

## Citation

```bibtex
@inproceedings{
lehmann2026longrollout,
title={Long-Rollout Stability in {AI} Weather Models: A Quantitative Benchmark and Analysis},
author={Fanny Lehmann and Firat Ozdemir and Yun Cheng and Torsten Hoefler and Sebastian Schemm and Benedikt Soja and Siddhartha Mishra},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems Evaluations and Datasets Track},
year={2026},
url={https://openreview.net/forum?id=GDBChfsv9N}
}
```
