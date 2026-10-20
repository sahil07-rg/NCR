"""Download ERA5-Land and ERA5 hourly data from the Copernicus CDS and make daily station values.

Input : data/meta/ncr_stations_selected.csv
Output: data/raw/era5/era5land_<YYYY-MM>.nc, era5_blh_<YYYY-MM>.nc   (hourly, NCR box; not in git)
        data/interim/era5_daily.csv
            location, date, AT, RH, RF, WS, WD, surface_pressure, PBLH_daily, PBLH_overpass

Setup (once): ~/.cdsapirc with your CDS url and key (never put the key in this repository), and
accept the licences for "ERA5-Land hourly" and "ERA5 hourly on single levels" on the CDS site.
Run:
    .venv/bin/python scripts/07_extract_era5.py            # downloads missing months, then processes
    .venv/bin/python scripts/07_extract_era5.py --no-download

Processing:
- ERA5-Land (0.1°): t2m, d2m, tp, u10, v10, sp. Nearest grid cell to each station.
  AT = t2m in °C; RH from t2m and d2m (Magnus); RF = daily total precipitation in mm
  (ERA5-Land tp is accumulated from 00 UTC, so it is de-accumulated to hourly first);
  WS = daily mean of hourly wind speed; WD = direction of the daily mean wind vector
  (meteorological, degrees the wind blows from); surface_pressure in hPa.
- ERA5 (0.25°): boundary layer height. PBLH_daily = IST-day mean; PBLH_overpass = mean of
  05:00 and 08:00 UTC (Terra and Aqua overpass times).
- Days are IST days (UTC+5:30), matching CPCB 24-hour averages: an IST day d covers the UTC
  hours 19:00 on d-1 to 18:00 on d. December 2023 is downloaded so 1 Jan 2024 is complete.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import xarray as xr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data/raw/era5")
MONTHS = ["2023-12"] + [f"2024-{m:02d}" for m in range(1, 13)]
LAND_VARS = ["2m_temperature", "2m_dewpoint_temperature", "total_precipitation",
             "10m_u_component_of_wind", "10m_v_component_of_wind", "surface_pressure"]
IST = pd.Timedelta(hours=5, minutes=30)


# ---------- download ----------

def area_for(st, margin=0.3):
    """CDS area [N, W, S, E] covering all stations plus a margin (degrees)."""
    return [round(st.latitude.max() + margin, 2), round(st.longitude.min() - margin, 2),
            round(st.latitude.min() - margin, 2), round(st.longitude.max() + margin, 2)]


def download(st):
    import cdsapi
    c = cdsapi.Client()
    area = area_for(st)
    os.makedirs(RAW, exist_ok=True)
    for ym in MONTHS:
        y, m = ym.split("-")
        days = [f"{d:02d}" for d in range(1, 32)]
        hours = [f"{h:02d}:00" for h in range(24)]
        jobs = [("reanalysis-era5-land", {"variable": LAND_VARS}, f"era5land_{ym}.nc"),
                ("reanalysis-era5-single-levels",
                 {"product_type": ["reanalysis"], "variable": ["boundary_layer_height"]}, f"era5_blh_{ym}.nc")]
        for dataset, extra, fname in jobs:
            target = os.path.join(RAW, fname)
            if os.path.exists(target):
                continue
            req = {"year": [y], "month": [m], "day": days, "time": hours, "area": area,
                   "data_format": "netcdf", "download_format": "unarchived", **extra}
            print(f"  requesting {fname} ...")
            c.retrieve(dataset, req, target)


# ---------- processing (pure functions, testable without CDS) ----------

def open_hourly(pattern):
    files = sorted(glob.glob(os.path.join(RAW, pattern)))
    if not files:
        raise FileNotFoundError(f"no files match {pattern} in {RAW}")
    parts = []
    for f in files:  # small files: load each fully, no dask needed
        ds = xr.load_dataset(f)
        # New CDS files use valid_time; older ones use time.
        if "valid_time" in ds.dims or "valid_time" in ds.coords:
            ds = ds.rename({"valid_time": "time"})
        parts.append(ds.drop_vars([v for v in ("number", "expver") if v in ds.variables]))
    return xr.concat(parts, dim="time").sortby("time")


def nearest_series(ds, st):
    """Hourly DataFrame (location, time_utc, variables...) from the cell nearest each station."""
    out = []
    for _, r in st.iterrows():
        cell = ds.sel(latitude=r.latitude, longitude=r.longitude, method="nearest")
        df = cell.to_dataframe().reset_index()
        df = df.drop(columns=[c for c in ("latitude", "longitude") if c in df.columns])
        df.insert(0, "location", r.location)
        df["cell_lat"], df["cell_lon"] = float(cell.latitude), float(cell.longitude)
        out.append(df.rename(columns={"time": "time_utc"}))
    return pd.concat(out, ignore_index=True)


def deaccumulate_tp(df):
    """ERA5-Land tp (m) is accumulated since 00 UTC; the 00 UTC value is the previous day's total.
    Returns hourly precipitation in mm for the hour ending at each time stamp."""
    df = df.sort_values(["location", "time_utc"]).copy()
    prev = df.groupby("location").tp.shift(1)
    hourly = df.tp - prev
    first_hour = df.time_utc.dt.hour == 1          # accumulation restarts after 00 UTC
    hourly = hourly.where(~first_hour, df.tp)
    df["rain_mm"] = (hourly.clip(lower=0) * 1000.0)  # tiny negative steps are packing noise
    return df


def relative_humidity(t_c, td_c):
    """Magnus formula (Alduchov & Eskridge 1996 coefficients), result in %."""
    a, b = 17.625, 243.04
    return 100.0 * np.exp(a * td_c / (b + td_c)) / np.exp(a * t_c / (b + t_c))


def ist_date(time_utc):
    return (time_utc + IST).dt.floor("D")


def daily_land(h):
    h = deaccumulate_tp(h)
    h["t_c"] = h.t2m - 273.15
    h["td_c"] = h.d2m - 273.15
    h["rh"] = relative_humidity(h.t_c, h.td_c).clip(upper=100)
    h["ws"] = np.hypot(h.u10, h.v10)
    h["date"] = ist_date(h.time_utc)
    g = h.groupby(["location", "date"])
    d = g.agg(AT=("t_c", "mean"), RH=("rh", "mean"), RF=("rain_mm", "sum"), WS=("ws", "mean"),
              u=("u10", "mean"), v=("v10", "mean"), surface_pressure=("sp", "mean"),
              n_hours=("t_c", "count")).reset_index()
    d["WD"] = (np.degrees(np.arctan2(-d.u, -d.v)) + 360) % 360
    d["surface_pressure"] = d.surface_pressure / 100.0
    return d.drop(columns=["u", "v"])


def daily_blh(h):
    h = h.copy()
    h["date"] = ist_date(h.time_utc)
    d = h.groupby(["location", "date"]).agg(PBLH_daily=("blh", "mean"), n_hours_blh=("blh", "count"))
    over = h[h.time_utc.dt.hour.isin([5, 8])].copy()
    over["date"] = over.time_utc.dt.floor("D")        # 05 and 08 UTC fall on the same IST date
    o = over.groupby(["location", "date"]).blh.mean().rename("PBLH_overpass")
    return d.join(o).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()

    st = pd.read_csv(os.path.join(ROOT, "data/meta/ncr_stations_selected.csv"))
    print(f"{len(st)} stations; CDS area [N, W, S, E] = {area_for(st)}")
    if not args.no_download:
        download(st)

    land = daily_land(nearest_series(open_hourly("era5land_*.nc"), st))
    blh = daily_blh(nearest_series(open_hourly("era5_blh_*.nc"), st))
    d = land.merge(blh, on=["location", "date"], how="outer")
    d = d[(d.date >= "2024-01-01") & (d.date <= "2024-12-31")]

    incomplete = d[(d.n_hours < 24) | (d.n_hours_blh < 24)]
    if len(incomplete):
        print(f"WARNING: {len(incomplete)} station-days with fewer than 24 hourly values")
    expected = len(st) * 366
    print(f"Station-days: {len(d)} (expected {expected})")
    d["date"] = d.date.dt.strftime("%Y-%m-%d")
    d.to_csv(os.path.join(ROOT, "data/interim/era5_daily.csv"), index=False)
    print(d.drop(columns=["location", "date"]).describe().loc[["min", "50%", "max"]].round(2).to_string())
    print(f"\nWrote data/interim/era5_daily.csv for {len(st)} stations")


if __name__ == "__main__":
    main()
