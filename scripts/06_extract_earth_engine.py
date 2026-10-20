"""Extract satellite and static covariates for the selected stations from Google Earth Engine.

Input : data/meta/ncr_stations_selected.csv
Output: data/interim/ee_maiac_granules.csv   one row per station x MAIAC granule (raw, unfilled)
        data/interim/maiac_daily.csv         daily AOD and CWV per station + number of granules
        data/interim/ndvi_16day.csv          MOD13A1 NDVI per station x 16-day composite (raw)
        data/interim/static_covariates.csv   elevation, population density per station
        outputs/tables/aod_missingness.csv   share of station-days without AOD, by month

Setup (once): `earthengine authenticate`, and set your Cloud project:
    export EE_PROJECT=your-cloud-project-id
Run:
    .venv/bin/python scripts/06_extract_earth_engine.py

Sources and processing (same as the earlier pipeline):
- AOD, CWV: MODIS MAIAC MCD19A2 C6.1 granules (MODIS/061/MCD19A2_GRANULES), bands
  Optical_Depth_055 and Column_WV, mean over a 500 m buffer at 1 km scale, scale factor 0.001.
  Terra and Aqua granules of the same day are averaged to one daily value. No gap filling here.
- NDVI: MOD13A1 (500 m, 16-day), scale 0.0001; forward-filled to daily later, in feature building.
- Elevation: SRTMGL1_003 (30 m), buffer mean. Population: GPWv4.11 density 2020, buffer mean.
"""
import os
import sys

import ee
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
START, END = "2024-01-01", "2025-01-01"          # END exclusive
NDVI_START, NDVI_END = "2023-12-01", "2025-02-01"  # composites overlapping 2024
BUFFER_M = 500
OUT = os.path.join(ROOT, "data/interim")


def station_collections(st):
    buffered, points = [], []
    for _, r in st.iterrows():
        p = ee.Geometry.Point([float(r.longitude), float(r.latitude)])
        buffered.append(ee.Feature(p.buffer(BUFFER_M), {"location": r.location}))
        points.append(ee.Feature(p, {"location": r.location}))
    return ee.FeatureCollection(buffered), ee.FeatureCollection(points)


def per_image(fc, scale):
    """Mean and pixel count of every band over each station geometry, tagged with image time."""
    reducer = ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True)

    def f(img):
        return img.reduceRegions(collection=fc, reducer=reducer, scale=scale).map(
            lambda feat: feat.set({"time_utc": img.date().format("YYYY-MM-dd'T'HH:mm"),
                                   "image_id": img.get("system:index")}))
    return f


def fetch(fc_expr, label):
    """Pull a FeatureCollection to pandas; computeFeatures pages through large results."""
    df = ee.data.computeFeatures({"expression": fc_expr, "fileFormat": "PANDAS_DATAFRAME"})
    df = df.drop(columns=[c for c in df.columns if c == "geo"], errors="ignore")
    print(f"  {label}: {len(df)} rows")
    return df


def maiac(fc_buf):
    """MAIAC granules, one month at a time (keeps each request small)."""
    frames = []
    months = pd.date_range(START, END, freq="MS")
    for a, b in zip(months[:-1], months[1:]):
        ic = (ee.ImageCollection("MODIS/061/MCD19A2_GRANULES")
              .filterDate(a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d"))
              .filterBounds(fc_buf)
              .select(["Optical_Depth_055", "Column_WV"]))
        samples = ic.map(per_image(fc_buf, 1000)).flatten()
        # Keep rows where at least one band has a retrieval; cloud/fog pixels are masked by MAIAC.
        samples = samples.filter(ee.Filter.Or(ee.Filter.notNull(["Optical_Depth_055_mean"]),
                                              ee.Filter.notNull(["Column_WV_mean"])))
        frames.append(fetch(samples, f"MAIAC {a:%Y-%m}"))
    g = pd.concat(frames, ignore_index=True)
    g = g.rename(columns={"Optical_Depth_055_mean": "aod_raw", "Optical_Depth_055_count": "aod_pixels",
                          "Column_WV_mean": "cwv_raw", "Column_WV_count": "cwv_pixels"})
    g["AOD"] = g.aod_raw * 0.001
    g["CWV"] = g.cwv_raw * 0.001
    g["time_utc"] = pd.to_datetime(g.time_utc)
    g["date"] = g.time_utc.dt.strftime("%Y-%m-%d")
    return g[["location", "date", "time_utc", "image_id", "AOD", "aod_pixels", "CWV", "cwv_pixels"]]


def main():
    project = os.environ.get("EE_PROJECT")
    if not project:
        sys.exit("Set EE_PROJECT to your Earth Engine Cloud project id (export EE_PROJECT=...).")
    ee.Initialize(project=project)

    st = pd.read_csv(os.path.join(ROOT, "data/meta/ncr_stations_selected.csv"))
    fc_buf, _ = station_collections(st)
    os.makedirs(OUT, exist_ok=True)
    print(f"{len(st)} stations, {START} to {END} (exclusive)")

    # 1. MAIAC AOD and CWV
    g = maiac(fc_buf)
    g.sort_values(["location", "time_utc"]).to_csv(os.path.join(OUT, "ee_maiac_granules.csv"), index=False)
    daily = (g.groupby(["location", "date"])
               .agg(AOD=("AOD", "mean"), CWV=("CWV", "mean"),
                    n_granules_aod=("AOD", "count"), n_granules_cwv=("CWV", "count"))
               .reset_index())
    grid = pd.MultiIndex.from_product([st.location, pd.date_range(START, END, inclusive="left")
                                       .strftime("%Y-%m-%d")], names=["location", "date"])
    daily = daily.set_index(["location", "date"]).reindex(grid).reset_index()
    daily[["n_granules_aod", "n_granules_cwv"]] = daily[["n_granules_aod", "n_granules_cwv"]].fillna(0).astype(int)
    daily.to_csv(os.path.join(OUT, "maiac_daily.csv"), index=False)

    miss = (daily.assign(month=daily.date.str[:7])
                 .groupby("month").agg(station_days=("AOD", "size"),
                                       aod_missing=("AOD", lambda s: s.isna().mean()),
                                       cwv_missing=("CWV", lambda s: s.isna().mean()))
                 .reset_index())
    tot = pd.DataFrame([{"month": "2024 (all)", "station_days": len(daily),
                         "aod_missing": daily.AOD.isna().mean(), "cwv_missing": daily.CWV.isna().mean()}])
    miss = pd.concat([miss, tot], ignore_index=True)
    miss.to_csv(os.path.join(ROOT, "outputs/tables/aod_missingness.csv"), index=False)
    print("\nAOD missing by month (raw, before any filling):")
    print(miss.assign(aod_missing=lambda d: (d.aod_missing * 100).round(1)).to_string(index=False))

    # 2. NDVI (16-day composites, raw)
    ndvi_ic = (ee.ImageCollection("MODIS/061/MOD13A1").filterDate(NDVI_START, NDVI_END)
               .filterBounds(fc_buf).select("NDVI"))
    n = fetch(ndvi_ic.map(per_image(fc_buf, 500)).flatten(), "NDVI")
    n = n.rename(columns={"mean": "ndvi_raw", "count": "ndvi_pixels"})
    n["NDVI"] = n.ndvi_raw * 0.0001
    n["date"] = pd.to_datetime(n.time_utc).dt.strftime("%Y-%m-%d")
    n[["location", "date", "NDVI", "ndvi_pixels"]].sort_values(["location", "date"]).to_csv(
        os.path.join(OUT, "ndvi_16day.csv"), index=False)

    # 3. Static covariates
    srtm = ee.Image("USGS/SRTMGL1_003").select("elevation")
    pop = (ee.ImageCollection("CIESIN/GPWv411/GPW_Population_Density")
           .filter(ee.Filter.date("2020-01-01", "2020-12-31")).first().select("population_density"))
    elev = fetch(srtm.reduceRegions(collection=fc_buf, reducer=ee.Reducer.mean(), scale=30), "elevation")
    popd = fetch(pop.reduceRegions(collection=fc_buf, reducer=ee.Reducer.mean(), scale=1000), "population")
    static = (elev[["location", "mean"]].rename(columns={"mean": "elevation"})
              .merge(popd[["location", "mean"]].rename(columns={"mean": "pop_density"}), on="location"))
    static.to_csv(os.path.join(OUT, "static_covariates.csv"), index=False)

    print(f"\nWrote maiac_daily.csv ({daily.AOD.notna().sum()} station-days with AOD of {len(daily)}), "
          f"ndvi_16day.csv ({len(n)} rows), static_covariates.csv ({len(static)} stations)")


if __name__ == "__main__":
    main()
