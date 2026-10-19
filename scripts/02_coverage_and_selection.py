"""Read raw CPCB daily files, compute coverage per station, and select stations.

Input : data/raw/cpcb_daily/*.xlsx | *.xls | *.csv   (one file per station, 24-hour averages)
        data/meta/ncr_stations.csv                    (from 01_build_station_list.py)
Output: data/interim/cpcb_daily_ncr.csv               (location, date, PM2.5, RH, WS, WD, AT, RF)
        outputs/tables/station_coverage.csv
        data/meta/ncr_stations_selected.csv
        outputs/figures/coverage_heatmap.png

File naming: put the CPCB site id in the file name if you can (e.g. site_301_2024.xlsx).
Otherwise the station is matched by the name in the file header or the file name.

Selection rule (decided before looking at results):
  1. PM2.5 daily coverage >= MIN_COVERAGE over the study period, raw values, before any filling.
  2. Station pairs closer than MIN_SEPARATION_KM: keep the one with higher coverage.
"""
import difflib
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
START, END = "2024-01-01", "2024-12-31"
MIN_COVERAGE = 0.75
MIN_SEPARATION_KM = 1.0

# Plausible daily-mean ranges; values outside are set to NaN (not clipped).
PLAUSIBLE = {
    "PM2.5": (1, 1000), "RH": (1, 100), "WS": (0, 30),
    "WD": (0, 360), "AT": (-5, 50), "RF": (0, 500),
}
# Header text (lower-case, units stripped) -> our column name.
COLUMN_ALIASES = {
    "pm2.5": "PM2.5", "pm25": "PM2.5",
    "rh": "RH", "relative humidity": "RH",
    "ws": "WS", "wind speed": "WS",
    "wd": "WD", "wind direction": "WD",
    "at": "AT", "temp": "AT", "temperature": "AT", "ambient temperature": "AT",
    "rf": "RF", "rainfall": "RF",
}
# The CPCB Excel export never includes WS, even for WS-only requests (checked 2026-10-19).
# Wind speed comes from ERA5 (u10, v10) instead, so a missing WS column is expected.
NOT_EXPORTED = {"WS"}
DATE_HEADERS = {"from date", "timestamp", "date", "from date time", "datetime"}
DATE_FORMATS = ["%d-%m-%Y %H:%M", "%d-%m-%Y", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
                "%Y-%m-%d", "%d/%m/%Y %H:%M", "%d/%m/%Y"]


def load_raw_table(path):
    """Return (header_lines, DataFrame) for a CPCB export, whatever its preamble length."""
    if path.lower().endswith((".xlsx", ".xls")):
        raw = pd.read_excel(path, header=None, dtype=str)
    else:
        # Title lines above the table break delimiter sniffing, so find the header line first.
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
        h = next((i for i, ln in enumerate(lines)
                  if re.split(r"[,;\t]", ln)[0].strip().strip('"').lower() in DATE_HEADERS), None)
        if h is None:
            raise ValueError("no header row starting with 'From Date' / 'Timestamp' / 'Date'")
        sep = max([",", ";", "\t"], key=lines[h].count)
        table = pd.read_csv(path, skiprows=h, sep=sep, dtype=str, encoding_errors="replace")
        table.columns = [str(c).strip() for c in table.columns]
        return lines[:h], table
    first_col = raw.iloc[:, 0].fillna("").str.strip().str.lower()
    hits = first_col[first_col.isin(DATE_HEADERS)].index
    if len(hits) == 0:
        raise ValueError("no header row starting with 'From Date' / 'Timestamp' / 'Date'")
    h = hits[0]
    preamble = [" ".join(v for v in row if isinstance(v, str)) for row in raw.iloc[:h].values]
    table = raw.iloc[h + 1:].copy()
    table.columns = [str(c).strip() for c in raw.iloc[h]]
    return preamble, table.reset_index(drop=True)


def parse_dates(series, path):
    s = series.astype(str).str.strip()
    for fmt in DATE_FORMATS:
        d = pd.to_datetime(s, format=fmt, errors="coerce")
        if d.notna().mean() > 0.95:
            return d.dt.normalize()
    raise ValueError(f"unrecognised date format, e.g. {s.iloc[0]!r}")


def standardise_columns(table):
    out = {}
    for col in table.columns[1:]:
        key = re.sub(r"\(.*?\)", "", col).strip().lower()
        name = COLUMN_ALIASES.get(key)
        if name and name not in out:
            out[name] = pd.to_numeric(table[col].replace({"None": None, "NA": None, "": None}),
                                      errors="coerce")
    return pd.DataFrame(out)


def match_station(path, preamble, stations):
    fname = os.path.basename(path)
    m = re.search(r"site_?(\d+)", fname, re.I)
    if m:
        hit = stations[stations.site_id == f"site_{m.group(1)}"]
        if len(hit):
            return hit.iloc[0], "site_id"
    norm = lambda x: re.sub(r"[^a-z0-9]", "", x.lower())
    names = {norm(n): n for n in stations.station}
    for text in preamble + [os.path.splitext(fname)[0]]:
        t = norm(text)
        exact = [n for k, n in names.items() if k and k in t]
        if len(exact) == 1:
            return stations[stations.station == exact[0]].iloc[0], "name"
    close = difflib.get_close_matches(norm(os.path.splitext(fname)[0]), names.keys(), n=1, cutoff=0.6)
    if close:
        return stations[stations.station == names[close[0]]].iloc[0], "fuzzy"
    return None, None


def pairwise_km(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    a = (np.sin((lat[:, None] - lat) / 2) ** 2
         + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def main():
    stations = pd.read_csv(os.path.join(ROOT, "data/meta/ncr_stations.csv"))
    files = sorted(f for ext in ("xlsx", "xls", "csv")
                   for f in glob.glob(os.path.join(ROOT, f"data/raw/cpcb_daily/*.{ext}")))
    if not files:
        sys.exit("No files in data/raw/cpcb_daily/. Download the CPCB 2024 daily files first (see README).")

    frames, problems, dropped_cols = [], [], []
    for path in files:
        try:
            preamble, table = load_raw_table(path)
            st, how = match_station(path, preamble, stations)
            if st is None:
                raise ValueError("could not match to a station in ncr_stations.csv")
            df = standardise_columns(table)
            if df.empty:
                raise ValueError(f"no known parameter columns; columns are {list(table.columns)}")
            # The CPCB Excel export can drop a requested parameter (seen with WS).
            asked = next((re.sub(r"^parameter[s]?\s*[:,]?\s*", "", ln.strip(), flags=re.I)
                          for ln in preamble if re.match(r"\s*parameter", ln, re.I)), "")
            asked = {COLUMN_ALIASES.get(p.strip().lower()) for p in re.split(r"[,;]", asked)} - {None}
            for col in sorted(asked - set(df.columns) - NOT_EXPORTED):
                dropped_cols.append((os.path.basename(path), st.station, col))
            df.insert(0, "date", parse_dates(table.iloc[:, 0], path))
            df.insert(0, "location", st.station)
            n_rows = len(df)
            df = df.dropna(subset=["date"])
            df = df[(df.date >= START) & (df.date <= END)]
            # Several rows per day (e.g. hourly file by mistake) -> daily mean, and say so.
            if df.date.duplicated().any():
                problems.append((os.path.basename(path), "multiple rows per day; averaged to daily"))
                df = df.groupby(["location", "date"], as_index=False).mean(numeric_only=True)
            frames.append(df)
            if how == "fuzzy":
                problems.append((os.path.basename(path), f"fuzzy-matched to '{st.station}', check it"))
            print(f"  {os.path.basename(path)} -> {st.station} [{how}], {n_rows} rows read, {len(df)} in period")
        except Exception as e:  # report every bad file, keep going
            problems.append((os.path.basename(path), str(e)))

    if not frames:
        sys.exit("No file could be read:\n" + "\n".join(f"  {f}: {p}" for f, p in problems))
    data = pd.concat(frames, ignore_index=True)
    # Several files per station (e.g. WS exported separately, or a year split in halves):
    # merge column by column. Where two files disagree on a value, keep the first and report it.
    keys = ["location", "date"]
    for col in data.columns.difference(keys):
        n_vals = data.dropna(subset=[col]).groupby(keys)[col].nunique()
        if (n_vals > 1).any():
            problems.append(("(all)", f"{col}: {(n_vals > 1).sum()} station-days with different values "
                                      f"in different files; kept the first"))
    data = data.groupby(keys, as_index=False).first().sort_values(keys, ignore_index=True)
    if "PM2.5" not in data:
        sys.exit("No file contains PM2.5.")
    no_pm = data.groupby("location")["PM2.5"].apply(lambda s: s.isna().all())
    for loc in no_pm[no_pm].index:
        problems.append((loc, "no PM2.5 in any file for this station"))
    # Requested parameters the export dropped, unless another file for the station supplies them.
    for fname, loc, col in dropped_cols:
        if col not in data or data.loc[data.location == loc, col].isna().all():
            problems.append((fname, f"requested {col} but the export has no {col} column; "
                                    f"export {col} on its own for {loc}"))

    # Implausible and negative values -> NaN. No gap filling at this stage.
    for col, (lo, hi) in PLAUSIBLE.items():
        if col in data:
            bad = ~data[col].between(lo, hi) & data[col].notna()
            data.loc[bad, col] = np.nan
    # Flat-lined sensor: same PM2.5 value 4+ days running -> NaN from the 4th day.
    run = data.groupby("location")["PM2.5"].transform(
        lambda s: s.groupby((s != s.shift()).cumsum()).cumcount())
    data.loc[run >= 3, "PM2.5"] = np.nan

    # Full daily grid so missing days count as missing.
    days = pd.date_range(START, END, freq="D")
    grid = pd.MultiIndex.from_product([data.location.unique(), days], names=["location", "date"])
    data = data.set_index(["location", "date"]).reindex(grid).reset_index()

    os.makedirs(os.path.join(ROOT, "data/interim"), exist_ok=True)
    data.to_csv(os.path.join(ROOT, "data/interim/cpcb_daily_ncr.csv"), index=False)

    # Coverage table
    cov = data.groupby("location").agg(
        **{f"cov_{c}": (c, lambda s: s.notna().mean()) for c in ["PM2.5", "RH", "WS", "WD", "AT", "RF"] if c in data},
        first_pm25=("PM2.5", lambda s: data.loc[s.dropna().index, "date"].min()),
        longest_gap_days=("PM2.5", lambda s: s.isna().astype(int).groupby(s.notna().cumsum()).sum().max()),
    ).reset_index()
    cov = cov.merge(stations, left_on="location", right_on="station", how="left").drop(columns="station")

    # Selection
    cov["selected"] = cov["cov_PM2.5"] >= MIN_COVERAGE
    cov["reason"] = np.where(cov.selected, "", f"PM2.5 coverage < {MIN_COVERAGE:.0%}")
    sel = cov[cov.selected].sort_values("cov_PM2.5", ascending=False)
    D = pairwise_km(sel.latitude.values, sel.longitude.values)
    dropped = set()
    for i in range(len(sel)):
        for j in range(i + 1, len(sel)):
            if D[i, j] < MIN_SEPARATION_KM and sel.index[i] not in dropped and sel.index[j] not in dropped:
                dropped.add(sel.index[j])  # j has lower coverage (sorted)
                cov.loc[sel.index[j], "reason"] = (f"{D[i, j]:.2f} km from {sel.iloc[i].location} "
                                                   f"(higher coverage)")
    cov.loc[list(dropped), "selected"] = False

    cov = cov.sort_values(["selected", "cov_PM2.5"], ascending=False)
    cov.to_csv(os.path.join(ROOT, "outputs/tables/station_coverage.csv"), index=False)
    chosen = cov[cov.selected]
    chosen.to_csv(os.path.join(ROOT, "data/meta/ncr_stations_selected.csv"), index=False)

    # Monthly PM2.5 coverage heatmap
    m = (data.assign(month=data.date.dt.to_period("M"))
         .groupby(["location", "month"])["PM2.5"].apply(lambda s: s.notna().mean()).unstack())
    m = m.loc[cov.location]
    fig_h = min(max(3, 0.16 * len(m) + 1.2), 9.7)  # A4 portrait: 160 mm wide, <= 247 mm tall
    fig, ax = plt.subplots(figsize=(6.3, fig_h))
    im = ax.imshow(m.values, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(m.shape[1]))
    ax.set_xticklabels([p.strftime("%b") for p in m.columns], fontsize=7)
    ax.set_yticks(range(len(m)))
    ax.set_yticklabels([("* " if s else "") + n[:38] for n, s in zip(m.index, cov.selected)], fontsize=5)
    ax.set_title(f"Daily PM2.5 availability by month, {START[:4]} (* = selected)", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).set_label("Fraction of days", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "outputs/figures/coverage_heatmap.png"), dpi=300)

    print(f"\nFiles read: {len(frames)}/{len(files)}   station-days: {len(data)}")
    print(f"Selected: {len(chosen)} of {len(cov)} stations "
          f"(coverage >= {MIN_COVERAGE:.0%}, >= {MIN_SEPARATION_KM} km apart)")
    print(chosen.groupby("district").size().to_string())
    missing = sorted(set(stations.station) - set(cov.location))
    if missing:
        print(f"\n{len(missing)} stations in ncr_stations.csv have no file yet.")
    if problems:
        print("\nPROBLEMS (fix before moving on):")
        for f, p in problems:
            print(f"  {f}: {p}")


if __name__ == "__main__":
    main()
