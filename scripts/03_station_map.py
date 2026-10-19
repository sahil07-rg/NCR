"""Working map of NCR stations, plus a nearest-neighbour distance histogram.

Input : data/meta/ncr_stations.csv
        data/meta/ncr_stations_selected.csv (optional; drawn if present)
Output: outputs/figures/station_map.png
        outputs/figures/station_spacing.png

This is a working figure (no basemap or boundaries). The paper figure will add
district boundaries and an India inset drawn with the official outline.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MM = 1 / 25.4  # A4 portrait usable width is 160 mm
AGENCY_COLOURS = {"DPCC": "#1f77b4", "IITM": "#d62728", "CPCB": "#17becf",
                  "HSPCB": "#2ca02c", "UPPCB": "#ff7f0e", "RSPCB": "#9467bd"}


def nearest_km(df):
    lat, lon = np.radians(df.latitude.values), np.radians(df.longitude.values)
    a = (np.sin((lat[:, None] - lat) / 2) ** 2
         + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2)
    d = 2 * 6371.0 * np.arcsin(np.sqrt(a))
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1)


def main():
    st = pd.read_csv(os.path.join(ROOT, "data/meta/ncr_stations.csv"))
    sel_path = os.path.join(ROOT, "data/meta/ncr_stations_selected.csv")
    selected = set(pd.read_csv(sel_path).location) if os.path.exists(sel_path) else set()

    fig, axes = plt.subplots(1, 2, figsize=(160 * MM, 85 * MM),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    for ax, sub, title in [(axes[0], st, "(a) NCR"),
                           (axes[1], st[st.core_ncr], "(b) Delhi and adjoining districts")]:
        for agency, g in sub.groupby("agency"):
            ax.scatter(g.longitude, g.latitude, s=12, label=agency, alpha=0.85, edgecolor="none",
                       color=AGENCY_COLOURS.get(agency, "0.5"))
        if selected:
            s = sub[sub.station.isin(selected)]
            ax.scatter(s.longitude, s.latitude, s=40, facecolor="none", edgecolor="k", lw=0.7,
                       label="Selected")
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Longitude (°E)", fontsize=7)
        ax.set_ylabel("Latitude (°N)", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.set_aspect(1 / np.cos(np.radians(sub.latitude.mean())))
        ax.grid(lw=0.3, alpha=0.5)
    axes[0].legend(fontsize=6, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "outputs/figures/station_map.png"), dpi=300)

    nn = nearest_km(st[st.core_ncr])
    fig, ax = plt.subplots(figsize=(80 * MM, 60 * MM))
    ax.hist(nn, bins=np.arange(0, nn.max() + 1, 1), color="0.4")
    ax.axvline(1.0, color="r", lw=0.8, ls="--")
    ax.set_xlabel("Distance to nearest station (km)", fontsize=7)
    ax.set_ylabel("Stations", fontsize=7)
    ax.set_title(f"Core NCR, n = {len(nn)}; median {np.median(nn):.1f} km", fontsize=7)
    ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "outputs/figures/station_spacing.png"), dpi=300)
    print("Wrote outputs/figures/station_map.png and station_spacing.png")


if __name__ == "__main__":
    main()
