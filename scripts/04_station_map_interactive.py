"""Interactive map of all CPCB CAAQMS stations in NCR (open in a browser).

Input : data/meta/ncr_stations.csv
        data/meta/ncr_stations_selected.csv (optional; selected stations get a black ring)
        data/raw/cpcb_daily/*site_<id>* (optional; stations with a downloaded file are marked)
Output: outputs/figures/station_map.html

Working map only. The background tiles are OpenStreetMap; the view is locked to NCR so no
international boundary is shown. Paper figures must use the official India outline instead.
"""
import glob
import json
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AGENCY_COLOURS = {"DPCC": "#1f77b4", "IITM": "#d62728", "CPCB": "#17becf",
                  "HSPCB": "#2ca02c", "UPPCB": "#ff7f0e", "RSPCB": "#9467bd"}
AGENCY_NAMES = {"DPCC": "Delhi Pollution Control Committee", "IITM": "IITM Pune (Delhi network)",
                "CPCB": "Central Pollution Control Board", "HSPCB": "Haryana SPCB",
                "UPPCB": "Uttar Pradesh PCB", "RSPCB": "Rajasthan SPCB"}

HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NCR CAAQMS Stations</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  :root { --bg: #ffffff; --fg: #1d1d1f; --muted: #5f6368; --panel: rgba(255,255,255,0.94); --line: #d0d4d9; }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) { --bg: #121417; --fg: #e8eaed; --muted: #a0a6ad; --panel: rgba(30,32,36,0.94); --line: #3a3f45; }
  }
  html, body { height: 100%; margin: 0; background: var(--bg); color: var(--fg);
               font: 14px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif; }
  #map { position: absolute; inset: 0; }
  .panel { background: var(--panel); color: var(--fg); border: 1px solid var(--line); border-radius: 8px;
           padding: 10px 12px; box-shadow: 0 1px 6px rgba(0,0,0,0.15); max-width: 280px; }
  .panel h1 { font-size: 15px; margin: 0 0 4px; }
  .panel p { margin: 0 0 6px; color: var(--muted); font-size: 12px; }
  .panel label { display: flex; align-items: center; gap: 6px; font-size: 12px; margin: 3px 0; cursor: pointer; }
  .dot { width: 11px; height: 11px; border-radius: 50%; display: inline-block; flex: none; }
  .ring { width: 11px; height: 11px; border-radius: 50%; display: inline-block; flex: none;
          border: 2px solid var(--fg); box-sizing: border-box; }
  .count { margin-left: auto; color: var(--muted); font-variant-numeric: tabular-nums; }
  .leaflet-popup-content { font-size: 12px; }
  .leaflet-popup-content b { font-size: 13px; }
  @media (max-width: 600px) { .panel { max-width: 200px; padding: 8px; } }
</style>
</head>
<body>
<div id="map"></div>
<script>
const STATIONS = __STATIONS__;
const COLOURS = __COLOURS__;
const NAMES = __NAMES__;

const map = L.map('map', { minZoom: 8, maxBounds: [[26.6, 75.3], [30.4, 78.6]], maxBoundsViscosity: 1.0 });
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
  maxZoom: 18, attribution: '&copy; OpenStreetMap contributors | Stations: CPCB CCR'
}).addTo(map);
L.control.scale({ imperial: false }).addTo(map);

const layers = {};
for (const s of STATIONS) {
  const colour = COLOURS[s.agency] || '#777';
  const m = L.circleMarker([s.latitude, s.longitude], {
    radius: s.core_ncr ? 6 : 7, color: s.selected ? '#000' : colour, weight: s.selected ? 2.5 : 1,
    fillColor: colour, fillOpacity: s.core_ncr ? 0.85 : 0.45
  }).bindPopup(
    `<b>${s.station}</b><br>${NAMES[s.agency] || s.agency}<br>` +
    `District: ${s.district}, ${s.state}<br>Site id: ${s.site_id}<br>` +
    `${s.latitude.toFixed(5)}, ${s.longitude.toFixed(5)}<br>` +
    `${s.dist_delhi_km} km from Connaught Place<br>` +
    `${s.core_ncr ? 'Core NCR' : 'Outer NCR'}` +
    `${s.downloaded ? '<br>2024 data downloaded' : ''}${s.selected ? '<br><b>Selected</b>' : ''}`
  ).bindTooltip(s.station, { direction: 'top', offset: [0, -6] });
  (layers[s.agency] = layers[s.agency] || L.layerGroup().addTo(map)).addLayer(m);
}
map.fitBounds(L.latLngBounds(STATIONS.map(s => [s.latitude, s.longitude])).pad(0.05));

const legend = L.control({ position: 'bottomleft' });  // top right would hide popups
legend.onAdd = () => {
  const div = L.DomUtil.create('div', 'panel');
  const total = STATIONS.length, core = STATIONS.filter(s => s.core_ncr).length;
  const sel = STATIONS.filter(s => s.selected).length, dl = STATIONS.filter(s => s.downloaded).length;
  let html = `<h1>NCR CAAQMS stations</h1><p>${total} stations (${core} core NCR). ` +
             `Data downloaded: ${dl}. Selected: ${sel}.</p>`;
  for (const a of Object.keys(COLOURS)) {
    const n = STATIONS.filter(s => s.agency === a).length;
    if (!n) continue;
    html += `<label><input type="checkbox" data-agency="${a}" checked>` +
            `<span class="dot" style="background:${COLOURS[a]}"></span>${a}<span class="count">${n}</span></label>`;
  }
  html += `<p style="margin-top:6px">Faded = outer NCR. <span class="ring"></span> = selected.</p>`;
  div.innerHTML = html;
  L.DomEvent.disableClickPropagation(div);
  div.querySelectorAll('input').forEach(cb => cb.addEventListener('change', e => {
    const g = layers[e.target.dataset.agency];
    e.target.checked ? g.addTo(map) : map.removeLayer(g);
  }));
  return div;
};
legend.addTo(map);
</script>
</body>
</html>
"""


def main():
    st = pd.read_csv(os.path.join(ROOT, "data/meta/ncr_stations.csv"))
    sel_path = os.path.join(ROOT, "data/meta/ncr_stations_selected.csv")
    selected = set(pd.read_csv(sel_path).location) if os.path.exists(sel_path) else set()
    have = {f"site_{m.group(1)}" for f in glob.glob(os.path.join(ROOT, "data/raw/cpcb_daily/*"))
            for m in [re.search(r"site_(\d+)", os.path.basename(f))] if m}

    st["selected"] = st.station.isin(selected)
    st["downloaded"] = st.site_id.isin(have)
    cols = ["station", "site_id", "agency", "state", "district", "core_ncr", "latitude", "longitude",
            "dist_delhi_km", "selected", "downloaded"]
    html = (HTML.replace("__STATIONS__", json.dumps(st[cols].to_dict("records")))
                .replace("__COLOURS__", json.dumps(AGENCY_COLOURS))
                .replace("__NAMES__", json.dumps(AGENCY_NAMES)))
    out = os.path.join(ROOT, "outputs/figures/station_map.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Wrote {os.path.relpath(out, ROOT)}: {len(st)} stations, "
          f"{st.downloaded.sum()} downloaded, {st.selected.sum()} selected")


if __name__ == "__main__":
    main()
