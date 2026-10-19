"""Build the NCR station list from CPCB's public station feed.

Input : data/raw/cpcb_station_feed_<date>.json
        (from https://airquality.cpcb.gov.in/caaqms/iit_rss_feed_with_coordinates)
Output: data/meta/ncr_stations.csv

The feed only lists stations that are reporting today. Stations that closed
after 2024 will be missing here; they show up in the 2024 downloads instead.
"""
import glob
import json
import math
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# CPCB "city" -> NCR district, per the NCR Planning Board constituent areas.
# Cities in these states that are NOT listed here are outside NCR.
NCR_CITIES = {
    "Delhi": {"Delhi": "Delhi"},
    "Haryana": {
        "Faridabad": "Faridabad", "Ballabgarh": "Faridabad",
        "Gurugram": "Gurugram", "Manesar": "Gurugram", "Panchgaon": "Gurugram",
        "Mandikhera": "Nuh",
        "Rohtak": "Rohtak",
        "Sonipat": "Sonipat",
        "Dharuhera": "Rewari",
        "Bahadurgarh": "Jhajjar",
        "Panipat": "Panipat",
        "Palwal": "Palwal",
        "Bhiwani": "Bhiwani",
        "Charkhi Dadri": "Charkhi Dadri",
        "Narnaul": "Mahendragarh",
        "Jind": "Jind",
        "Karnal": "Karnal",
    },
    "Uttar Pradesh": {
        "Ghaziabad": "Ghaziabad", "Khora": "Ghaziabad",
        "Noida": "Gautam Buddh Nagar", "Greater Noida": "Gautam Buddh Nagar",
        "Meerut": "Meerut",
        "Hapur": "Hapur",
        "Bulandshahr": "Bulandshahr", "Khurja": "Bulandshahr",
        "Baghpat": "Baghpat", "Baraut": "Baghpat",
        "Shamli": "Shamli",
        "Muzaffarnagar": "Muzaffarnagar",
    },
    "Rajasthan": {
        "Alwar": "Alwar",
        "Bhiwadi": "Khairthal-Tijara", "Khairthal": "Khairthal-Tijara",
        "Bharatpur": "Bharatpur",
    },
}
# Delhi + the four adjoining districts named in the project brief.
CORE_DISTRICTS = {"Delhi", "Gurugram", "Faridabad", "Gautam Buddh Nagar", "Ghaziabad"}
DELHI_CENTRE = (28.6315, 77.2167)  # Connaught Place


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def agency_of(name):
    # Names end in "- DPCC", " - IITM", ",Delhi-DPCC", etc.
    m = re.search(r"-\s*([A-Za-z]+)\s*$", name)
    return m.group(1).upper() if m else ""


def main():
    feed_path = sorted(glob.glob(os.path.join(ROOT, "data/raw/cpcb_station_feed_*.json")))[-1]
    with open(feed_path) as f:
        feed = json.load(f)

    rows = []
    for state in feed["country"]:
        cities = NCR_CITIES.get(state["stateId"])
        if not cities:
            continue
        for city in state["citiesInState"]:
            district = cities.get(city["cityId"])
            if district is None:
                continue
            for st in city["stationsInCity"]:
                lat, lon = float(st["latitude"]), float(st["longitude"])
                name = st["stationName"]
                rows.append({
                    "station": name,
                    "site_id": st["siteId"],
                    "agency": agency_of(name),
                    "state": state["stateId"],
                    "city": city["cityId"],
                    "district": district,
                    "core_ncr": district in CORE_DISTRICTS,
                    "latitude": lat,
                    "longitude": lon,
                    "dist_delhi_km": round(haversine_km(lat, lon, *DELHI_CENTRE), 1),
                    "reports_pm25_now": any(p["indexId"] == "PM2.5" for p in st.get("pollutants", [])),
                    "last_update": st.get("lastUpdate", ""),
                })

    df = pd.DataFrame(rows).sort_values(["state", "district", "station"]).reset_index(drop=True)

    # Basic sanity checks: NCR roughly spans 27-30.5 N, 75.5-78.5 E.
    bad = df[~df.latitude.between(27.0, 30.5) | ~df.longitude.between(75.5, 78.5)]
    if len(bad):
        print("WARNING: coordinates outside NCR bounding box:\n", bad[["station", "latitude", "longitude"]])
    dupes = df[df.duplicated(["latitude", "longitude"], keep=False)]
    if len(dupes):
        print("WARNING: stations sharing identical coordinates:\n", dupes[["station", "latitude", "longitude"]])

    out = os.path.join(ROOT, "data/meta/ncr_stations.csv")
    df.to_csv(out, index=False)
    print(f"Feed: {os.path.basename(feed_path)}")
    print(f"NCR stations: {len(df)}  (core NCR: {df.core_ncr.sum()})  -> {os.path.relpath(out, ROOT)}")
    print(df.groupby(["state", "district"]).size().to_string())
    print("\nBy agency:\n" + df.agency.value_counts().to_string())


if __name__ == "__main__":
    main()
