"""Download checklist for the core NCR stations: what to pick on the portal, and what is done.

Input : data/meta/ncr_stations.csv
        data/raw/cpcb_daily/*site_<id>*   (files already downloaded)
Output: outputs/tables/download_checklist.csv
        (prints progress per city and the next stations to download)

Re-run after every download session. Files from the CPCB Data Repository are already named
Raw_Data_2024_site_<id>_<station>_1D.csv, so no renaming is needed: the site id links each
file to its station.
"""
import glob
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    st = pd.read_csv(os.path.join(ROOT, "data/meta/ncr_stations.csv"))
    st = st[st.core_ncr].copy()

    files = {}
    for f in glob.glob(os.path.join(ROOT, "data/raw/cpcb_daily/*")):
        m = re.search(r"site_(\d+)", os.path.basename(f))
        if m:
            files.setdefault(f"site_{m.group(1)}", []).append(os.path.basename(f))

    st["downloaded"] = st.site_id.isin(files)
    st["file"] = st.site_id.map(lambda s: "; ".join(files.get(s, [])))
    # Site ids 100401+ are one recent batch (next-highest id is ~6091): probably no 2024 data.
    # Try one; if the repository has no 2024 file for it, skip the rest.
    st["likely_post_2024"] = st.site_id.str.extract(r"(\d+)", expand=False).astype(int) >= 100000
    st = st.sort_values(["downloaded", "likely_post_2024", "state", "city", "station"]).reset_index(drop=True)
    st.insert(0, "no", range(1, len(st) + 1))
    cols = ["no", "downloaded", "likely_post_2024", "state", "city", "station", "site_id", "agency",
            "district", "file"]
    out = os.path.join(ROOT, "outputs/tables/download_checklist.csv")
    st[cols].to_csv(out, index=False)

    done = st.downloaded.sum()
    print(f"Core NCR: {done} of {len(st)} stations downloaded\n")
    print(st.groupby(["state", "city"]).downloaded.agg(done="sum", total="size").to_string())
    todo = st[~st.downloaded]
    if len(todo):
        print("\nNext to download (portal: State / City / Station, Year 2024, Frequency Daily):")
        for _, r in todo.head(15).iterrows():
            flag = "   (probably opened after 2024)" if r.likely_post_2024 else ""
            print(f"  {r.state} / {r.city} / {r.station}   [{r.site_id}]{flag}")
        if len(todo) > 15:
            print(f"  ... and {len(todo) - 15} more in {os.path.relpath(out, ROOT)}")
        n_new = todo.likely_post_2024.sum()
        if n_new:
            print(f"\n{n_new} remaining stations are probably newer than 2024 (listed last). "
                  f"Try one; if it has no 2024 file, skip them.")
    extra = set(files) - set(st.site_id)
    if extra:
        print(f"\nFiles whose site id is not a core NCR station: {sorted(extra)}")


if __name__ == "__main__":
    main()
