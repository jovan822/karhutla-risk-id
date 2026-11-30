import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

ZONES_CSV = Path("data/processed/monitoring_zones.csv")
OUT_DIR = Path("data/raw/nasa_power")

START_DATE = "20130101"
END_DATE = "20251231"
PARAMS = "T2M_MAX,T2MDEW,WS2M_MAX,PRECTOTCORR"
BASE_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"


def fetch_zone_weather(session: requests.Session, lat: float, lon: float, retries: int = 4) -> pd.DataFrame:
    query = {
        "parameters": PARAMS,
        "community": "AG",
        "longitude": round(lon, 4),
        "latitude": round(lat, 4),
        "start": START_DATE,
        "end": END_DATE,
        "format": "JSON",
    }

    for attempt in range(1, retries + 1):
        try:
            resp = session.get(BASE_URL, params=query, timeout=(10, 45))
            if resp.status_code == 429:
                time.sleep(15 * attempt)
                continue
            resp.raise_for_status()
            payload = resp.json()

            param_data = payload["properties"]["parameter"]
            dates = sorted(param_data["T2M_MAX"].keys())

            df = pd.DataFrame({
                "date": pd.to_datetime(dates, format="%Y%m%d"),
                "T2M_MAX": [param_data["T2M_MAX"][d] for d in dates],
                "T2MDEW": [param_data["T2MDEW"][d] for d in dates],
                "WS2M_MAX": [param_data["WS2M_MAX"][d] for d in dates],
                "PRECTOTCORR": [param_data["PRECTOTCORR"][d] for d in dates],
            })

            # Bersihkan nilai sentinel -999 NASA POWER
            for col in ["T2M_MAX", "T2MDEW", "WS2M_MAX", "PRECTOTCORR"]:
                df[col] = pd.to_numeric(df[col], errors="coerce").replace(-999.0, np.nan)
                df[col] = df[col].ffill().bfill()

            df["PRECTOTCORR"] = df["PRECTOTCORR"].clip(lower=0.0)
            return df

        except Exception as exc:
            if attempt == retries:
                raise RuntimeError(f"Gagal menarik NASA POWER ({lat}, {lon}): {exc}") from exc
            time.sleep(3 * attempt)

    raise RuntimeError("Retries habis.")


def main():
    zones = pd.read_csv(ZONES_CSV)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Menarik data cuaca harian NASA POWER (2013-2025) untuk {len(zones)} zona...")
    session = requests.Session()
    session.headers.update({"User-Agent": "KarhutlaRisk-NASAPowerFetcher/1.0"})

    skipped = 0
    downloaded = 0

    for _, row in tqdm(zones.iterrows(), total=len(zones), desc="NASA POWER"):
        zid = row["zone_id"]
        out_file = OUT_DIR / f"{zid}.parquet"

        if out_file.exists() and out_file.stat().st_size > 10_000:
            skipped += 1
            continue

        df = fetch_zone_weather(session, float(row["lat"]), float(row["lon"]))
        df.insert(0, "zone_id", zid)
        df.to_parquet(out_file, index=False)
        downloaded += 1
        time.sleep(0.4)

    print(f"\n=== SELESAI LANGKAH 1C ===")
    print(f"Baru diunduh : {downloaded} zona | Dilewati (cache): {skipped} zona")
    print(f"Folder output: {OUT_DIR}")


if __name__ == "__main__":
    main()