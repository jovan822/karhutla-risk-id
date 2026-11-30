import json
import re
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

FIRMS_PARQUET = Path("data/processed/firms_clean_2013_2025.parquet")
GADM_GPKG = Path("data/raw/geo/gadm41_IDN.gpkg")
WILAYAH_CSV = Path("data/raw/geo/kode_wilayah_kemendagri.csv")

CHECKPOINT_JSON = Path("data/processed/zones_checkpoint.json")
OUT_ZONES_CSV = Path("data/processed/monitoring_zones.csv")
OUT_PROVS_CSV = Path("data/processed/provinces_38.csv")
OUT_GEOJSON = Path("data/processed/monitoring_zones.geojson")

ZONES_PER_PROVINCE = 4
MIN_DIST_DEG = 0.32  # ~35 km jarak minimum antar titik dalam 1 provinsi
MAX_API_CHECKS_PER_PROV = 12  # Maksimal kecamatan kandidat yang diuji per provinsi
BMKG_SLEEP_SEC = 1.1  # Aman di bawah batas 60 request/menit BMKG

# Pemetaan kabupaten pemekaran Papua (GADM 4.1 -> 38 Provinsi)
PAPUA_SELATAN_KABS = {"merauke", "bovendigoel", "mappi", "asmat"}
PAPUA_TENGAH_KABS = {
    "nabire", "puncakjaya", "paniai", "mimika", "puncak", "dogiyai", "intanjaya", "deiyai"
}
PAPUA_PEGUNUNGAN_KABS = {
    "jayawijaya", "pegununganbintang", "yahukimo", "tolikara",
    "mamberamotengah", "yalimo", "lannyjaya", "nduga"
}
PAPUA_BARAT_DAYA_KABS = {
    "sorong", "sorongselatan", "rajaampat", "tambrauw", "maybrat", "kotasorong"
}

PROV_NAME_FIX = {
    "jakartaraya": "DKI Jakarta",
    "yogyakarta": "DI Yogyakarta",
    "bangkabelitung": "Kepulauan Bangka Belitung",
}


def norm_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower().strip()
    s = re.sub(r"^(kabupaten|kab\.?|kota|kecamatan|kec\.?|distrik)\s+", "", s)
    s = re.sub(r"[^a-z0-9]", "", s)
    return s


def map_38_provinces(row) -> str:
    p_raw = str(row["NAME_1"]).strip()
    p_norm = norm_text(p_raw)
    k_norm = norm_text(str(row["NAME_2"]))

    if p_norm in PROV_NAME_FIX:
        return PROV_NAME_FIX[p_norm]

    if p_norm == "papua":
        if k_norm in PAPUA_SELATAN_KABS:
            return "Papua Selatan"
        if k_norm in PAPUA_TENGAH_KABS:
            return "Papua Tengah"
        if k_norm in PAPUA_PEGUNUNGAN_KABS:
            return "Papua Pegunungan"
        return "Papua"

    if p_norm == "papuabarat":
        if k_norm in PAPUA_BARAT_DAYA_KABS:
            return "Papua Barat Daya"
        return "Papua Barat"

    return p_raw


def is_urban_district(row) -> bool:
    t2 = str(row.get("TYPE_2", "")).lower()
    et2 = str(row.get("ENGTYPE_2", "")).lower()
    n2 = str(row.get("NAME_2", "")).lower()
    prov = str(row.get("province_name", "")).lower()

    if "kota" in t2 or "city" in et2 or n2.startswith("kota "):
        return True
    if "jakarta" in prov:
        return True
    return False


class BMKGVerifier:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "KarhutlaRisk-ZoneVerifier/1.1"})
        self.cache = {}
        self.consecutive_errors = 0

    def check(self, adm4_code: str) -> bool:
        if adm4_code in self.cache:
            return self.cache[adm4_code]

        time.sleep(BMKG_SLEEP_SEC)
        url = f"https://api.bmkg.go.id/publik/prakiraan-cuaca?adm4={adm4_code}"
        try:
            r = self.session.get(url, timeout=(5, 8))
            if r.status_code == 429:
                print("\n    [RATE LIMIT 429] Menunggu 25 detik agar kuota BMKG pulih...", flush=True)
                time.sleep(25)
                r = self.session.get(url, timeout=(5, 8))

            if r.status_code != 200:
                self.cache[adm4_code] = False
                self.consecutive_errors = 0
                return False

            data = r.json()
            cuaca = data.get("data", [{}])[0].get("cuaca", [])
            ok = len(cuaca) > 0
            self.cache[adm4_code] = ok
            self.consecutive_errors = 0
            return ok

        except Exception:
            self.consecutive_errors += 1
            if self.consecutive_errors >= 3:
                print("\n    [TIMEOUT] Koneksi BMKG melambat, jeda 20 detik...", flush=True)
                time.sleep(20)
                self.consecutive_errors = 0
            self.cache[adm4_code] = False
            return False


def load_checkpoint():
    if CHECKPOINT_JSON.exists():
        try:
            return json.loads(CHECKPOINT_JSON.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_checkpoint(state: dict):
    CHECKPOINT_JSON.parent.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_JSON.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    print("1/5. Memuat poligon kecamatan GADM 4.1...", flush=True)
    layers = gpd.list_layers(GADM_GPKG)["name"].tolist()
    adm3_layer = next((l for l in layers if l.endswith("_3")), layers[-1])
    gdf = gpd.read_file(GADM_GPKG, layer=adm3_layer)
    print(f"     Layer '{adm3_layer}' dimuat: {len(gdf):,} kecamatan.", flush=True)

    gdf["province_name"] = gdf.apply(map_38_provinces, axis=1)
    gdf["is_urban"] = gdf.apply(is_urban_district, axis=1)

    gdf["area_km2"] = (gdf.to_crs("+proj=cea").geometry.area / 1e6).round(2)
    rep_pts = gdf.geometry.representative_point()
    gdf["lat"] = rep_pts.y.round(5)
    gdf["lon"] = rep_pts.x.round(5)

    print("2/5. Menghitung klaster historis FIRMS (2013-2022) per kecamatan...", flush=True)
    firms = pd.read_parquet(FIRMS_PARQUET, columns=["latitude", "longitude", "year"])
    firms_train = firms[firms["year"] <= 2022].copy()

    firms_gdf = gpd.GeoDataFrame(
        firms_train[["year"]],
        geometry=gpd.points_from_xy(firms_train["longitude"], firms_train["latitude"]),
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(firms_gdf, gdf[["GID_3", "geometry"]], how="inner", predicate="within")
    fire_counts = joined.groupby("GID_3").size().rename("fire_count_13_22")

    gdf = gdf.merge(fire_counts, on="GID_3", how="left")
    gdf["fire_count_13_22"] = gdf["fire_count_13_22"].fillna(0).astype(int)
    gdf["hist_fire_density"] = (gdf["fire_count_13_22"] / 10.0 / gdf["area_km2"].clip(lower=1.0)).round(5)

    print("3/5. Membangun indeks pencocokan kode Kemendagri...", flush=True)
    wil = pd.read_csv(WILAYAH_CSV)
    prov_df = wil[wil["level"] == 1].copy()
    kab_df = wil[wil["level"] == 2].copy()
    kec_df = wil[wil["level"] == 3].copy()
    desa_df = wil[wil["level"] == 4].copy()

    prov_df["p_norm"] = prov_df["nama"].apply(norm_text)
    prov_code_map = dict(zip(prov_df["p_norm"], prov_df["kode"]))
    prov_code_map["diyogyakarta"] = "34"
    prov_code_map["dkijakarta"] = "31"

    kab_df["k_norm"] = kab_df["nama"].apply(norm_text)
    kab_df["p_kode"] = kab_df["kode"].str.split(".").str[0]
    kab_lookup = {(r["p_kode"], r["k_norm"]): r["kode"] for _, r in kab_df.iterrows()}

    kec_df["c_norm"] = kec_df["nama"].apply(norm_text)
    kec_df["k_kode"] = kec_df["kode"].str.rsplit(".", n=1).str[0]
    kec_lookup = {(r["k_kode"], r["c_norm"]): r["kode"] for _, r in kec_df.iterrows()}

    desa_df["c_kode"] = desa_df["kode"].str.rsplit(".", n=1).str[0]
    desa_by_kec = desa_df.groupby("c_kode")["kode"].apply(list).to_dict()

    print("4/5. Menyeleksi zona pantauan & memverifikasi kode adm4 ke API BMKG...", flush=True)
    rural_gdf = gdf[~gdf["is_urban"]].copy()
    all_provs = sorted(gdf["province_name"].unique())
    verifier = BMKGVerifier()
    checkpoint = load_checkpoint()

    selected_rows = []
    prov_records = []

    for p_idx, pname in enumerate(all_provs, start=1):
        p_norm = norm_text(pname)
        p_kode = prov_code_map.get(p_norm, f"{p_idx:02d}")
        p_all = gdf[gdf["province_name"] == pname]
        p_cent = p_all.geometry.union_all().centroid

        if p_norm == "dkijakarta":
            prov_records.append({
                "province_id": p_kode,
                "name": pname,
                "is_urban_masked": True,
                "centroid_lat": round(p_cent.y, 5),
                "centroid_lon": round(p_cent.x, 5),
            })
            print(f"  ({p_idx:02d}/38) [{p_kode}] {pname}: DIKECUALIKAN (Zona Perkotaan)", flush=True)
            continue

        prov_records.append({
            "province_id": p_kode,
            "name": pname,
            "is_urban_masked": False,
            "centroid_lat": round(p_cent.y, 5),
            "centroid_lon": round(p_cent.x, 5),
        })

        # Gunakan checkpoint jika provinsi ini sudah selesai sebelumnya
        if pname in checkpoint and len(checkpoint[pname]) > 0:
            selected_rows.extend(checkpoint[pname])
            print(f"  ({p_idx:02d}/38) [{p_kode}] {pname}: {len(checkpoint[pname])}/{ZONES_PER_PROVINCE} zona (dari checkpoint)", flush=True)
            continue

        print(f"  ({p_idx:02d}/38) [{p_kode}] {pname}: mencari zona...", end="", flush=True)
        candidates = rural_gdf[rural_gdf["province_name"] == pname].sort_values(
            by=["fire_count_13_22", "area_km2"], ascending=[False, False]
        )

        prov_zones = []
        picked_coords = []
        picked_gids = set()
        api_checks = 0

        for dist_thresh in [MIN_DIST_DEG, 0.12, 0.0]:
            if len(prov_zones) >= ZONES_PER_PROVINCE or api_checks >= MAX_API_CHECKS_PER_PROV:
                break
            for _, row in candidates.iterrows():
                if len(prov_zones) >= ZONES_PER_PROVINCE or api_checks >= MAX_API_CHECKS_PER_PROV:
                    break
                if row["GID_3"] in picked_gids:
                    continue

                too_close = any(
                    np.hypot(row["lat"] - plat, row["lon"] - plon) < dist_thresh
                    for plat, plon in picked_coords
                )
                if too_close:
                    continue

                k_kode = kab_lookup.get((p_kode, norm_text(row["NAME_2"])))
                if not k_kode:
                    continue
                c_kode = kec_lookup.get((k_kode, norm_text(row["NAME_3"])))
                if not c_kode or c_kode not in desa_by_kec:
                    continue

                api_checks += 1
                print(".", end="", flush=True)

                valid_adm4 = None
                for cand_adm4 in desa_by_kec[c_kode][:2]:
                    if verifier.check(cand_adm4):
                        valid_adm4 = cand_adm4
                        break

                if valid_adm4:
                    picked_gids.add(row["GID_3"])
                    picked_coords.append((row["lat"], row["lon"]))
                    prov_zones.append({
                        "gid_3": row["GID_3"],
                        "province_id": p_kode,
                        "province_name": pname,
                        "kabupaten_name": row["NAME_2"],
                        "kecamatan_name": row["NAME_3"],
                        "adm3_code": c_kode,
                        "adm4_code": valid_adm4,
                        "lat": row["lat"],
                        "lon": row["lon"],
                        "area_km2": row["area_km2"],
                        "fire_count_13_22": int(row["fire_count_13_22"]),
                        "hist_fire_density": float(row["hist_fire_density"]),
                    })

        checkpoint[pname] = prov_zones
        save_checkpoint(checkpoint)
        selected_rows.extend(prov_zones)
        print(f" {len(prov_zones)}/{ZONES_PER_PROVINCE} zona terverifikasi", flush=True)

    # Beri nomor urut zone_id Z001..Zxxx
    for idx, z in enumerate(selected_rows, start=1):
        z["zone_id"] = f"Z{idx:03d}"

    print("\n5/5. Menyimpan hasil zona pantauan dan poligon kecamatan...", flush=True)
    OUT_ZONES_CSV.parent.mkdir(parents=True, exist_ok=True)
    zones_df = pd.DataFrame(selected_rows)
    provs_df = pd.DataFrame(prov_records)

    cols_order = [
        "zone_id", "province_id", "province_name", "kabupaten_name", "kecamatan_name",
        "adm3_code", "adm4_code", "lat", "lon", "area_km2", "fire_count_13_22", "hist_fire_density"
    ]
    zones_df = zones_df[cols_order]
    zones_df.to_csv(OUT_ZONES_CSV, index=False, encoding="utf-8")
    provs_df.to_csv(OUT_PROVS_CSV, index=False, encoding="utf-8")

    selected_gids = [z["gid_3"] for z in selected_rows]
    geom_map = dict(zip(gdf["GID_3"], gdf["geometry"]))
    poly_geoms = [geom_map[g] for g in selected_gids]

    poly_gdf = gpd.GeoDataFrame(zones_df.copy(), geometry=poly_geoms, crs="EPSG:4326")
    poly_gdf["geometry"] = poly_gdf["geometry"].simplify(tolerance=0.002, preserve_topology=True)
    poly_gdf.to_file(OUT_GEOJSON, driver="GeoJSON")

    print(f"\n=== SELESAI LANGKAH 1B ===", flush=True)
    print(f"Total Provinsi      : {len(provs_df)} (37 pantauan aktif + 1 urban masked)", flush=True)
    print(f"Total Zona Pantauan : {len(zones_df)} kecamatan (target PRD: 114-150)", flush=True)
    print(f"Ukuran GeoJSON      : {OUT_GEOJSON.stat().st_size / 1e6:.2f} MB", flush=True)
    print(f"File Output         : {OUT_ZONES_CSV}, {OUT_PROVS_CSV}, {OUT_GEOJSON}", flush=True)


if __name__ == "__main__":
    main()