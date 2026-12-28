import argparse
from difflib import SequenceMatcher
import json
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from ml_utils import map_38_provinces, norm_text
from nrt_exclusion_rules import is_near_static_exclusion_site

FIRMS_PARQUET = REPO_ROOT / "data" / "processed" / "firms_clean_2013_2025.parquet"
GADM_GPKG = REPO_ROOT / "data" / "raw" / "geo" / "gadm41_IDN.gpkg"
WILAYAH_CSV = REPO_ROOT / "data" / "raw" / "geo" / "kode_wilayah_kemendagri.csv"

CHECKPOINT_JSON = REPO_ROOT / "data" / "processed" / "zones_checkpoint.json"
OUT_ZONES_CSV = REPO_ROOT / "data" / "processed" / "monitoring_zones.csv"
OUT_PROVS_CSV = REPO_ROOT / "data" / "processed" / "provinces_38.csv"
OUT_GEOJSON = REPO_ROOT / "data" / "processed" / "monitoring_zones.geojson"

ZONES_PER_PROVINCE = 4
MIN_DIST_DEG = 0.32
# Ditingkatkan dari 12 -> 36 agar provinsi kepulauan/pemekaran seperti Papua Barat Daya mencapai kuota penuh 4 zona
MAX_API_CHECKS_PER_PROV = 36
BMKG_SLEEP_SEC = 0.85


def is_urban_district(row) -> bool:
    """
    Mendeteksi wilayah perkotaan/kotamadya pada poligon GADM 4.1.
    Mencakup variasi tag GADM ('Kota', 'Kotamadya', 'City', 'Municipality') kecuali kecamatan
    pinggiran berluas sangat besar (>= 250 km^2, mis. gambut Sungai Sembilan di Dumai).
    """
    t2 = str(row.get("TYPE_2", "")).lower()
    et2 = str(row.get("ENGTYPE_2", "")).lower()
    n2 = str(row.get("NAME_2", "")).lower().strip()
    prov = str(row.get("province_name", "")).lower()
    area_km2 = float(row.get("area_km2", 0.0) or 0.0)

    if "jakarta" in prov:
        return True

    is_city_tag = (
        "kota" in t2
        or "city" in et2
        or "municipality" in et2
        or n2.startswith("kota ")
        or n2.startswith("kotamadya ")
    )
    if is_city_tag and area_km2 < 250.0:
        return True
    return False


def is_kemendagri_urban_kota(k_kode: str, area_km2: float) -> bool:
    """
    Di sistem kode Kemendagri, kode kabupaten/kota `XX.71` s.d. `XX.79` adalah daerah otonom Kota.
    Kecamatan di dalam Kota dikecualikan kecuali kecamatan lahan luas >= 250 km^2 (gambut/hutan pinggiran).
    """
    parts = str(k_kode).split(".")
    if len(parts) >= 2 and parts[1].isdigit() and int(parts[1]) >= 71:
        return float(area_km2) < 250.0
    return False


def resolve_kabupaten_code(
    p_kode: str,
    raw_kab_name: str,
    kab_lookup: dict[tuple[str, str], str],
    kabs_by_prov: dict[str, list[tuple[str, str]]],
) -> str | None:
    k_norm = norm_text(raw_kab_name)
    if not k_norm:
        return None
    direct = kab_lookup.get((p_kode, k_norm))
    if direct:
        return direct

    best_code, best_ratio = None, 0.0
    for cand_norm, cand_code in kabs_by_prov.get(p_kode, []):
        ratio = SequenceMatcher(None, k_norm, cand_norm).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_code = cand_code
    return best_code if best_ratio >= 0.80 else None


def resolve_kecamatan_code(
    p_kode: str,
    k_kode: str,
    raw_kec_name: str,
    kec_lookup: dict[tuple[str, str], str],
    kecs_by_kab: dict[str, list[tuple[str, str]]],
    kecs_by_prov: dict[str, list[tuple[str, str]]],
) -> str | None:
    """
    Mencocokkan nama kecamatan GADM ke kode adm3 Kemendagri:
      1) Exact normalized match di kabupaten yang sama
      2) Fuzzy match (>= 0.82) di kabupaten yang sama
      3) Exact normalized match lintas kabupaten dalam provinsi yang sama (mengatasi pemekaran kabupaten baru di Papua)
    """
    c_norm = norm_text(raw_kec_name)
    if not c_norm:
        return None

    direct = kec_lookup.get((k_kode, c_norm))
    if direct:
        return direct

    best_code, best_ratio = None, 0.0
    for cand_norm, cand_code in kecs_by_kab.get(k_kode, []):
        ratio = SequenceMatcher(None, c_norm, cand_norm).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_code = cand_code
    if best_ratio >= 0.82:
        return best_code

    for cand_norm, cand_code in kecs_by_prov.get(p_kode, []):
        if cand_norm == c_norm:
            return cand_code

    return None


class BMKGVerifier:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "KarhutlaRisk-ZoneVerifier/2.0"})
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
    parser = argparse.ArgumentParser(
        description="Membangun 148 zona pantauan kecamatan bersih (4 zona x 37 provinsi aktif)."
    )
    parser.add_argument(
        "--ignore-checkpoint",
        action="store_true",
        help="Abaikan zones_checkpoint.json lama dan seleksi ulang seluruh provinsi dari data FIRMS bersih.",
    )
    args = parser.parse_args()

    print("1/5. Memuat poligon kecamatan GADM 4.1...", flush=True)
    layers = gpd.list_layers(GADM_GPKG)["name"].tolist()
    adm3_layer = next((l for l in layers if l.endswith("_3")), layers[-1])
    gdf = gpd.read_file(GADM_GPKG, layer=adm3_layer)
    print(f"     Layer '{adm3_layer}' dimuat: {len(gdf):,} kecamatan.", flush=True)

    gdf["province_name"] = gdf.apply(map_38_provinces, axis=1)
    gdf["area_km2"] = (gdf.to_crs("+proj=cea").geometry.area / 1e6).round(2)
    rep_pts = gdf.geometry.representative_point()
    gdf["lat"] = rep_pts.y.round(5)
    gdf["lon"] = rep_pts.x.round(5)
    gdf["is_urban"] = gdf.apply(is_urban_district, axis=1)

    # Eksklusi kecamatan kecil (< 150 km^2) yang titik pusatnya berimpitan dengan kawah gunung api / kilang / smelter
    gdf["static_site_hit"] = [
        is_near_static_exclusion_site(lat, lon, extra_margin_km=2.5) if area < 150.0 else None
        for lat, lon, area in zip(gdf["lat"], gdf["lon"], gdf["area_km2"])
    ]
    excluded_static_kecs = int(gdf["static_site_hit"].notna().sum())
    if excluded_static_kecs > 0:
        print(
            f"     Mengecualikan {excluded_static_kecs} kecamatan kecil yang didominasi kawah gunung api / fasilitas industri.",
            flush=True,
        )

    print("2/5. Menghitung klaster historis FIRMS bersih (2013-2022) per kecamatan...", flush=True)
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

    print("3/5. Membangun indeks pencocokan kode Kemendagri (exact + fuzzy pemekaran)...", flush=True)
    wil = pd.read_csv(WILAYAH_CSV)
    prov_df = wil[wil["level"] == 1].copy()
    kab_df = wil[wil["level"] == 2].copy()
    kec_df = wil[wil["level"] == 3].copy()
    desa_df = wil[wil["level"] == 4].copy()

    prov_df["p_norm"] = prov_df["nama"].apply(norm_text)
    prov_code_map = dict(zip(prov_df["p_norm"], prov_df["kode"].astype(str).str.zfill(2)))
    prov_code_map["diyogyakarta"] = "34"
    prov_code_map["dkijakarta"] = "31"

    kab_df["k_norm"] = kab_df["nama"].apply(norm_text)
    kab_df["p_kode"] = kab_df["kode"].astype(str).str.split(".").str[0].str.zfill(2)
    kab_lookup = {(r["p_kode"], r["k_norm"]): r["kode"] for _, r in kab_df.iterrows()}
    kabs_by_prov: dict[str, list[tuple[str, str]]] = {}
    for _, r in kab_df.iterrows():
        kabs_by_prov.setdefault(r["p_kode"], []).append((r["k_norm"], r["kode"]))

    kec_df["c_norm"] = kec_df["nama"].apply(norm_text)
    kec_df["k_kode"] = kec_df["kode"].astype(str).str.rsplit(".", n=1).str[0]
    kec_df["p_kode"] = kec_df["kode"].astype(str).str.split(".").str[0].str.zfill(2)
    kec_lookup = {(r["k_kode"], r["c_norm"]): r["kode"] for _, r in kec_df.iterrows()}
    kecs_by_kab: dict[str, list[tuple[str, str]]] = {}
    kecs_by_prov: dict[str, list[tuple[str, str]]] = {}
    for _, r in kec_df.iterrows():
        kecs_by_kab.setdefault(r["k_kode"], []).append((r["c_norm"], r["kode"]))
        kecs_by_prov.setdefault(r["p_kode"], []).append((r["c_norm"], r["kode"]))

    desa_df["c_kode"] = desa_df["kode"].astype(str).str.rsplit(".", n=1).str[0]
    desa_by_kec = desa_df.groupby("c_kode")["kode"].apply(list).to_dict()

    print("4/5. Menyeleksi zona pantauan & memverifikasi kode adm4 ke API BMKG...", flush=True)
    rural_gdf = gdf[(~gdf["is_urban"]) & (gdf["static_site_hit"].isna())].copy()
    all_provs = sorted(gdf["province_name"].unique())
    verifier = BMKGVerifier()
    checkpoint = {} if args.ignore_checkpoint else load_checkpoint()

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

        if pname in checkpoint and len(checkpoint[pname]) >= ZONES_PER_PROVINCE:
            selected_rows.extend(checkpoint[pname][:ZONES_PER_PROVINCE])
            print(
                f"  ({p_idx:02d}/38) [{p_kode}] {pname}: "
                f"{len(checkpoint[pname][:ZONES_PER_PROVINCE])}/{ZONES_PER_PROVINCE} zona (dari checkpoint)",
                flush=True,
            )
            continue

        print(f"  ({p_idx:02d}/38) [{p_kode}] {pname}: mencari zona...", end="", flush=True)
        candidates = rural_gdf[rural_gdf["province_name"] == pname].sort_values(
            by=["fire_count_13_22", "area_km2"], ascending=[False, False]
        )

        prov_zones = []
        picked_coords = []
        picked_gids = set()
        api_checks = 0

        for dist_thresh in [MIN_DIST_DEG, 0.14, 0.0]:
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

                k_kode = resolve_kabupaten_code(p_kode, row["NAME_2"], kab_lookup, kabs_by_prov)
                if not k_kode:
                    continue
                if is_kemendagri_urban_kota(k_kode, float(row["area_km2"])):
                    continue

                c_kode = resolve_kecamatan_code(
                    p_kode, k_kode, row["NAME_3"], kec_lookup, kecs_by_kab, kecs_by_prov
                )
                if not c_kode or c_kode not in desa_by_kec:
                    continue

                api_checks += 1
                print(".", end="", flush=True)

                valid_adm4 = None
                for cand_adm4 in desa_by_kec[c_kode][:3]:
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

    print("\n=== SELESAI SELEKSI ZONA BERSIH (P1-P2) ===", flush=True)
    print(f"Total Provinsi      : {len(provs_df)} (37 pantauan aktif + 1 urban masked)", flush=True)
    print(f"Total Zona Pantauan : {len(zones_df)} kecamatan (target penuh: 148)", flush=True)
    print(f"Ukuran GeoJSON      : {OUT_GEOJSON.stat().st_size / 1e6:.2f} MB", flush=True)
    print(f"File Output         : {OUT_ZONES_CSV}, {OUT_PROVS_CSV}, {OUT_GEOJSON}", flush=True)


if __name__ == "__main__":
    main()