import re
import shutil
from pathlib import Path

import geopandas as gpd
import pandas as pd

GADM_GPKG = Path("data/raw/geo/gadm41_IDN.gpkg")
PROVS_CSV = Path("data/processed/provinces_38.csv")
ZONES_GEOJSON = Path("data/processed/monitoring_zones.geojson")

FRONTEND_DATA_DIR = Path("frontend/public/data")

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
    s = re.sub(r"^(kabupaten|kab\.?|kota)\s+", "", s)
    return re.sub(r"[^a-z0-9]", "", s)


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


def main():
    FRONTEND_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("1/2. Membuat GeoJSON batas 38 provinsi ringan dari GADM 4.1...")
    layers = gpd.list_layers(GADM_GPKG)["name"].tolist()
    adm2_layer = next((l for l in layers if l.endswith("_2")), layers[2])
    gdf = gpd.read_file(GADM_GPKG, layer=adm2_layer)
    gdf["name"] = gdf.apply(map_38_provinces, axis=1)

    # Gabungkan kabupaten per provinsi (dissolve) & sederhanakan geometri (~1.5 km)
    provs_gdf = gdf.dissolve(by="name", as_index=False)[["name", "geometry"]]
    provs_gdf["geometry"] = provs_gdf["geometry"].simplify(tolerance=0.015, preserve_topology=True)

    # Cocokkan tepat dengan province_id dan is_urban_masked di Supabase
    provs_meta = pd.read_csv(PROVS_CSV)
    provs_meta["province_id"] = provs_meta["province_id"].astype(str).str.zfill(2)
    merged = provs_gdf.merge(provs_meta, on="name", how="inner")

    out_prov = FRONTEND_DATA_DIR / "provinces_38.geojson"
    merged.to_file(out_prov, driver="GeoJSON")
    print(f"     Tersimpan: {out_prov} ({len(merged)} provinsi, {out_prov.stat().st_size / 1e6:.2f} MB)")

    print("2/2. Menyalin GeoJSON 146 poligon kecamatan ke frontend/public/data/...")
    out_zones = FRONTEND_DATA_DIR / "monitoring_zones.geojson"
    shutil.copy2(ZONES_GEOJSON, out_zones)
    print(f"     Tersimpan: {out_zones} ({out_zones.stat().st_size / 1e6:.2f} MB)")
    print("\n=== ASET PETA FRONTEND SIAP ===")


if __name__ == "__main__":
    main()