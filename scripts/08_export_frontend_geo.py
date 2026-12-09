import shutil
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import geopandas as gpd
import pandas as pd

from ml_utils import map_38_provinces

GADM_GPKG = Path("data/raw/geo/gadm41_IDN.gpkg")
PROVS_CSV = Path("data/processed/provinces_38.csv")
ZONES_GEOJSON = Path("data/processed/monitoring_zones.geojson")

FRONTEND_DATA_DIR = Path("frontend/public/data")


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

    print("2/2. Menyalin GeoJSON poligon kecamatan pantauan ke frontend/public/data/...")
    out_zones = FRONTEND_DATA_DIR / "monitoring_zones.geojson"
    shutil.copy2(ZONES_GEOJSON, out_zones)
    print(f"     Tersimpan: {out_zones} ({out_zones.stat().st_size / 1e6:.2f} MB)")
    print("\n=== ASET PETA FRONTEND SIAP ===")


if __name__ == "__main__":
    main()