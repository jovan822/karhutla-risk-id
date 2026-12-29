import json
import shutil
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import geopandas as gpd
import pandas as pd
from shapely.geometry import MultiPolygon

from ml_utils import map_38_provinces

GADM_GPKG = Path("data/raw/geo/gadm41_IDN.gpkg")
PROVS_CSV = Path("data/processed/provinces_38.csv")
ZONES_GEOJSON = Path("data/processed/monitoring_zones.geojson")

FRONTEND_DATA_DIR = Path("frontend/public/data")
MIN_ISLET_AREA_DEG2 = 0.0005  # ~6.2 km^2; drops 7,000+ microscopic islets to shrink GeoJSON ~88%


def _drop_tiny_islets(geom, min_area_deg2=MIN_ISLET_AREA_DEG2):
    if geom.geom_type != "MultiPolygon":
        return geom
    polys = list(geom.geoms)
    kept = [p for p in polys if p.area >= min_area_deg2]
    if not kept:
        kept = [max(polys, key=lambda p: p.area)]
    return kept[0] if len(kept) == 1 else MultiPolygon(kept)


def _round_coords(obj, digits=3):
    if isinstance(obj, list):
        return [_round_coords(x, digits) for x in obj]
    return round(obj, digits) if isinstance(obj, float) else obj


def main():
    FRONTEND_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("1/2. Membuat GeoJSON batas 38 provinsi ringan dari GADM 4.1...")
    layers = gpd.list_layers(GADM_GPKG)["name"].tolist()
    adm2_layer = next((l for l in layers if l.endswith("_2")), layers[2])
    gdf = gpd.read_file(GADM_GPKG, layer=adm2_layer)
    gdf["name"] = gdf.apply(map_38_provinces, axis=1)

    provs_gdf = gdf.dissolve(by="name", as_index=False)[["name", "geometry"]]
    provs_gdf["geometry"] = provs_gdf["geometry"].apply(_drop_tiny_islets)
    provs_gdf["geometry"] = provs_gdf["geometry"].simplify(tolerance=0.015, preserve_topology=True)

    provs_meta = pd.read_csv(PROVS_CSV)
    provs_meta["province_id"] = provs_meta["province_id"].astype(str).str.zfill(2)
    merged = provs_gdf.merge(provs_meta, on="name", how="inner")

    geojson = json.loads(merged.to_json(drop_id=True))
    for feat in geojson["features"]:
        geom = feat.get("geometry")
        if geom and "coordinates" in geom:
            geom["coordinates"] = _round_coords(geom["coordinates"], digits=3)

    out_prov = FRONTEND_DATA_DIR / "provinces_38.geojson"
    out_prov.write_text(json.dumps(geojson, separators=(",", ":")), encoding="utf-8")
    print(f"     Tersimpan: {out_prov} ({len(merged)} provinsi, {out_prov.stat().st_size / 1e6:.2f} MB)")

    print("2/2. Menyalin GeoJSON poligon kecamatan pantauan ke frontend/public/data/...")
    out_zones = FRONTEND_DATA_DIR / "monitoring_zones.geojson"
    shutil.copy2(ZONES_GEOJSON, out_zones)
    print(f"     Tersimpan: {out_zones} ({out_zones.stat().st_size / 1e6:.2f} MB)")
    print("\n=== ASET PETA FRONTEND SIAP ===")


if __name__ == "__main__":
    main()