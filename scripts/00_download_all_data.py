import re
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

FIRMS_DIR = Path("data/raw/firms")
GEO_DIR = Path("data/raw/geo")

FIRMS_YEARS = range(2013, 2026)  # 2013 s.d. 2025
GADM_URL = "https://geodata.ucdavis.edu/gadm/gadm4.1/gpkg/gadm41_IDN.gpkg"
WILAYAH_URLS = [
    "https://raw.githubusercontent.com/cahyadsn/wilayah/master/db/wilayah.sql",
    "https://raw.githubusercontent.com/cahyadsn/wilayah/main/db/wilayah.sql",
]

HEADERS = {"User-Agent": "KarhutlaRisk-DataDownloader/1.0"}


def download_file(url: str, dest: Path, desc: str, min_bytes: int = 1024, retries: int = 3) -> bool:
    """Unduh file secara streaming dengan progress bar dan auto-resume."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"  [SKIP] Sudah ada: {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return True

    tmp_path = dest.with_suffix(dest.suffix + ".part")

    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, headers=HEADERS, stream=True, timeout=60) as resp:
                if resp.status_code == 404:
                    print(f"  [404 ] Tidak ditemukan di server: {url}")
                    return False
                resp.raise_for_status()

                content_type = resp.headers.get("Content-Type", "").lower()
                if "text/html" in content_type and not dest.suffix == ".html":
                    print(f"  [WARN] Server mengembalikan halaman HTML, bukan data mentah: {url}")
                    return False

                total = int(resp.headers.get("Content-Length", 0))
                with (
                    open(tmp_path, "wb") as f,
                    tqdm(
                        total=total if total > 0 else None,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=f"  {desc}",
                        leave=False,
                    ) as bar,
                ):
                    for chunk in resp.iter_content(chunk_size=1024 * 64):
                        if chunk:
                            f.write(chunk)
                            bar.update(len(chunk))

            tmp_path.replace(dest)
            print(f"  [ OK ] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
            return True

        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            print(f"  [RETRY {attempt}/{retries}] Gagal unduh {desc}: {exc}")
            time.sleep(2 * attempt)

    print(f"  [FAIL] Gagal permanen mengunduh {desc}")
    return False


def download_firms():
    print("\n=== 1/3. MENGUNDUH NASA FIRMS VIIRS S-NPP INDONESIA (2013-2025) ===")
    failed_years = []
    for year in FIRMS_YEARS:
        url = (
            f"https://firms.modaps.eosdis.nasa.gov/data/country/viirs-snpp/"
            f"{year}/viirs-snpp_{year}_Indonesia.csv"
        )
        dest = FIRMS_DIR / f"viirs-snpp_{year}_Indonesia.csv"
        ok = download_file(url, dest, desc=f"FIRMS {year}", min_bytes=5_000)
        if not ok:
            failed_years.append(year)

    if failed_years:
        print(f"\n[PERHATIAN] Tahun yang belum terunduh: {failed_years}")
        print("Beritahu saya tahun yang gagal tersebut agar kita tarik lewat API FIRMS.")
    else:
        print("\nSemua tahun FIRMS (2013-2025) berhasil diunduh.")


def download_gadm():
    print("\n=== 2/3. MENGUNDUH POLIGON INDONESIA GADM 4.1 (.gpkg) ===")
    dest = GEO_DIR / "gadm41_IDN.gpkg"
    download_file(GADM_URL, dest, desc="GADM 4.1 IDN", min_bytes=10_000_000)


def download_and_parse_wilayah():
    print("\n=== 3/3. MENGUNDUH & MEMPARSING KODE WILAYAH ADM4 (38 PROVINSI) ===")
    sql_path = GEO_DIR / "wilayah.sql"
    csv_path = GEO_DIR / "kode_wilayah_kemendagri.csv"

    ok = False
    for url in WILAYAH_URLS:
        if download_file(url, sql_path, desc="wilayah.sql", min_bytes=100_000):
            ok = True
            break

    if not ok:
        print("[ERROR] Gagal mengunduh file kode wilayah dari GitHub.")
        return

    print("  Memparsing wilayah.sql ke CSV...")
    text = sql_path.read_text(encoding="utf-8", errors="ignore")
    pattern = re.compile(r"\('([0-9\.]+)'\s*,\s*'((?:[^'\\]|\\.|'')*)'\)")

    rows = []
    for kode, nama in pattern.findall(text):
        nama_clean = nama.replace("\\'", "'").replace("''", "'").strip()
        level = kode.count(".") + 1  # 1=Prov, 2=Kab/Kota, 3=Kec(adm3), 4=Desa(adm4)
        rows.append((kode, nama_clean, level))

    df = pd.DataFrame(rows, columns=["kode", "nama", "level"]).drop_duplicates(subset=["kode"])
    df.to_csv(csv_path, index=False, encoding="utf-8")

    counts = df["level"].value_counts().sort_index().to_dict()
    print(f"  [ OK ] Disimpan ke: {csv_path}")
    print(
        f"  Ringkasan -> Provinsi (L1): {counts.get(1, 0)} | "
        f"Kab/Kota (L2): {counts.get(2, 0)} | "
        f"Kecamatan/adm3 (L3): {counts.get(3, 0)} | "
        f"Desa/adm4 (L4): {counts.get(4, 0):,}"
    )


def main():
    download_firms()
    download_gadm()
    download_and_parse_wilayah()
    print("\n=== SELESAI FASE UNDUH OTOMATIS ===")


if __name__ == "__main__":
    main()