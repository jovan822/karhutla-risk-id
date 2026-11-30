import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import requests

# Kode sampel resmi BMKG (Kemayoran, Jakarta Pusat)
SAMPLE_ADM4 = "31.71.03.1001"
URL = f"https://api.bmkg.go.id/publik/prakiraan-cuaca?adm4={SAMPLE_ADM4}"
OUTPUT_PATH = Path("data/raw/bmkg_sample.json")


def flatten_cuaca(cuaca_raw):
    """Meratakan struktur list bersarang BMKG menjadi satu daftar slot 3-jaman."""
    slots = []
    for item in cuaca_raw:
        if isinstance(item, list):
            slots.extend(item)
        elif isinstance(item, dict):
            slots.append(item)
    return slots


def main():
    print(f"Mengakses: {URL}")
    headers = {"User-Agent": "KarhutlaRisk-Phase0-Check/1.0"}

    try:
        resp = requests.get(URL, headers=headers, timeout=20)
        print(f"HTTP Status : {resp.status_code}")
        print(f"Waktu Respon: {resp.elapsed.total_seconds():.2f} detik\n")
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        print(f"[ERROR] Gagal mengambil data BMKG: {exc}")
        return

    # Simpan mentahan JSON untuk inspeksi lanjutan
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"JSON mentah disimpan ke: {OUTPUT_PATH}\n")

    try:
        lokasi = payload["data"][0]["lokasi"]
        cuaca_raw = payload["data"][0]["cuaca"]
    except (KeyError, IndexError, TypeError) as exc:
        print(f"[ERROR] Struktur JSON berbeda dari perkiraan: {exc}")
        print("Top-level keys:", list(payload.keys()))
        return

    print(
        f"Lokasi API : {lokasi.get('desa')}, Kec. {lokasi.get('kecamatan')}, "
        f"{lokasi.get('kotkab')}, {lokasi.get('provinsi')}"
    )
    print(f"Koordinat  : lat={lokasi.get('lat')}, lon={lokasi.get('lon')}\n")

    slots = flatten_cuaca(cuaca_raw)
    if not slots:
        print("[WARNING] Tidak ada slot cuaca yang ditemukan.")
        return

    print("Semua key dalam 1 slot cuaca:")
    print(sorted(slots[0].keys()), "\n")

    # Kelompokkan berdasarkan tanggal lokal (YYYY-MM-DD)
    grouped = defaultdict(list)
    for slot in slots:
        dt_str = slot.get("local_datetime") or slot.get("datetime") or ""
        tgl = dt_str[:10]
        grouped[tgl].append(slot)

    today = datetime.now().date()
    print("=== RINGKASAN PER HARI ===")
    for tgl in sorted(grouped.keys()):
        day_slots = grouped[tgl]
        try:
            horizon = (datetime.strptime(tgl, "%Y-%m-%d").date() - today).days
            h_label = f"H+{horizon}" if horizon >= 0 else f"H{horizon}"
        except ValueError:
            h_label = "H+?"

        jam_list = [(s.get("local_datetime") or "")[11:16] for s in day_slots]
        t_vals = [s["t"] for s in day_slots if s.get("t") is not None]
        hu_vals = [s["hu"] for s in day_slots if s.get("hu") is not None]
        ws_vals = [s["ws"] for s in day_slots if s.get("ws") is not None]
        tp_vals = [s["tp"] for s in day_slots if s.get("tp") is not None]

        t_str = f"{min(t_vals)}..{max(t_vals)} C" if t_vals else "N/A"
        hu_str = f"{min(hu_vals)}..{max(hu_vals)}%" if hu_vals else "N/A"
        ws_max_ms = (max(ws_vals) / 3.6) if ws_vals else None
        ws_str = f"max {max(ws_vals)} km/j ({ws_max_ms:.2f} m/s)" if ws_vals else "N/A"
        tp_str = f"sum {sum(tp_vals):.2f} mm (ada di {len(tp_vals)}/{len(day_slots)} slot)" if tp_vals else "TIDAK ADA / NULL"

        print(f"{h_label:>4} ({tgl}) | slot: {len(day_slots)} ({jam_list[0]} - {jam_list[-1]})")
        print(f"       t : {t_str} | hu: {hu_str} | ws: {ws_str}")
        print(f"       tp: {tp_str}")

    print("\n=== CONTOH 1 SLOT LENGKAP ===")
    print(json.dumps(slots[0], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()