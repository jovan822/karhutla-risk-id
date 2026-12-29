# HotspotRiskID (`karhutla-risk-id`)

Sistem peringatan dini dan pemetaan interaktif probabilitas risiko kebakaran hutan dan lahan (**karhutla**) **H+0 s.d. H+2** pada **38 provinsi Indonesia** yang menggabungkan prakiraan cuaca **BMKG**, observasi cuaca aktual **Open-Meteo**, pemantauan titik panas satelit 24 jam **NASA FIRMS (VIIRS S-NPP 375 m)**, serta model Machine Learning **LightGBM** terkalibrasi.

- **Aplikasi Live:** [https://hotspotriskid.vercel.app](https://hotspotriskid.vercel.app)

---

## Arsitektur Sistem

```mermaid
flowchart LR
    A["Open-Meteo Archive (H-5..H-1 Aktual)"] --> C["GitHub Actions Cron\n07_daily_inference_cron.py"]
    B["API Publik BMKG (H+0..H+2 Prakiraan)"] --> C
    D["NASA FIRMS VIIRS NRT (24j) + Filter Eksklusi Statis"] --> C
    M["models/winner_model.joblib\n(LightGBM + PlattLogitCalibrator)"] --> C
    C --> DB["Supabase PostgreSQL + RLS"]
    DB --> UI["Frontend React + Vite + Tailwind + Leaflet\n(Vercel)"]
```

### Sumber Data Utama
1. **Prakiraan Cuaca H+0..H+2:** API Publik BMKG (`/publik/prakiraan-cuaca?adm4=...`) dengan konversi angin 10 m ke 2 m (FAO-56) dan perhitungan *Vapor Pressure Deficit* (VPD Magnus-Tetens).
2. **Histori Cuaca Aktual 30 Hari:** Open-Meteo (*daily backfill* `H-5..H-1` per zona waktu WIB/WITA/WIT) untuk menjaga akurasi fitur memori kekeringan gambut (`rain_7d_mm`, `rain_30d_mm`, `api_30d_mm`, `dry_streak_days`).
3. **Titik Panas Aktif 24 Jam:** NASA FIRMS `VIIRS_SNPP_NRT` (*confidence nominal/high*) dengan filter eksklusi sumber panas statis non-karhutla (28 lokasi aktif kawah gunung api, kilang migas, pabrik baja, LNG, dan smelter nikel di `scripts/nrt_exclusion_rules.py`).
4. **Data Pelatihan Historis (2013–2025):** NASA FIRMS VIIRS S-NPP Indonesia, NASA POWER Agroclimatology (`T2M_MAX`, `T2MDEW`, `WS2M_MAX`, `PRECTOTCORR`), poligon GADM 4.1, dan kode wilayah Kemendagri.

---

## Metodologi Machine Learning & Evaluasi

- **Time-Based Split (Bebas Kebocoran Temporal):**
  - **Train:** `2013–2022` (5-Fold *Unique-Date TimeSeriesSplit* + `FoldSpatialFeaturesTransformer` terstandar luas bebas *data leakage*)
  - **Validation:** `2023` (El Niño kuat) + kalibrasi multi-rezim `2018–2023`
  - **Blind Test:** `2024–2025` (`108.188` baris pada `148` zona bersih, *imbalanced* alami `8,17%` hari api)
- **Model Pemenang Aktif (Model v2):** `LightGBM [Plan B — Area-Normalized Spatial & Seasonality]` dengan kalibrasi `PlattLogitSigmoid`, *feature importance* berbasis **Information Gain (%)**, dan *decision threshold* F1.5 = `0.19`:
  - **Accuracy:** `86,56%` | **Precision:** `0,3254` | **Recall:** `0,6020` | **F1:** `0,4224` | **F1.5:** `0,4772` | **ROC-AUC:** `0,8540` | **PR-AUC:** `0,4069` | **Brier Score:** `0,0601` | **FPR:** `11,10%`

---

## Struktur Repositori

```text
.
├── .github/workflows/
│   ├── ci.yml                     # CI otomatis: Python unit/model check & Frontend test/lint/build
│   └── daily_cron.yml             # Cron inferensi harian BMKG + Open-Meteo + FIRMS (Python 3.14)
├── data/processed/                # Zona pantauan, 38 provinsi, GeoJSON, profil spasial
├── frontend/                      # Aplikasi web React 19 + Vite + Tailwind v4 + Leaflet
│   ├── public/data/               # Aset peta GeoJSON provinsi & kecamatan (lazy-loaded)
│   ├── src/                       # Komponen UI (MapView, DetailPanel, SearchBar, ModelEvalModal, ErrorBoundary)
│   └── tests/                     # Unit test utilitas frontend (node --test)
├── models/                        # Artefak winner_model.joblib, model_metrics.json, plot evaluasi
├── scripts/                       # Pipeline data (00..09), ml_utils.py, nrt_exclusion_rules.py
├── supabase/                      # schema.sql (idempotent + RLS) & schema2.sql (grants)
├── tests/                         # Unit test Python (unittest / pytest)
├── requirements.txt               # Dependensi Python (6 paket inti ML dikunci persis)
└── .env.example                   # Template variabel environment backend/cron
```

---

## Panduan Setup Lokal

### 1. Backend & Pipeline Python
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Isi SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, dan FIRMS_MAP_KEY pada .env
```

Jalankan skema SQL di Supabase SQL Editor secara berurutan:
1. `supabase/schema.sql`
2. `supabase/schema2.sql`

Jalankan unit test Python & verifikasi kompatibilitas `models/winner_model.joblib`:
```bash
python -m unittest discover -s tests -v
```

### 2. Frontend React + Leaflet
```bash
cd frontend
cp .env.example .env
# Isi VITE_SUPABASE_URL dan VITE_SUPABASE_ANON_KEY pada frontend/.env
npm ci
npm test
npm run dev
```

### 3. Retraining Pipeline v2 (Opsional, Memerlukan `data/raw/`)
```bash
python scripts/00_download_all_data.py
python scripts/01_clean_firms.py
python scripts/02_build_spatial_mask.py --ignore-checkpoint
python scripts/03_fetch_nasa_power.py
python scripts/04_build_ml_dataset.py
python scripts/05_train_and_evaluate.py
python scripts/08_export_frontend_geo.py
python scripts/09_generate_eval_plots.py
python scripts/06_seed_supabase.py
```

---

## Lisensi

Proyek ini dirilis di bawah lisensi [MIT](LICENSE).
