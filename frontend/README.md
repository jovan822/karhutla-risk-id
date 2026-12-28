# HotspotRiskID Frontend

Aplikasi peta interaktif berbasis **React 19**, **Vite**, **Tailwind CSS v4**, dan **Leaflet** untuk memvisualisasikan prediksi probabilitas risiko karhutla H+0 s.d. H+2 serta titik panas aktif 24 jam NASA FIRMS dari Supabase.

## Menjalankan Secara Lokal

```bash
cp .env.example .env
# Isi VITE_SUPABASE_URL dan VITE_SUPABASE_ANON_KEY (gunakan anon/publishable key)
npm ci
npm run dev
```

## Skrip Tersedia

- `npm run dev` — Menjalankan server pengembangan Vite
- `npm test` — Menjalankan unit test utilitas (`node --test tests/*.test.mjs`)
- `npm run lint` — Memeriksa kualitas kode dengan ESLint
- `npm run build` — Membangun bundle produksi ke `dist/`
