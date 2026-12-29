# Eksperimen Bias Ukuran Wilayah: Poligon Kecamatan vs Grid Seragam 0.25°

| Geometri Target | Pos Rate Test | Test PR-AUC | Test ROC-AUC | Test F1.5 | Brier | ρ(area, pred) | ρ(area, actual) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Poligon Kecamatan (area_km2 bervariasi) | 8.17% | **0.4732** | 0.8669 | 0.5035 | 0.0562 | `+0.1964` | `+0.0720` |
| Grid Seragam 0.25° x 0.25° (~770 km²) | 5.37% | **0.4226** | 0.8806 | 0.4667 | 0.0389 | `-0.0345` | `-0.0372` |
