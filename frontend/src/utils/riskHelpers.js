export const DEFAULT_DECISION_THRESHOLD = 0.19

export function normalizeProvId(id) {
  if (id === null || id === undefined) return ''
  return String(id).trim().padStart(2, '0')
}

export function getRiskThresholds(decisionThreshold = DEFAULT_DECISION_THRESHOLD) {
  const parsed = Number(decisionThreshold)
  const base = Number.isFinite(parsed) && parsed > 0 ? parsed : DEFAULT_DECISION_THRESHOLD
  const sedang = Number(base.toFixed(2))
  const tinggi = Math.max(Number((sedang + 0.22).toFixed(2)), 0.45)
  const ekstrem = Math.max(Number((tinggi + 0.25).toFixed(2)), 0.72)
  return { sedang, tinggi, ekstrem }
}

export function classifyRisk(prob, decisionThreshold = DEFAULT_DECISION_THRESHOLD) {
  if (prob === null || prob === undefined || Number.isNaN(Number(prob))) {
    return 'Menunggu Data'
  }
  const p = Number(prob)
  const { sedang, tinggi, ekstrem } = getRiskThresholds(decisionThreshold)
  if (p >= ekstrem) return 'Ekstrem'
  if (p >= tinggi) return 'Tinggi'
  if (p >= sedang) return 'Sedang'
  return 'Rendah'
}

export function getRiskStyle(prob, isUrbanMasked = false, decisionThreshold = DEFAULT_DECISION_THRESHOLD) {
  if (isUrbanMasked) {
    return {
      label: 'Zona Perkotaan',
      fill: '#475569',
      stroke: '#94a3b8',
      badgeBg: 'bg-slate-700/80 text-slate-200 border-slate-500/50',
      dot: 'bg-slate-400',
    }
  }
  if (prob === null || prob === undefined || Number.isNaN(Number(prob))) {
    return {
      label: 'Menunggu Data',
      fill: '#334155',
      stroke: '#64748b',
      badgeBg: 'bg-slate-800 text-slate-300 border-slate-600/50',
      dot: 'bg-slate-500',
    }
  }

  const p = Number(prob)
  const { sedang, tinggi, ekstrem } = getRiskThresholds(decisionThreshold)

  if (p >= ekstrem) {
    return {
      label: 'Ekstrem',
      fill: '#dc2626',
      stroke: '#fca5a5',
      badgeBg: 'bg-red-500/20 text-red-300 border-red-500/50',
      dot: 'bg-red-500',
    }
  }
  if (p >= tinggi) {
    return {
      label: 'Tinggi',
      fill: '#ea580c',
      stroke: '#fdba74',
      badgeBg: 'bg-orange-500/20 text-orange-300 border-orange-500/50',
      dot: 'bg-orange-500',
    }
  }
  if (p >= sedang) {
    return {
      label: 'Sedang',
      fill: '#eab308',
      stroke: '#fde047',
      badgeBg: 'bg-yellow-500/20 text-yellow-200 border-yellow-500/50',
      dot: 'bg-yellow-400',
    }
  }
  return {
    label: 'Rendah',
    fill: '#16a34a',
    stroke: '#86efac',
    badgeBg: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/50',
    dot: 'bg-emerald-500',
  }
}

export function formatPercent(val, digits = 1) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return '—'
  return `${(Number(val) * 100).toFixed(digits)}%`
}

export function formatDateId(dateStr) {
  if (!dateStr) return '—'
  try {
    const d = new Date(`${dateStr}T00:00:00`)
    return new Intl.DateTimeFormat('id-ID', {
      weekday: 'short',
      day: 'numeric',
      month: 'short',
      year: 'numeric',
    }).format(d)
  } catch {
    return dateStr
  }
}

export function formatDateTimeWib(isoStr) {
  if (!isoStr) return '—'
  try {
    const d = new Date(isoStr)
    return `${new Intl.DateTimeFormat('id-ID', {
      day: '2-digit',
      month: 'short',
      year: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
      timeZone: 'Asia/Jakarta',
    }).format(d)} WIB`
  } catch {
    return isoStr
  }
}

export function escapeHtml(value) {
  if (value === null || value === undefined) return ''
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

/**
 * Menghitung luas gabungan geometris (geometric union) dari kotak piksel VIIRS 375m
 * menggunakan proyeksi equal-area silindris (setara +proj=cea di backend) agar piksel
 * yang bertumpuk tidak terhitung ganda pada level kecamatan.
 */
export function computeHotspotUnionArea(hotspots, halfDeg = 0.00169) {
  if (!Array.isArray(hotspots) || hotspots.length === 0) {
    return { areaKm2: 0, areaHa: 0 }
  }

  const R = 6371007.2
  const DEG2RAD = Math.PI / 180
  const rects = []
  const xSet = new Set()

  for (const h of hotspots) {
    const lat = Number(h?.lat)
    const lon = Number(h?.lon)
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) continue

    const x1 = R * (lon - halfDeg) * DEG2RAD
    const x2 = R * (lon + halfDeg) * DEG2RAD
    const y1 = R * Math.sin((lat - halfDeg) * DEG2RAD)
    const y2 = R * Math.sin((lat + halfDeg) * DEG2RAD)

    rects.push({ x1, x2, y1: Math.min(y1, y2), y2: Math.max(y1, y2) })
    xSet.add(x1)
    xSet.add(x2)
  }

  if (rects.length === 0) return { areaKm2: 0, areaHa: 0 }

  const xs = Array.from(xSet).sort((a, b) => a - b)
  let totalAreaM2 = 0

  for (let i = 0; i < xs.length - 1; i += 1) {
    const xLeft = xs[i]
    const xRight = xs[i + 1]
    const dx = xRight - xLeft
    if (dx <= 0) continue

    const yIntervals = []
    for (const r of rects) {
      if (r.x1 <= xLeft && r.x2 >= xRight) {
        yIntervals.push([r.y1, r.y2])
      }
    }
    if (yIntervals.length === 0) continue

    yIntervals.sort((a, b) => a[0] - b[0])
    let coveredY = 0
    let [curStart, curEnd] = yIntervals[0]
    for (let j = 1; j < yIntervals.length; j += 1) {
      const [nextStart, nextEnd] = yIntervals[j]
      if (nextStart <= curEnd) {
        if (nextEnd > curEnd) curEnd = nextEnd
      } else {
        coveredY += curEnd - curStart
        curStart = nextStart
        curEnd = nextEnd
      }
    }
    coveredY += curEnd - curStart
    totalAreaM2 += dx * coveredY
  }

  const areaKm2 = totalAreaM2 / 1e6
  return {
    areaKm2: Number(areaKm2.toFixed(4)),
    areaHa: Number((areaKm2 * 100).toFixed(2)),
  }
}

export const SPATIAL_PLAN_B_FEATURES = new Set([
  'area_km2',
  'log_area_km2',
  'hist_fire_density',
  'hist_fire_day_rate',
  'zone_month_fire_rate',
  'zone_month_fire_rate_norm',
  'drought_exposure',
  'drought_exposure_norm',
])

export const FEATURE_LABELS = {
  temp_max_c: 'Suhu Maksimum (°C)',
  humidity_min_pct: 'Kelembapan Minimum (%)',
  wind_speed_max_ms: 'Kecepatan Angin Maks (m/s)',
  rain_mm: 'Curah Hujan Harian (mm)',
  vpd_kpa: 'Defisit Tekanan Uap / VPD (kPa)',
  rain_7d_mm: 'Akumulasi Hujan 7 Hari (mm)',
  rain_14d_mm: 'Akumulasi Hujan 14 Hari (mm)',
  rain_30d_mm: 'Akumulasi Hujan 30 Hari / Gambut (mm)',
  api_30d_mm: 'Indeks Peluruhan Hujan Gambut 30 Hari / API (mm)',
  vpd_7d_mean: 'Rata-rata VPD 7 Hari (kPa)',
  temp_7d_mean: 'Rata-rata Suhu Maks 7 Hari (°C)',
  temp_anomaly_7d: 'Anomali Lonjakan Suhu 7 Hari (°C)',
  vpd_anomaly_7d: 'Anomali Lonjakan VPD 7 Hari (kPa)',
  dry_streak_days: 'Rentetan Hari Kering (hari)',
  month_sin: 'Siklus Musim (Sinus)',
  month_cos: 'Siklus Musim (Kosinus)',
  area_km2: 'Luas Wilayah Kecamatan (km²)',
  log_area_km2: 'Skala Log Luas Kecamatan (ln km²)',
  hist_fire_density: 'Densitas Hotspot Historis (13–22)',
  hist_fire_day_rate: 'Frekuensi Hari Kebakaran Historis',
  zone_month_fire_rate: 'Kerawanan Musiman Zona (Bulanan)',
  zone_month_fire_rate_norm: 'Kerawanan Musiman Zona Terstandar (per 500 km²)',
  drought_exposure: 'Indeks Paparan Kekeringan (VPD × Densitas)',
  drought_exposure_norm: 'Indeks Paparan Kekeringan Terstandar (VPD × Musiman)',
  fire_lag_1d: 'Status Api Kemarin (H-1)',
  fire_count_7d_lag: 'Akumulasi Hotspot 7 Hari Terakhir (H-7..H-1)',
  days_since_last_fire: 'Jeda Hari Sejak Api Terakhir (1–30 hari)',
  neighbor_hotspot_count_7d: 'Hotspot Zona Tetangga 7 Hari (Radius 75 km)',
}

/**
 * Mengagregasi prediksi level kecamatan menjadi ringkasan per provinsi
 * menggunakan pendekatan konservatif (risiko maksimum zona dalam provinsi).
 */
export function buildProvinceSummaries(
  provinces,
  zones,
  predictions,
  hotspotAreas,
  horizon,
  decisionThreshold = DEFAULT_DECISION_THRESHOLD
) {
  const predByZone = new Map()
  for (const p of predictions) {
    if (Number(p.horizon) !== Number(horizon)) continue
    const existing = predByZone.get(p.zone_id)
    if (!existing || String(p.forecast_date || '') > String(existing.forecast_date || '')) {
      predByZone.set(p.zone_id, p)
    }
  }

  const areaByProv = new Map()
  for (const a of hotspotAreas) {
    areaByProv.set(normalizeProvId(a.province_id), a)
  }

  const zonesByProv = new Map()
  for (const z of zones) {
    const pid = normalizeProvId(z.province_id)
    if (!zonesByProv.has(pid)) zonesByProv.set(pid, [])
    zonesByProv.get(pid).push({
      ...z,
      province_id: pid,
      prediction: predByZone.get(z.zone_id) || null,
    })
  }

  const summaryMap = new Map()
  for (const prov of provinces) {
    const pid = normalizeProvId(prov.province_id)
    const provZones = zonesByProv.get(pid) || []
    const validZones = provZones.filter((z) => z.prediction !== null)

    let maxProb = null
    let avgProb = null
    let peakZone = null

    if (!prov.is_urban_masked && validZones.length > 0) {
      validZones.sort((a, b) => b.prediction.prob_calibrated - a.prediction.prob_calibrated)
      peakZone = validZones[0]
      maxProb = peakZone.prediction.prob_calibrated
      avgProb =
        validZones.reduce((acc, z) => acc + Number(z.prediction.prob_calibrated), 0) /
        validZones.length
    }

    const hsArea = areaByProv.get(pid) || {
      hotspot_count: 0,
      union_area_km2: 0,
      union_area_ha: 0,
    }

    summaryMap.set(pid, {
      ...prov,
      province_id: pid,
      zones: provZones.sort(
        (a, b) => (b.prediction?.prob_calibrated ?? -1) - (a.prediction?.prob_calibrated ?? -1)
      ),
      validZoneCount: validZones.length,
      maxProb,
      avgProb,
      peakZone,
      riskCategory: prov.is_urban_masked
        ? 'Zona Perkotaan'
        : classifyRisk(maxProb, decisionThreshold),
      hotspotCount: hsArea.hotspot_count || 0,
      unionAreaKm2: hsArea.union_area_km2 || 0,
      unionAreaHa: hsArea.union_area_ha || 0,
    })
  }

  return summaryMap
}

export function parseViewParams(search = '') {
  const params = new URLSearchParams(search)
  const rawH = Number(params.get('h'))
  const h = Number.isInteger(rawH) && rawH >= 0 && rawH <= 2 ? rawH : 0
  const rawProv = params.get('prov')?.trim() || ''
  const rawZone = params.get('zone')?.trim() || ''
  return {
    h,
    prov: /^\d{1,2}$/.test(rawProv) ? normalizeProvId(rawProv) : null,
    zone: /^Z\d{3,4}$/i.test(rawZone) ? rawZone.toUpperCase() : null,
  }
}

export function buildViewSearch({ prov = null, zone = null, h = 0 } = {}) {
  const params = new URLSearchParams()
  if (prov) params.set('prov', normalizeProvId(prov))
  if (zone) params.set('zone', String(zone).trim().toUpperCase())
  if (h === 1 || h === 2) params.set('h', String(h))
  const qs = params.toString()
  return qs ? `?${qs}` : ''
}

export const RISK_FILTER_OPTIONS = [
  { key: 'all', label: 'Semua' },
  { key: 'sedang', label: 'Sedang+' },
  { key: 'tinggi', label: 'Tinggi+' },
  { key: 'ekstrem', label: 'Ekstrem' },
]

export function matchesRiskFilter(
  prob,
  filterKey = 'all',
  isUrbanMasked = false,
  decisionThreshold = DEFAULT_DECISION_THRESHOLD
) {
  if (!filterKey || filterKey === 'all') return true
  if (isUrbanMasked || prob === null || prob === undefined || Number.isNaN(Number(prob))) {
    return false
  }
  const p = Number(prob)
  const { sedang, tinggi, ekstrem } = getRiskThresholds(decisionThreshold)
  if (filterKey === 'ekstrem') return p >= ekstrem
  if (filterKey === 'tinggi') return p >= tinggi
  if (filterKey === 'sedang') return p >= sedang
  return true
}

export function computeHorizonTrend(horizonItems) {
  const valid = (Array.isArray(horizonItems) ? horizonItems : [])
    .map((item) => ({
      horizon: Number(item?.horizon),
      prob: item?.data?.prob_calibrated === null || item?.data?.prob_calibrated === undefined
        ? NaN
        : Number(item.data.prob_calibrated),
    }))
    .filter((p) => Number.isFinite(p.horizon) && Number.isFinite(p.prob))
    .sort((a, b) => a.horizon - b.horizon)

  if (valid.length < 2) return null

  const first = valid[0]
  const last = valid[valid.length - 1]
  const deltaPp = Math.round((last.prob - first.prob) * 100)
  // +/-2 pp deadzone avoids labeling tiny calibration jitter as a trend
  const direction = deltaPp >= 2 ? 'up' : deltaPp <= -2 ? 'down' : 'flat'
  return { first, last, deltaPp, direction, points: valid }
}