export function normalizeProvId(id) {
  if (id === null || id === undefined) return ''
  return String(id).trim().padStart(2, '0')
}

export function classifyRisk(prob) {
  if (prob === null || prob === undefined || Number.isNaN(prob)) return 'Tidak Tersedia'
  if (prob >= 0.85) return 'Ekstrem'
  if (prob >= 0.70) return 'Tinggi'
  if (prob >= 0.40) return 'Sedang'
  return 'Rendah'
}

export function getRiskStyle(prob, isUrbanMasked = false) {
  if (isUrbanMasked) {
    return {
      label: 'Zona Perkotaan',
      fill: '#475569',
      stroke: '#94a3b8',
      badgeBg: 'bg-slate-700/80 text-slate-200 border-slate-500/50',
      dot: 'bg-slate-400',
    }
  }
  if (prob === null || prob === undefined || Number.isNaN(prob)) {
    return {
      label: 'Menunggu Data',
      fill: '#334155',
      stroke: '#64748b',
      badgeBg: 'bg-slate-800 text-slate-300 border-slate-600/50',
      dot: 'bg-slate-500',
    }
  }
  if (prob >= 0.85) {
    return {
      label: 'Ekstrem',
      fill: '#dc2626',
      stroke: '#fca5a5',
      badgeBg: 'bg-red-500/20 text-red-300 border-red-500/50',
      dot: 'bg-red-500',
    }
  }
  if (prob >= 0.70) {
    return {
      label: 'Tinggi',
      fill: '#ea580c',
      stroke: '#fdba74',
      badgeBg: 'bg-orange-500/20 text-orange-300 border-orange-500/50',
      dot: 'bg-orange-500',
    }
  }
  if (prob >= 0.40) {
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

export const FEATURE_LABELS = {
  temp_max_c: 'Suhu Maksimum (°C)',
  humidity_min_pct: 'Kelembapan Minimum (%)',
  wind_speed_max_ms: 'Kecepatan Angin Maks (m/s)',
  rain_mm: 'Curah Hujan Harian (mm)',
  vpd_kpa: 'Defisit Tekanan Uap / VPD (kPa)',
  rain_7d_mm: 'Akumulasi Hujan 7 Hari (mm)',
  dry_streak_days: 'Rentetan Hari Kering (hari)',
  month_sin: 'Siklus Musiman (Sin)',
  month_cos: 'Siklus Musiman (Cos)',
  hist_fire_density: 'Kepadatan Api Historis (2013–2022)',
  area_km2: 'Luas Wilayah Kecamatan (km²)',
}

/**
 * Mengagregasi prediksi level kecamatan menjadi ringkasan per provinsi
 * menggunakan pendekatan konservatif (risiko maksimum zona dalam provinsi).
 */
export function buildProvinceSummaries(provinces, zones, predictions, hotspotAreas, horizon) {
  const predByZone = new Map()
  for (const p of predictions) {
    if (Number(p.horizon) === Number(horizon)) {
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
      riskCategory: prov.is_urban_masked ? 'Zona Perkotaan' : classifyRisk(maxProb),
      hotspotCount: hsArea.hotspot_count || 0,
      unionAreaKm2: hsArea.union_area_km2 || 0,
      unionAreaHa: hsArea.union_area_ha || 0,
    })
  }

  return summaryMap
}