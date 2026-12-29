import test from 'node:test'
import assert from 'node:assert/strict'
import {
  DEFAULT_DECISION_THRESHOLD,
  FEATURE_LABELS,
  RISK_FILTER_OPTIONS,
  SPATIAL_PLAN_B_FEATURES,
  buildProvinceSummaries,
  buildViewSearch,
  classifyRisk,
  computeHorizonTrend,
  computeHotspotUnionArea,
  escapeHtml,
  getRiskStyle,
  getRiskThresholds,
  matchesRiskFilter,
  normalizeProvId,
  parseViewParams,
} from '../src/utils/riskHelpers.js'

test('normalizeProvId pads single-digit codes to 2 characters', () => {
  assert.equal(normalizeProvId(1), '01')
  assert.equal(normalizeProvId('14'), '14')
  assert.equal(normalizeProvId(null), '')
})

test('getRiskThresholds & classifyRisk follow default v2 threshold (0.19) and custom thresholds', () => {
  assert.equal(DEFAULT_DECISION_THRESHOLD, 0.19)
  assert.deepEqual(getRiskThresholds(), { sedang: 0.19, tinggi: 0.45, ekstrem: 0.72 })

  const t = getRiskThresholds(0.18)
  assert.deepEqual(t, { sedang: 0.18, tinggi: 0.45, ekstrem: 0.72 })

  assert.equal(classifyRisk(0.17, 0.18), 'Rendah')
  assert.equal(classifyRisk(0.18, 0.18), 'Sedang')
  assert.equal(classifyRisk(0.45, 0.18), 'Tinggi')
  assert.equal(classifyRisk(0.72, 0.18), 'Ekstrem')
  assert.equal(getRiskStyle(0.19, false, 0.18).label, 'Sedang')
  assert.equal(getRiskStyle(0.9, true, 0.18).label, 'Zona Perkotaan')
})

test('escapeHtml sanitizes HTML special characters against XSS', () => {
  const payload = `<img src=x onerror="alert('xss')"> & test`
  assert.equal(
    escapeHtml(payload),
    '&lt;img src=x onerror=&quot;alert(&#39;xss&#39;)&quot;&gt; &amp; test'
  )
})

test('computeHotspotUnionArea deduplicates overlapping VIIRS 375m pixels', () => {
  assert.deepEqual(computeHotspotUnionArea([]), { areaKm2: 0, areaHa: 0 })

  const single = computeHotspotUnionArea([{ lat: -2.0, lon: 113.0 }])
  assert.ok(single.areaHa > 13.8 && single.areaHa < 14.4)

  const duplicate = computeHotspotUnionArea([
    { lat: -2.0, lon: 113.0 },
    { lat: -2.0, lon: 113.0 },
  ])
  assert.equal(duplicate.areaHa, single.areaHa)

  const halfOverlap = computeHotspotUnionArea([
    { lat: -2.0, lon: 113.0 },
    { lat: -2.0, lon: 113.0 + 0.00169 },
  ])
  assert.ok(Math.abs(halfOverlap.areaHa - single.areaHa * 1.5) < 0.05)

  const disjoint = computeHotspotUnionArea([
    { lat: -2.0, lon: 113.0 },
    { lat: -2.0, lon: 113.2 },
  ])
  assert.ok(Math.abs(disjoint.areaHa - single.areaHa * 2.0) < 0.05)
})

test('buildProvinceSummaries aggregates peak zone risk and urban mask properly', () => {
  const provinces = [
    { province_id: '31', name: 'DKI Jakarta', is_urban_masked: true },
    { province_id: '14', name: 'Riau', is_urban_masked: false },
  ]
  const zones = [
    { zone_id: 'Z111', province_id: '14', kecamatan_name: 'Sungai Sembilan' },
    { zone_id: 'Z112', province_id: '14', kecamatan_name: 'Bukit Batu' },
  ]
  const predictions = [
    { zone_id: 'Z111', horizon: 0, forecast_date: '2026-08-01', prob_calibrated: 0.25 },
    { zone_id: 'Z112', horizon: 0, forecast_date: '2026-08-01', prob_calibrated: 0.55 },
  ]
  const hotspotAreas = [
    { province_id: '14', hotspot_count: 5, union_area_km2: 0.65, union_area_ha: 65.0 },
  ]

  const map = buildProvinceSummaries(provinces, zones, predictions, hotspotAreas, 0, 0.18)
  assert.equal(map.get('31').riskCategory, 'Zona Perkotaan')
  assert.equal(map.get('14').riskCategory, 'Tinggi')
  assert.equal(map.get('14').maxProb, 0.55)
  assert.equal(map.get('14').peakZone.zone_id, 'Z112')
  assert.equal(map.get('14').hotspotCount, 5)
})

test('v2 and v3 feature labels and spatial feature set are registered', () => {
  for (const key of [
    'api_30d_mm',
    'temp_anomaly_7d',
    'vpd_anomaly_7d',
    'zone_month_fire_rate_norm',
    'drought_exposure_norm',
    'log_area_km2',
    'fire_lag_1d',
    'fire_count_7d_lag',
    'days_since_last_fire',
    'neighbor_hotspot_count_7d',
  ]) {
    assert.ok(FEATURE_LABELS[key], `Missing label for ${key}`)
  }
  assert.ok(SPATIAL_PLAN_B_FEATURES.has('zone_month_fire_rate_norm'))
  assert.ok(SPATIAL_PLAN_B_FEATURES.has('drought_exposure_norm'))
  assert.ok(SPATIAL_PLAN_B_FEATURES.has('log_area_km2'))
})

test('parseViewParams & buildViewSearch validate and serialize deep-link params', () => {
  assert.deepEqual(parseViewParams('?prov=62&zone=z052&h=2'), {
    h: 2,
    prov: '62',
    zone: 'Z052',
  })
  assert.deepEqual(parseViewParams('?prov=<script>&zone=bad&h=99'), {
    h: 0,
    prov: null,
    zone: null,
  })
  assert.equal(buildViewSearch({ prov: '62', zone: 'Z052', h: 1 }), '?prov=62&zone=Z052&h=1')
  assert.equal(buildViewSearch({ prov: null, zone: null, h: 0 }), '')
})

test('matchesRiskFilter filters probabilities against dynamic thresholds and urban mask', () => {
  assert.equal(RISK_FILTER_OPTIONS.length, 4)
  assert.equal(matchesRiskFilter(null, 'all', true, 0.19), true)
  assert.equal(matchesRiskFilter(0.9, 'sedang', true, 0.19), false)
  assert.equal(matchesRiskFilter(null, 'sedang', false, 0.19), false)

  assert.equal(matchesRiskFilter(0.18, 'sedang', false, 0.19), false)
  assert.equal(matchesRiskFilter(0.19, 'sedang', false, 0.19), true)
  assert.equal(matchesRiskFilter(0.44, 'tinggi', false, 0.19), false)
  assert.equal(matchesRiskFilter(0.45, 'tinggi', false, 0.19), true)
  assert.equal(matchesRiskFilter(0.71, 'ekstrem', false, 0.19), false)
  assert.equal(matchesRiskFilter(0.72, 'ekstrem', false, 0.19), true)
})

test('computeHorizonTrend computes direction, deltaPp, and handles partial horizons', () => {
  assert.equal(computeHorizonTrend([{ horizon: 0, data: { prob_calibrated: 0.2 } }]), null)
  assert.equal(
    computeHorizonTrend([
      { horizon: 0, data: { prob_calibrated: 0.2 } },
      { horizon: 1, data: null },
    ]),
    null
  )

  const rising = computeHorizonTrend([
    { horizon: 2, data: { prob_calibrated: 0.42 } },
    { horizon: 0, data: { prob_calibrated: 0.2 } },
    { horizon: 1, data: { prob_calibrated: 0.31 } },
  ])
  assert.equal(rising.direction, 'up')
  assert.equal(rising.deltaPp, 22)
  assert.deepEqual(
    rising.points.map((p) => p.horizon),
    [0, 1, 2]
  )

  const falling = computeHorizonTrend([
    { horizon: 0, data: { prob_calibrated: 0.55 } },
    { horizon: 2, data: { prob_calibrated: 0.4 } },
  ])
  assert.equal(falling.direction, 'down')
  assert.equal(falling.deltaPp, -15)

  const flat = computeHorizonTrend([
    { horizon: 0, data: { prob_calibrated: 0.25 } },
    { horizon: 1, data: { prob_calibrated: 0.26 } },
    { horizon: 2, data: { prob_calibrated: 0.26 } },
  ])
  assert.equal(flat.direction, 'flat')
  assert.equal(flat.deltaPp, 1)
})
