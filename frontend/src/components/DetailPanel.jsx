import {
  ArrowLeft,
  Calendar,
  CloudRain,
  Droplets,
  Flame,
  Gauge,
  MapPin,
  ShieldAlert,
  Sun,
  Thermometer,
  Wind,
  X,
} from 'lucide-react'
import {
  DEFAULT_DECISION_THRESHOLD,
  computeHorizonTrend,
  computeHotspotUnionArea,
  formatDateId,
  formatPercent,
  getRiskStyle,
  normalizeProvId,
} from '../utils/riskHelpers'

function MetricCard({ icon: Icon, label, value, sub, accent = 'text-slate-200' }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3">
      <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
        <Icon className="h-3.5 w-3.5 text-slate-400" />
        <span>{label}</span>
      </div>
      <div className={`mt-1 text-base font-bold ${accent}`}>{value}</div>
      {sub && <div className="mt-0.5 text-[10px] text-slate-500">{sub}</div>}
    </div>
  )
}

export default function DetailPanel({
  selectedProvince,
  selectedZone,
  predictions,
  activeHotspots,
  activeThreshold = DEFAULT_DECISION_THRESHOLD,
  horizon,
  onSelectHorizon,
  onSelectZone,
  onBackToProvince,
  onClose,
}) {
  if (!selectedProvince && !selectedZone) return null

  const isZoneView = Boolean(selectedZone)
  const prov = selectedProvince

  // Ambil prediksi 3 horizon (H+0, H+1, H+2) untuk zona aktif (atau zona puncak provinsi)
  const activeZoneObj = isZoneView ? selectedZone : prov?.peakZone || null
  const zoneHorizons = [0, 1, 2].map((h) => {
    const match = activeZoneObj
      ? predictions.find(
          (p) => p.zone_id === activeZoneObj.zone_id && Number(p.horizon) === h
        )
      : null
    return { horizon: h, data: match || null }
  })

  const currentPred =
    zoneHorizons.find((item) => item.horizon === Number(horizon))?.data || null

  const isUrban = !isZoneView && Boolean(prov?.is_urban_masked)
  const displayProb = isZoneView
    ? currentPred?.prob_calibrated ?? null
    : prov?.maxProb ?? null
  const riskStyle = getRiskStyle(displayProb, isUrban, activeThreshold)

  const zoneHotspots = isZoneView
    ? activeHotspots.filter((h) => Boolean(h.zone_id) && h.zone_id === selectedZone.zone_id)
    : activeHotspots.filter(
        (h) => normalizeProvId(h.province_id) === normalizeProvId(prov?.province_id)
      )

  const zoneUnionArea = isZoneView ? computeHotspotUnionArea(zoneHotspots) : null
  const displayHotspotCount = isZoneView ? zoneHotspots.length : prov?.hotspotCount ?? 0
  const displayUnionHa = isZoneView
    ? zoneUnionArea.areaHa
    : Number(prov?.unionAreaHa ?? 0)
  const displayUnionKm2 = isZoneView
    ? zoneUnionArea.areaKm2
    : Number(prov?.unionAreaKm2 ?? 0)

  return (
    <aside className="fixed bottom-0 left-0 right-0 top-auto z-[1150] flex max-h-[76vh] w-full flex-col overflow-hidden rounded-t-2xl border border-slate-700/80 bg-slate-950/95 shadow-2xl backdrop-blur-xl sm:bottom-3 sm:left-auto sm:right-3 sm:top-20 sm:max-h-none sm:w-[360px] sm:max-w-[calc(100vw-24px)] sm:rounded-2xl">
      {/* Indikator bottom-sheet khusus layar mobile */}
      <div className="flex justify-center pt-2 sm:hidden">
        <span className="h-1 w-10 rounded-full bg-slate-700" />
      </div>
      {/* Header */}
      <div className="flex items-start justify-between gap-2 border-b border-slate-800 px-4 py-3 sm:py-3.5">
        <div className="min-w-0">
          {isZoneView && prov && (
            <button
              type="button"
              onClick={onBackToProvince}
              className="mb-1 inline-flex items-center gap-1 text-xs font-medium text-orange-400 hover:text-orange-300"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Kembali ke {prov.name}
            </button>
          )}
          <h2 className="truncate text-lg font-bold text-white">
            {isZoneView ? `Kec. ${selectedZone.kecamatan_name}` : prov?.name || '—'}
          </h2>
          <p className="truncate text-xs text-slate-400">
            {isZoneView
              ? `${selectedZone.kabupaten_name}, ${selectedZone.province_name}`
              : `Kode Provinsi ${prov?.province_id || '—'} • ${prov?.zones?.length ?? 0} zona pantauan`}
          </p>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-white"
          aria-label="Tutup panel"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Konten Scrollable */}
      <div className="flex-1 space-y-4 overflow-y-auto p-4">
        {/* Kartu Status Risiko Utama */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/90 p-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">
              {isUrban
                ? 'Status Spatial Masking'
                : isZoneView
                  ? `Probabilitas Terkalibrasi (H+${horizon})`
                  : `Risiko Puncak Provinsi (H+${horizon})`}
            </span>
            <span
              className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${riskStyle.badgeBg}`}
            >
              {riskStyle.label}
            </span>
          </div>

          {isUrban ? (
            <div className="mt-3 flex items-start gap-2.5 rounded-lg border border-slate-700/70 bg-slate-800/70 p-3 text-xs leading-relaxed text-slate-300">
              <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-slate-400" />
              <span>
                <strong>DKI Jakarta dikecualikan dari pemodelan karhutla</strong> karena
                dominasi kawasan perkotaan padat tanpa tutupan hutan/gambut rawan api,
                untuk mencegah <em>false positive</em> akibat panas permukaan perkotaan.
              </span>
            </div>
          ) : (
            <>
              <div className="mt-2 flex items-baseline gap-2">
                <span className="text-3xl font-extrabold tracking-tight text-white">
                  {formatPercent(displayProb, 1)}
                </span>
                {currentPred?.forecast_date && (
                  <span className="text-xs text-slate-400">
                    • {formatDateId(currentPred.forecast_date)}
                  </span>
                )}
              </div>

              {!isZoneView && prov?.peakZone && (
                <div className="mt-2 text-xs text-slate-400">
                  Zona risiko tertinggi:{' '}
                  <button
                    type="button"
                    onClick={() => onSelectZone(prov.peakZone)}
                    className="font-semibold text-orange-400 underline decoration-orange-500/40 hover:text-orange-300"
                  >
                    Kec. {prov.peakZone.kecamatan_name}
                  </button>{' '}
                  (Rata-rata provinsi: {formatPercent(prov.avgProb, 1)})
                </div>
              )}

              {/* Bar Progres Probabilitas */}
              <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full rounded-full transition-all duration-500"
                  style={{
                    width: `${Math.min(100, Math.max(2, (displayProb ?? 0) * 100))}%`,
                    backgroundColor: riskStyle.fill,
                  }}
                />
              </div>
            </>
          )}
        </div>

        {/* Tren Prakiraan 3 Hari (H+0 s.d. H+2) */}
        {!isUrban && activeZoneObj && (() => {
          const trend = computeHorizonTrend(zoneHorizons)
          const trendBadgeClass =
            trend?.direction === 'up'
              ? 'border-red-500/40 bg-red-500/15 text-red-300'
              : trend?.direction === 'down'
                ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                : 'border-slate-700 bg-slate-800/80 text-slate-300'
          const trendText = trend
            ? trend.direction === 'up'
              ? `Naik +${trend.deltaPp} pp`
              : trend.direction === 'down'
                ? `Turun ${trend.deltaPp} pp`
                : 'Stabil'
            : null
          const toX = (h) => 12 + (h / 2) * 96
          const toY = (prob) => 22 - Math.min(1, Math.max(0, prob)) * 18
          const threshY = toY(activeThreshold)

          return (
            <div>
              <div className="mb-2 flex items-center justify-between gap-2">
                <div className="flex min-w-0 items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
                  <Calendar className="h-3.5 w-3.5 shrink-0" />
                  <span className="truncate">
                    Prakiraan 3 Hari {isZoneView ? '' : `(Kec. ${activeZoneObj.kecamatan_name})`}
                  </span>
                </div>
                {trendText && (
                  <span
                    className={`shrink-0 rounded-full border px-2 py-0.5 text-[10px] font-semibold ${trendBadgeClass}`}
                    title={`Perubahan probabilitas H+${trend.first.horizon} ke H+${trend.last.horizon}`}
                  >
                    {trendText}
                  </span>
                )}
              </div>

              {trend && (
                <div className="mb-2 rounded-xl border border-slate-800/90 bg-slate-900/60 px-2.5 py-1.5">
                  <svg viewBox="0 0 120 26" className="h-7 w-full" aria-hidden="true">
                    <line
                      x1="6"
                      y1={threshY}
                      x2="114"
                      y2={threshY}
                      stroke="#475569"
                      strokeWidth="0.8"
                      strokeDasharray="2.5 2.5"
                    />
                    <polyline
                      fill="none"
                      stroke="#f97316"
                      strokeWidth="1.8"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      points={trend.points.map((p) => `${toX(p.horizon)},${toY(p.prob)}`).join(' ')}
                    />
                    {trend.points.map((p) => {
                      const ptStyle = getRiskStyle(p.prob, false, activeThreshold)
                      return (
                        <circle
                          key={p.horizon}
                          cx={toX(p.horizon)}
                          cy={toY(p.prob)}
                          r={Number(horizon) === p.horizon ? 3.2 : 2.3}
                          fill={ptStyle.fill}
                          stroke="#0f172a"
                          strokeWidth="1"
                        />
                      )
                    })}
                  </svg>
                </div>
              )}

              <div className="grid grid-cols-3 gap-2">
                {zoneHorizons.map(({ horizon: h, data }) => {
                  const st = getRiskStyle(data?.prob_calibrated ?? null, false, activeThreshold)
                  const isSelected = Number(horizon) === h
                  return (
                    <button
                      key={h}
                      type="button"
                      onClick={() => onSelectHorizon(h)}
                      className={`rounded-xl border p-2.5 text-left transition ${
                        isSelected
                          ? 'border-orange-500 bg-orange-500/10'
                          : 'border-slate-800 bg-slate-900/70 hover:border-slate-700'
                      }`}
                    >
                      <div className="text-[11px] font-medium text-slate-400">
                        {h === 0 ? 'Hari Ini' : h === 1 ? 'Besok' : 'Lusa'} (H+{h})
                      </div>
                      <div className="mt-1 text-base font-bold text-white">
                        {data ? formatPercent(data.prob_calibrated, 0) : '—'}
                      </div>
                      <div className="mt-1 flex items-center gap-1.5">
                        <span className={`h-2 w-2 rounded-full ${st.dot}`} />
                        <span className="truncate text-[10px] text-slate-300">
                          {data ? st.label : 'Belum ada'}
                        </span>
                      </div>
                    </button>
                  )
                })}
              </div>
            </div>
          )
        })()}

        {/* Parameter Cuaca & Memori Kekeringan BMKG */}
        {!isUrban && currentPred && (
          <div>
            <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
              Parameter Cuaca &amp; Kekeringan (BMKG)
            </div>
            <div className="grid grid-cols-2 gap-2">
              <MetricCard
                icon={Thermometer}
                label="Suhu Maksimum"
                value={`${Number(currentPred.temp_max_c).toFixed(1)} °C`}
                accent="text-orange-300"
              />
              <MetricCard
                icon={Droplets}
                label="Kelembapan Min"
                value={`${Number(currentPred.humidity_min_pct).toFixed(0)} %`}
                accent="text-sky-300"
              />
              <MetricCard
                icon={Wind}
                label="Angin 2m (FAO-56)"
                value={`${Number(currentPred.wind_speed_max_ms).toFixed(1)} m/s`}
                sub={`${(Number(currentPred.wind_speed_max_ms) * 3.6).toFixed(1)} km/jam`}
              />
              <MetricCard
                icon={Gauge}
                label="VPD (Kekeringan)"
                value={`${Number(currentPred.vpd_kpa).toFixed(2)} kPa`}
                sub={
                  currentPred.vpd_7d_mean !== null && currentPred.vpd_7d_mean !== undefined
                    ? `Rata-rata 7h: ${Number(currentPred.vpd_7d_mean).toFixed(2)} kPa`
                    : 'Vapor Pressure Deficit'
                }
              />
              <MetricCard
                icon={CloudRain}
                label="Curah Hujan & Gambut"
                value={`${Number(currentPred.rain_mm).toFixed(1)} mm`}
                sub={
                  currentPred.rain_30d_mm !== null && currentPred.rain_30d_mm !== undefined
                    ? `7h: ${Number(currentPred.rain_7d_mm).toFixed(0)} mm • 30h: ${Number(currentPred.rain_30d_mm).toFixed(0)} mm`
                    : `7 hari: ${Number(currentPred.rain_7d_mm).toFixed(1)} mm`
                }
              />
              <MetricCard
                icon={Sun}
                label="Rentetan Hari Kering"
                value={`${currentPred.dry_streak_days} hari`}
                sub="Berturut-turut < 1 mm"
                accent={currentPred.dry_streak_days >= 5 ? 'text-amber-300' : 'text-slate-200'}
              />
            </div>
          </div>
        )}

        {/* Ringkasan Titik Panas Aktif 24 Jam (NASA FIRMS) */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
              <Flame className="h-4 w-4 text-red-400" />
              <span>Titik Panas Aktif 24 Jam (NASA FIRMS)</span>
            </div>
          </div>

          {displayHotspotCount === 0 ? (
            <p className="mt-2 text-xs text-slate-400">
              0 titik panas aktif (confidence nominal/high) terdeteksi dalam 24 jam terakhir.
            </p>
          ) : (
            <div className="mt-2.5 grid grid-cols-2 gap-2">
              <div className="rounded-lg border border-red-500/20 bg-red-950/40 p-2.5">
                <div className="text-[11px] text-red-300/80">Jumlah Piksel VIIRS</div>
                <div className="mt-0.5 text-lg font-bold text-red-300">
                  {displayHotspotCount} titik
                </div>
              </div>
              <div className="rounded-lg border border-orange-500/20 bg-orange-950/40 p-2.5">
                <div className="text-[11px] text-orange-300/80">Luas Unik (Union)</div>
                <div className="mt-0.5 text-lg font-bold text-orange-300">
                  {displayUnionHa.toFixed(1)} ha
                </div>
                <div className="text-[10px] text-slate-400">
                  ({displayUnionKm2.toFixed(2)} km²{isZoneView ? ' • zona' : ''})
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Daftar Kecamatan Pantauan (Khusus tampilan Provinsi) */}
        {!isZoneView && !isUrban && prov && prov.zones.length > 0 && (
          <div>
            <div className="mb-2 flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Kecamatan Pantauan ({prov.zones.length})
              </span>
              <span className="text-[11px] text-slate-500">Klik untuk zoom-in</span>
            </div>
            <div className="space-y-1.5">
              {prov.zones.map((z) => {
                const prob = z.prediction?.prob_calibrated ?? null
                const st = getRiskStyle(prob, false, activeThreshold)
                return (
                  <button
                    key={z.zone_id}
                    type="button"
                    onClick={() => onSelectZone(z)}
                    className="flex w-full items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900/70 px-3 py-2.5 text-left transition hover:border-orange-500/50 hover:bg-slate-800/90"
                  >
                    <div className="flex min-w-0 items-center gap-2">
                      <MapPin className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                      <div className="min-w-0">
                        <div className="truncate text-sm font-medium text-slate-100">
                          Kec. {z.kecamatan_name}
                        </div>
                        <div className="truncate text-[11px] text-slate-400">
                          {z.kabupaten_name} • {Number(z.area_km2).toFixed(0)} km²
                        </div>
                      </div>
                    </div>
                    <span
                      className={`shrink-0 rounded-full border px-2 py-0.5 text-xs font-semibold ${st.badgeBg}`}
                    >
                      {formatPercent(prob, 1)}
                    </span>
                  </button>
                )
              })}
            </div>
          </div>
        )}

        {/* Metadata Spasial Kecamatan (Khusus tampilan Kecamatan) */}
        {isZoneView && (
          <div className="space-y-1 rounded-xl border border-slate-800 bg-slate-900/60 p-3 text-xs text-slate-400">
            <div className="flex justify-between">
              <span>Kode Wilayah BMKG (adm4)</span>
              <span className="font-mono text-slate-200">{selectedZone.adm4_code}</span>
            </div>
            <div className="flex justify-between">
              <span>Luas Kecamatan</span>
              <span className="text-slate-200">
                {Number(selectedZone.area_km2).toFixed(1)} km²
              </span>
            </div>
            <div className="flex justify-between">
              <span>Riwayat Api (2013–2022)</span>
              <span className="text-slate-200">
                {Number(selectedZone.fire_count_13_22).toLocaleString('id-ID')} hotspot
              </span>
            </div>
            <div className="flex justify-between">
              <span>Koordinat Pusat</span>
              <span className="font-mono text-slate-200">
                {Number(selectedZone.lat).toFixed(3)}, {Number(selectedZone.lon).toFixed(3)}
              </span>
            </div>
          </div>
        )}
      </div>
    </aside>
  )
}