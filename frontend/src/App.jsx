import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle,
  BarChart3,
  Clock,
  Flame,
  Layers,
  ListOrdered,
  Loader2,
  Map as MapIcon,
  RefreshCw,
  Satellite,
  X,
} from 'lucide-react'
import { isSupabaseConfigured, supabase } from './lib/supabase'
import MapView from './components/MapView'
import SearchBar from './components/SearchBar'
import DetailPanel from './components/DetailPanel'
import {
  DEFAULT_DECISION_THRESHOLD,
  RISK_FILTER_OPTIONS,
  buildProvinceSummaries,
  buildViewSearch,
  formatDateTimeWib,
  formatPercent,
  getRiskStyle,
  getRiskThresholds,
  matchesRiskFilter,
  normalizeProvId,
  parseViewParams,
} from './utils/riskHelpers'

const ModelEvalModal = lazy(() => import('./components/ModelEvalModal'))
const STALE_DATA_THRESHOLD_MS = 24 * 60 * 60 * 1000

export default function App() {
  const [loading, setLoading] = useState(true)
  const [errorMsg, setErrorMsg] = useState('')
  const [isDataStale, setIsDataStale] = useState(false)

  const [provinces, setProvinces] = useState([])
  const [zones, setZones] = useState([])
  const [predictions, setPredictions] = useState([])
  const [activeHotspots, setActiveHotspots] = useState([])
  const [hotspotAreas, setHotspotAreas] = useState([])
  const [evaluations, setEvaluations] = useState([])
  const [liveMetrics, setLiveMetrics] = useState(null)
  const [provincesGeo, setProvincesGeo] = useState(null)
  const [zonesGeo, setZonesGeo] = useState(null)
  const zonesGeoLoadingRef = useRef(false)
  const urlHydratedRef = useRef(false)

  const [horizon, setHorizon] = useState(() => parseViewParams(window.location.search).h)
  const [riskFilter, setRiskFilter] = useState('all')
  const [showHeatmap, setShowHeatmap] = useState(true)
  const [showHotspots, setShowHotspots] = useState(true)
  const [basemap, setBasemap] = useState('dark')

  const [selectedProvinceId, setSelectedProvinceId] = useState(null)
  const [selectedZone, setSelectedZone] = useState(null)
  const [flyTarget, setFlyTarget] = useState(null)
  const [evalModalOpen, setEvalModalOpen] = useState(false)
  const [mobileInfoOpen, setMobileInfoOpen] = useState(false)

  // Lazy-load poligon kecamatan (637 KB) hanya saat dibutuhkan (zoom >= 7 atau pilih kecamatan)
  const ensureZonesGeoLoaded = useCallback(async () => {
    if (zonesGeoLoadingRef.current) return
    zonesGeoLoadingRef.current = true
    try {
      const resp = await fetch('/data/monitoring_zones.geojson')
      if (!resp.ok) {
        throw new Error(`Gagal memuat poligon kecamatan (HTTP ${resp.status}).`)
      }
      const geo = await resp.json()
      setZonesGeo(geo)
    } catch (err) {
      zonesGeoLoadingRef.current = false
      console.warn('Lazy-load monitoring_zones.geojson gagal:', err)
    }
  }, [])

  const loadAllData = useCallback(async ({ resetStatus = true } = {}) => {
    if (resetStatus) {
      setLoading(true)
      setErrorMsg('')
    }
    try {
      if (!isSupabaseConfigured || !supabase) {
        throw new Error(
          'Konfigurasi Supabase belum lengkap. Pastikan VITE_SUPABASE_URL dan VITE_SUPABASE_ANON_KEY telah diisi di frontend/.env.'
        )
      }

      const [
        provRes,
        zoneRes,
        predRes,
        hsRes,
        hsAreaRes,
        evalRes,
        liveMetricRes,
        provGeoResp,
      ] = await Promise.all([
        supabase.from('provinces').select('*').order('name'),
        supabase.from('monitoring_zones').select('*'),
        supabase
          .from('daily_predictions')
          .select('*')
          .order('forecast_date', { ascending: false })
          .order('updated_at', { ascending: false })
          .limit(1000),
        supabase
          .from('active_hotspots')
          .select('*')
          .order('acq_datetime', { ascending: false })
          .limit(3000),
        supabase.from('active_hotspot_areas').select('*'),
        supabase.from('model_evaluations').select('*').order('id'),
        supabase.from('live_verification_metrics').select('*').eq('window_days', 30).maybeSingle(),
        fetch('/data/provinces_38.geojson'),
      ])

      const firstErr =
        provRes.error ||
        zoneRes.error ||
        predRes.error ||
        hsRes.error ||
        hsAreaRes.error ||
        evalRes.error
      if (firstErr) {
        throw new Error(firstErr.message)
      }

      if (!provGeoResp.ok) {
        throw new Error(
          `Gagal memuat aset peta GeoJSON provinsi (status ${provGeoResp.status}).`
        )
      }

      const provGeoJson = await provGeoResp.json()

      // Ambil baris tanggal terbaru per (zone_id, horizon) agar aman lintas WIB/WITA/WIT
      const latestPredMap = new Map()
      for (const row of predRes.data || []) {
        const key = `${row.zone_id}_${row.horizon}`
        if (!latestPredMap.has(key)) {
          latestPredMap.set(key, row)
        }
      }

      const latestPreds = Array.from(latestPredMap.values())
      const newestUpdatedAt = latestPreds.reduce(
        (max, p) => (p.updated_at && p.updated_at > max ? p.updated_at : max),
        ''
      )
      const newestMs = newestUpdatedAt ? new Date(newestUpdatedAt).getTime() : NaN
      const stale = !Number.isNaN(newestMs) && Date.now() - newestMs > STALE_DATA_THRESHOLD_MS

      const loadedProvs = provRes.data || []
      const loadedZones = zoneRes.data || []

      setProvinces(loadedProvs)
      setZones(loadedZones)
      setPredictions(latestPreds)
      setActiveHotspots(hsRes.data || [])
      setHotspotAreas(hsAreaRes.data || [])
      setEvaluations(evalRes.data || [])
      setLiveMetrics(liveMetricRes.error ? null : liveMetricRes.data || null)
      setProvincesGeo(provGeoJson)
      setIsDataStale(stale)

      // Terapkan deep-link URL (?prov=...&zone=...&h=...) sekali setelah master wilayah siap
      if (!urlHydratedRef.current) {
        urlHydratedRef.current = true
        const { prov: urlProv, zone: urlZone } = parseViewParams(window.location.search)
        const matchedZone = urlZone ? loadedZones.find((z) => z.zone_id === urlZone) : null
        if (matchedZone) {
          ensureZonesGeoLoaded()
          setSelectedProvinceId(normalizeProvId(matchedZone.province_id))
          setSelectedZone(matchedZone)
          setFlyTarget({
            lat: Number(matchedZone.lat),
            lon: Number(matchedZone.lon),
            zoom: 10,
            ts: Date.now(),
          })
        } else if (urlProv) {
          const matchedProv = loadedProvs.find(
            (p) => normalizeProvId(p.province_id) === urlProv
          )
          if (matchedProv) {
            setSelectedProvinceId(urlProv)
            if (matchedProv.centroid_lat && matchedProv.centroid_lon) {
              setFlyTarget({
                lat: Number(matchedProv.centroid_lat),
                lon: Number(matchedProv.centroid_lon),
                zoom: 7,
                ts: Date.now(),
              })
            }
          }
        }
      }
    } catch (err) {
      setErrorMsg(
        err?.message ||
        'Gagal memuat data dari Supabase. Periksa VITE_SUPABASE_URL & VITE_SUPABASE_ANON_KEY di frontend/.env.'
      )
    } finally {
      setLoading(false)
    }
  }, [ensureZonesGeoLoaded])

  useEffect(() => {
    const timer = window.setTimeout(() => {
      loadAllData({ resetStatus: false })
    }, 0)
    return () => window.clearTimeout(timer)
  }, [loadAllData])

  useEffect(() => {
    if (loading) return
    const nextSearch = buildViewSearch({
      prov: selectedProvinceId,
      zone: selectedZone?.zone_id || null,
      h: horizon,
    })
    if (window.location.search !== nextSearch) {
      window.history.replaceState(
        null,
        '',
        `${window.location.pathname}${nextSearch}${window.location.hash}`
      )
    }
  }, [loading, selectedProvinceId, selectedZone, horizon])

  const winnerModel = useMemo(
    () => evaluations.find((m) => m.is_active) || evaluations[0] || null,
    [evaluations]
  )

  const activeThreshold = useMemo(
    () => Number(winnerModel?.decision_threshold ?? DEFAULT_DECISION_THRESHOLD),
    [winnerModel]
  )

  const riskThresholds = useMemo(
    () => getRiskThresholds(activeThreshold),
    [activeThreshold]
  )

  const provinceSummaries = useMemo(
    () =>
      buildProvinceSummaries(
        provinces,
        zones,
        predictions,
        hotspotAreas,
        horizon,
        activeThreshold
      ),
    [provinces, zones, predictions, hotspotAreas, horizon, activeThreshold]
  )

  const topRiskProvinces = useMemo(() => {
    return Array.from(provinceSummaries.values())
      .filter(
        (p) =>
          !p.is_urban_masked &&
          p.maxProb !== null &&
          matchesRiskFilter(p.maxProb, riskFilter, false, activeThreshold)
      )
      .sort((a, b) => b.maxProb - a.maxProb)
      .slice(0, 5)
  }, [provinceSummaries, riskFilter, activeThreshold])

  const lastUpdated = useMemo(() => {
    if (predictions.length === 0) return null
    const latest = predictions.reduce(
      (max, p) => (p.updated_at && p.updated_at > max ? p.updated_at : max),
      ''
    )
    return latest || null
  }, [predictions])

  const handleSelectProvince = useCallback(
    (pid) => {
      const cleanId = normalizeProvId(pid)
      setSelectedProvinceId(cleanId)
      setSelectedZone(null)
      setMobileInfoOpen(false)
      const prov = provinceSummaries.get(cleanId)
      if (prov?.centroid_lat && prov?.centroid_lon) {
        setFlyTarget({
          lat: Number(prov.centroid_lat),
          lon: Number(prov.centroid_lon),
          zoom: 7,
          ts: Date.now(),
        })
      }
    },
    [provinceSummaries]
  )

  const handleSelectZone = useCallback(
    (zoneObj) => {
      if (!zoneObj) return
      ensureZonesGeoLoaded()
      setSelectedProvinceId(normalizeProvId(zoneObj.province_id))
      setSelectedZone(zoneObj)
      setMobileInfoOpen(false)
      setFlyTarget({
        lat: Number(zoneObj.lat),
        lon: Number(zoneObj.lon),
        zoom: 10,
        ts: Date.now(),
      })
    },
    [ensureZonesGeoLoaded]
  )

  const selectedProvince = selectedProvinceId
    ? provinceSummaries.get(selectedProvinceId) || null
    : null

  const pctSedang = Math.round(riskThresholds.sedang * 100)
  const pctTinggi = Math.round(riskThresholds.tinggi * 100)
  const pctEkstrem = Math.round(riskThresholds.ekstrem * 100)

  if (loading) {
    return (
      <div className="flex h-screen w-screen flex-col items-center justify-center gap-3 bg-slate-950 text-slate-200">
        <Loader2 className="h-9 w-9 animate-spin text-orange-500" />
        <p className="text-sm font-medium">
          Memuat peta 38 provinsi &amp; prediksi BMKG dari Supabase...
        </p>
      </div>
    )
  }

  if (errorMsg) {
    return (
      <div className="flex h-screen w-screen items-center justify-center bg-slate-950 p-6">
        <div className="max-w-md rounded-2xl border border-red-500/40 bg-slate-900 p-6 text-center shadow-2xl">
          <AlertTriangle className="mx-auto h-10 w-10 text-red-400" />
          <h1 className="mt-3 text-lg font-bold text-white">Koneksi Data Gagal</h1>
          <p className="mt-2 text-xs leading-relaxed text-slate-300">{errorMsg}</p>
          <button
            type="button"
            onClick={() => loadAllData()}
            className="mt-4 inline-flex items-center gap-2 rounded-xl bg-orange-500 px-4 py-2 text-xs font-semibold text-white hover:bg-orange-600"
          >
            <RefreshCw className="h-3.5 w-3.5" /> Coba Lagi
          </button>
        </div>
      </div>
    )
  }

  return (
    <div className="relative h-screen w-screen overflow-hidden bg-slate-950">
      {/* Peta Layar Penuh */}
      <MapView
        provincesGeo={provincesGeo}
        zonesGeo={zonesGeo}
        provinceSummaries={provinceSummaries}
        zones={zones}
        predictions={predictions}
        activeHotspots={activeHotspots}
        activeThreshold={activeThreshold}
        horizon={horizon}
        riskFilter={riskFilter}
        showHeatmap={showHeatmap}
        showHotspots={showHotspots}
        basemap={basemap}
        selectedProvinceId={selectedProvinceId}
        selectedZone={selectedZone}
        flyTarget={flyTarget}
        onSelectProvince={handleSelectProvince}
        onSelectZone={handleSelectZone}
        onNeedZonesGeo={ensureZonesGeoLoaded}
      />

      {/* Top Floating Navbar / HUD */}
      <header className="pointer-events-none fixed left-3 right-3 top-3 z-[1200] flex flex-wrap items-center justify-between gap-2.5">
        {/* Brand & Search */}
        <div className="pointer-events-auto flex flex-1 flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-2.5 rounded-xl border border-slate-700/80 bg-slate-900/90 px-3.5 py-2 shadow-lg backdrop-blur-md">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-orange-500 to-red-600 text-white shadow">
              <Flame className="h-4 w-4" />
            </div>
            <div className="leading-tight">
              <div className="text-sm font-extrabold tracking-tight text-white">HotspotRiskID</div>
              <div className="text-[10px] text-slate-400">
                38 Provinsi • BMKG + NASA FIRMS
              </div>
            </div>
          </div>

          <SearchBar
            provinceSummaries={provinceSummaries}
            zones={zones}
            predictions={predictions}
            horizon={horizon}
            activeThreshold={activeThreshold}
            onSelectProvince={handleSelectProvince}
            onSelectZone={handleSelectZone}
          />
        </div>

        {/* Kontrol Horizon, Layer & Evaluasi ML */}
        <div className="pointer-events-auto flex flex-wrap items-center gap-2">
          {/* Pemilih Horizon H+0 / H+1 / H+2 */}
          <div className="flex items-center rounded-xl border border-slate-700/80 bg-slate-900/90 p-1 shadow-lg backdrop-blur-md">
            {[
              { val: 0, label: 'H+0 Hari Ini' },
              { val: 1, label: 'H+1 Besok' },
              { val: 2, label: 'H+2 Lusa' },
            ].map((item) => (
              <button
                key={item.val}
                type="button"
                onClick={() => setHorizon(item.val)}
                className={`rounded-lg px-2.5 py-1.5 text-xs font-semibold transition ${horizon === item.val
                    ? 'bg-orange-500 text-white shadow'
                    : 'text-slate-300 hover:bg-slate-800 hover:text-white'
                  }`}
              >
                {item.label}
              </button>
            ))}
          </div>

          {/* Toggle Layer */}
          <div className="flex items-center gap-1 rounded-xl border border-slate-700/80 bg-slate-900/90 p-1 shadow-lg backdrop-blur-md">
            <button
              type="button"
              onClick={() => setShowHeatmap((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${showHeatmap
                  ? 'bg-amber-500/20 text-amber-300'
                  : 'text-slate-400 hover:text-slate-200'
                }`}
              title="Tampilkan/Sembunyikan Heatmap"
            >
              <Layers className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Heatmap</span>
            </button>
            <button
              type="button"
              onClick={() => setShowHotspots((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${showHotspots
                  ? 'bg-red-500/20 text-red-300'
                  : 'text-slate-400 hover:text-slate-200'
                }`}
              title="Tampilkan/Sembunyikan Titik Panas 24 Jam FIRMS"
            >
              <Flame className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">FIRMS ({activeHotspots.length})</span>
            </button>
            <button
              type="button"
              onClick={() => setBasemap((b) => (b === 'dark' ? 'satellite' : 'dark'))}
              className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium text-slate-300 transition hover:bg-slate-800 hover:text-white"
              title="Ganti Peta Dasar (Gelap / Satelit)"
            >
              {basemap === 'dark' ? (
                <>
                  <Satellite className="h-3.5 w-3.5" />
                  <span className="hidden sm:inline">Satelit</span>
                </>
              ) : (
                <>
                  <MapIcon className="h-3.5 w-3.5" />
                  <span className="hidden sm:inline">Gelap</span>
                </>
              )}
            </button>
          </div>

          {/* Tombol Evaluasi ML (FR-07) */}
          <button
            type="button"
            onClick={() => setEvalModalOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-500/50 bg-emerald-950/85 px-3 py-2 text-xs font-semibold text-emerald-300 shadow-lg backdrop-blur-md transition hover:bg-emerald-900/90"
          >
            <BarChart3 className="h-4 w-4" />
            <span>
              Evaluasi ML {winnerModel ? `(${formatPercent(winnerModel.accuracy, 1)})` : ''}
            </span>
          </button>
        </div>
      </header>

      {/* Banner Peringatan Data Basi (> 24 jam) */}
      {isDataStale && (
        <div className="fixed left-1/2 top-20 z-[1180] flex -translate-x-1/2 items-center gap-2 rounded-xl border border-amber-500/50 bg-amber-950/90 px-3.5 py-2 text-xs text-amber-200 shadow-xl backdrop-blur-md">
          <Clock className="h-4 w-4 shrink-0 text-amber-400" />
          <span>
            Data prediksi terakhir diperbarui{' '}
            <strong>{formatDateTimeWib(lastUpdated)}</strong> (&gt;24 jam lalu).
          </span>
        </div>
      )}

      {/* Panel Kiri (Desktop): Peringkat 5 Provinsi Risiko Tertinggi */}
      <aside className="fixed left-3 top-20 z-[1050] hidden w-64 rounded-2xl border border-slate-700/80 bg-slate-900/90 p-3.5 shadow-xl backdrop-blur-md lg:block">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">
            Top 5 Risiko (H+{horizon})
          </h3>
          <span className="text-[10px] text-slate-400">37 Prov. Aktif</span>
        </div>

        <div className="mt-2 grid grid-cols-4 gap-1 rounded-lg border border-slate-800 bg-slate-950/70 p-0.5">
          {RISK_FILTER_OPTIONS.map((opt) => (
            <button
              key={opt.key}
              type="button"
              aria-pressed={riskFilter === opt.key}
              onClick={() => setRiskFilter(opt.key)}
              className={`rounded-md py-1 text-[10px] font-semibold transition ${
                riskFilter === opt.key
                  ? 'bg-orange-500 text-white shadow-sm'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <div className="mt-2.5 space-y-1.5">
          {topRiskProvinces.length === 0 ? (
            <div className="py-3 text-center text-xs text-slate-400">
              {riskFilter === 'all'
                ? `Belum ada data untuk H+${horizon}.`
                : 'Tidak ada provinsi pada kategori ini.'}
            </div>
          ) : (
            topRiskProvinces.map((p, idx) => {
              const st = getRiskStyle(p.maxProb, false, activeThreshold)
              return (
                <button
                  key={p.province_id}
                  type="button"
                  onClick={() => handleSelectProvince(p.province_id)}
                  className={`flex w-full items-center justify-between gap-2 rounded-xl border px-2.5 py-2 text-left transition ${selectedProvinceId === p.province_id
                      ? 'border-orange-500/70 bg-orange-500/15'
                      : 'border-slate-800 bg-slate-950/60 hover:border-slate-700'
                    }`}
                >
                  <div className="flex min-w-0 items-center gap-2">
                    <span className="text-[11px] font-bold text-slate-500">
                      #{idx + 1}
                    </span>
                    <span className="truncate text-xs font-medium text-slate-100">
                      {p.name}
                    </span>
                  </div>
                  <span
                    className={`shrink-0 rounded-full border px-2 py-0.5 text-[11px] font-bold ${st.badgeBg}`}
                  >
                    {formatPercent(p.maxProb, 0)}
                  </span>
                </button>
              )
            })
          )}
        </div>

        <div className="mt-3 border-t border-slate-800 pt-2.5 text-[10px] text-slate-400">
          Pembaruan BMKG terakhir:
          <div className="mt-0.5 font-medium text-slate-300">
            {formatDateTimeWib(lastUpdated)}
          </div>
        </div>
      </aside>

      {/* Tombol Akses Top 5 Risiko & Legenda Khusus Layar Mobile/Tablet (< lg) */}
      {!selectedProvince && !selectedZone && (
        <button
          type="button"
          onClick={() => setMobileInfoOpen((v) => !v)}
          className="fixed bottom-4 right-3 z-[1080] inline-flex items-center gap-2 rounded-xl border border-slate-700/80 bg-slate-900/95 px-3.5 py-2.5 text-xs font-semibold text-slate-100 shadow-xl backdrop-blur-md transition hover:border-orange-500/60 lg:hidden"
        >
          <ListOrdered className="h-4 w-4 text-orange-400" />
          <span>Top 5 &amp; Filter</span>
          {riskFilter !== 'all' && (
            <span className="h-2 w-2 rounded-full bg-orange-400" aria-hidden="true" />
          )}
        </button>
      )}

      {/* Drawer Mobile/Tablet untuk Top 5 Risiko, Filter, Waktu Update & Legenda */}
      {mobileInfoOpen && (
        <div className="fixed inset-x-3 bottom-16 z-[1160] max-h-[70vh] overflow-y-auto rounded-2xl border border-slate-700/80 bg-slate-900/95 p-4 shadow-2xl backdrop-blur-xl lg:hidden">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-200">
              Top 5 Risiko (H+{horizon}) &amp; Legenda
            </h3>
            <button
              type="button"
              onClick={() => setMobileInfoOpen(false)}
              aria-label="Tutup panel ringkasan"
              className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          <div className="mt-2.5 grid grid-cols-4 gap-1 rounded-lg border border-slate-800 bg-slate-950/70 p-0.5">
            {RISK_FILTER_OPTIONS.map((opt) => (
              <button
                key={opt.key}
                type="button"
                aria-pressed={riskFilter === opt.key}
                onClick={() => setRiskFilter(opt.key)}
                className={`rounded-md py-1.5 text-[11px] font-semibold transition ${
                  riskFilter === opt.key
                    ? 'bg-orange-500 text-white shadow-sm'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <div className="mt-2.5 space-y-1.5">
            {topRiskProvinces.length === 0 ? (
              <div className="py-2 text-center text-xs text-slate-400">
                {riskFilter === 'all'
                  ? `Belum ada data untuk H+${horizon}.`
                  : 'Tidak ada provinsi pada kategori ini.'}
              </div>
            ) : (
              topRiskProvinces.map((p, idx) => {
                const st = getRiskStyle(p.maxProb, false, activeThreshold)
                return (
                  <button
                    key={p.province_id}
                    type="button"
                    onClick={() => handleSelectProvince(p.province_id)}
                    className="flex w-full items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 px-3 py-2 text-left transition hover:border-slate-700"
                  >
                    <div className="flex min-w-0 items-center gap-2">
                      <span className="text-[11px] font-bold text-slate-500">#{idx + 1}</span>
                      <span className="truncate text-xs font-medium text-slate-100">{p.name}</span>
                    </div>
                    <span
                      className={`shrink-0 rounded-full border px-2 py-0.5 text-[11px] font-bold ${st.badgeBg}`}
                    >
                      {formatPercent(p.maxProb, 0)}
                    </span>
                  </button>
                )
              })
            )}
          </div>

          <div className="mt-3 grid grid-cols-2 gap-1.5 border-t border-slate-800 pt-3 text-[11px] text-slate-300">
            <span className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-emerald-500" /> Rendah (&lt;{pctSedang}%)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-yellow-400" /> Sedang ({pctSedang}–{pctTinggi - 1}%)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-orange-500" /> Tinggi ({pctTinggi}–{pctEkstrem - 1}%)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-red-600" /> Ekstrem (≥{pctEkstrem}%)
            </span>
          </div>

          <div className="mt-3 border-t border-slate-800 pt-2.5 text-[11px] text-slate-400">
            Pembaruan BMKG terakhir:{' '}
            <strong className="text-slate-200">{formatDateTimeWib(lastUpdated)}</strong>
          </div>
        </div>
      )}

      {/* Legenda Risiko Dinamis (Kiri Bawah di samping kontrol Zoom — Desktop/Tablet) */}
      <div className="fixed bottom-3 left-14 z-[1050] hidden items-center gap-3 rounded-xl border border-slate-700/80 bg-slate-900/90 px-3.5 py-2 text-[11px] text-slate-200 shadow-lg backdrop-blur-md md:flex">
        <span className="font-semibold text-slate-400">Risiko:</span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-emerald-500" /> Rendah (&lt;{pctSedang}%)
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-yellow-400" /> Sedang ({pctSedang}–{pctTinggi - 1}%)
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-orange-500" /> Tinggi ({pctTinggi}–{pctEkstrem - 1}%)
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-red-600" /> Ekstrem (≥{pctEkstrem}%)
        </span>
        <span className="flex items-center gap-1.5 border-l border-slate-700 pl-3 text-slate-400">
          <span className="h-2.5 w-2.5 rounded-full bg-slate-500" /> Urban Mask
        </span>
      </div>

      {/* Panel Detail Provinsi / Kecamatan */}
      <DetailPanel
        selectedProvince={selectedProvince}
        selectedZone={selectedZone}
        predictions={predictions}
        activeHotspots={activeHotspots}
        activeThreshold={activeThreshold}
        horizon={horizon}
        onSelectHorizon={setHorizon}
        onSelectZone={handleSelectZone}
        onBackToProvince={() => setSelectedZone(null)}
        onClose={() => {
          setSelectedProvinceId(null)
          setSelectedZone(null)
        }}
      />

      {/* Modal Evaluasi Model ML (FR-07, lazy-loaded saat dibuka) */}
      {evalModalOpen && (
        <Suspense fallback={null}>
          <ModelEvalModal
            open={evalModalOpen}
            onClose={() => setEvalModalOpen(false)}
            evaluations={evaluations}
            liveMetrics={liveMetrics}
          />
        </Suspense>
      )}
    </div>
  )
}