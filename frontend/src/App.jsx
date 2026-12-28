import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  AlertTriangle,
  BarChart3,
  Flame,
  Layers,
  Loader2,
  Map as MapIcon,
  RefreshCw,
  Satellite,
} from 'lucide-react'
import { isSupabaseConfigured, supabase } from './lib/supabase'
import MapView from './components/MapView'
import SearchBar from './components/SearchBar'
import DetailPanel from './components/DetailPanel'
import ModelEvalModal from './components/ModelEvalModal'
import {
  buildProvinceSummaries,
  formatDateTimeWib,
  formatPercent,
  getRiskStyle,
  getRiskThresholds,
  normalizeProvId,
} from './utils/riskHelpers'

export default function App() {
  const [loading, setLoading] = useState(true)
  const [errorMsg, setErrorMsg] = useState('')

  const [provinces, setProvinces] = useState([])
  const [zones, setZones] = useState([])
  const [predictions, setPredictions] = useState([])
  const [activeHotspots, setActiveHotspots] = useState([])
  const [hotspotAreas, setHotspotAreas] = useState([])
  const [evaluations, setEvaluations] = useState([])
  const [provincesGeo, setProvincesGeo] = useState(null)
  const [zonesGeo, setZonesGeo] = useState(null)

  const [horizon, setHorizon] = useState(0)
  const [showHeatmap, setShowHeatmap] = useState(true)
  const [showHotspots, setShowHotspots] = useState(true)
  const [basemap, setBasemap] = useState('dark')

  const [selectedProvinceId, setSelectedProvinceId] = useState(null)
  const [selectedZone, setSelectedZone] = useState(null)
  const [flyTarget, setFlyTarget] = useState(null)
  const [evalModalOpen, setEvalModalOpen] = useState(false)

  const loadAllData = useCallback(async () => {
    setLoading(true)
    setErrorMsg('')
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
        provGeoResp,
        zoneGeoResp,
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
        fetch('/data/provinces_38.geojson'),
        fetch('/data/monitoring_zones.geojson'),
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

      if (!provGeoResp.ok || !zoneGeoResp.ok) {
        throw new Error(
          `Gagal memuat aset peta GeoJSON (status ${provGeoResp.status} / ${zoneGeoResp.status}).`
        )
      }

      const [provGeoJson, zoneGeoJson] = await Promise.all([
        provGeoResp.json(),
        zoneGeoResp.json(),
      ])

      // Ambil baris tanggal terbaru per (zone_id, horizon) agar aman lintas WIB/WITA/WIT
      const latestPredMap = new Map()
      for (const row of predRes.data || []) {
        const key = `${row.zone_id}_${row.horizon}`
        if (!latestPredMap.has(key)) {
          latestPredMap.set(key, row)
        }
      }

      setProvinces(provRes.data || [])
      setZones(zoneRes.data || [])
      setPredictions(Array.from(latestPredMap.values()))
      setActiveHotspots(hsRes.data || [])
      setHotspotAreas(hsAreaRes.data || [])
      setEvaluations(evalRes.data || [])
      setProvincesGeo(provGeoJson)
      setZonesGeo(zoneGeoJson)
    } catch (err) {
      setErrorMsg(
        err?.message ||
        'Gagal memuat data dari Supabase. Periksa VITE_SUPABASE_URL & VITE_SUPABASE_ANON_KEY di frontend/.env.'
      )
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    loadAllData()
  }, [loadAllData])

  const winnerModel = useMemo(
    () => evaluations.find((m) => m.is_active) || evaluations[0] || null,
    [evaluations]
  )

  const activeThreshold = useMemo(
    () => Number(winnerModel?.decision_threshold ?? 0.22),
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
      .filter((p) => !p.is_urban_masked && p.maxProb !== null)
      .sort((a, b) => b.maxProb - a.maxProb)
      .slice(0, 5)
  }, [provinceSummaries])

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

  const handleSelectZone = useCallback((zoneObj) => {
    if (!zoneObj) return
    setSelectedProvinceId(normalizeProvId(zoneObj.province_id))
    setSelectedZone(zoneObj)
    setFlyTarget({
      lat: Number(zoneObj.lat),
      lon: Number(zoneObj.lon),
      zoom: 10,
      ts: Date.now(),
    })
  }, [])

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
            onClick={loadAllData}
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
        showHeatmap={showHeatmap}
        showHotspots={showHotspots}
        basemap={basemap}
        selectedProvinceId={selectedProvinceId}
        selectedZone={selectedZone}
        flyTarget={flyTarget}
        onSelectProvince={handleSelectProvince}
        onSelectZone={handleSelectZone}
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

      {/* Panel Kiri: Peringkat 5 Provinsi Risiko Tertinggi */}
      <aside className="fixed left-3 top-20 z-[1050] hidden w-64 rounded-2xl border border-slate-700/80 bg-slate-900/90 p-3.5 shadow-xl backdrop-blur-md lg:block">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">
            Top 5 Risiko (H+{horizon})
          </h3>
          <span className="text-[10px] text-slate-400">37 Prov. Aktif</span>
        </div>

        <div className="mt-2.5 space-y-1.5">
          {topRiskProvinces.length === 0 ? (
            <div className="py-3 text-center text-xs text-slate-400">
              Belum ada data untuk H+{horizon}.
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

      {/* Legenda Risiko Dinamis (Kiri Bawah di samping kontrol Zoom) */}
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

      {/* Modal Evaluasi Model ML (FR-07) */}
      <ModelEvalModal
        open={evalModalOpen}
        onClose={() => setEvalModalOpen(false)}
        evaluations={evaluations}
      />
    </div>
  )
}