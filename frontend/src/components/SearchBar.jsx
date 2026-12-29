import { useEffect, useMemo, useRef, useState } from 'react'
import { MapPin, Search, X } from 'lucide-react'
import { DEFAULT_DECISION_THRESHOLD, formatPercent, getRiskStyle } from '../utils/riskHelpers'

export default function SearchBar({
  provinceSummaries,
  zones,
  predictions,
  horizon,
  activeThreshold = DEFAULT_DECISION_THRESHOLD,
  onSelectProvince,
  onSelectZone,
}) {
  const [query, setQuery] = useState('')
  const [open, setOpen] = useState(false)
  const containerRef = useRef(null)

  useEffect(() => {
    const handlePointerDown = (event) => {
      if (containerRef.current && !containerRef.current.contains(event.target)) {
        setOpen(false)
      }
    }
    document.addEventListener('pointerdown', handlePointerDown)
    return () => document.removeEventListener('pointerdown', handlePointerDown)
  }, [])

  const predMap = useMemo(() => {
    const m = new Map()
    for (const p of predictions) {
      if (Number(p.horizon) === Number(horizon)) m.set(p.zone_id, p)
    }
    return m
  }, [predictions, horizon])

  const results = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return []

    const provHits = Array.from(provinceSummaries.values())
      .filter((p) => p.name.toLowerCase().includes(q))
      .slice(0, 5)
      .map((p) => ({
        type: 'province',
        id: p.province_id,
        title: p.name,
        subtitle: p.is_urban_masked
          ? 'Zona Perkotaan (Dikecualikan)'
          : `Provinsi • ${p.zones.length} kecamatan pantauan`,
        prob: p.maxProb,
        isUrban: p.is_urban_masked,
        raw: p,
      }))

    const zoneHits = zones
      .filter(
        (z) =>
          z.kecamatan_name.toLowerCase().includes(q) ||
          z.kabupaten_name.toLowerCase().includes(q)
      )
      .slice(0, 6)
      .map((z) => {
        const pred = predMap.get(z.zone_id)
        return {
          type: 'zone',
          id: z.zone_id,
          title: `Kec. ${z.kecamatan_name}`,
          subtitle: `${z.kabupaten_name}, ${z.province_name}`,
          prob: pred ? pred.prob_calibrated : null,
          isUrban: false,
          raw: z,
        }
      })

    return [...provHits, ...zoneHits].slice(0, 8)
  }, [query, provinceSummaries, zones, predMap])

  const handlePick = (item) => {
    if (item.type === 'province') {
      onSelectProvince(item.id)
    } else {
      onSelectZone(item.raw)
    }
    setQuery(item.title)
    setOpen(false)
  }

  return (
    <div ref={containerRef} className="relative w-full max-w-sm">
      <div className="flex items-center gap-2 rounded-xl border border-slate-700/80 bg-slate-900/90 px-3 py-2 shadow-lg backdrop-blur-md focus-within:border-orange-500/80">
        <Search className="h-4 w-4 shrink-0 text-slate-400" />
        <input
          type="text"
          value={query}
          onFocus={() => setOpen(true)}
          onKeyDown={(e) => {
            if (e.key === 'Escape') setOpen(false)
          }}
          onChange={(e) => {
            setQuery(e.target.value)
            setOpen(true)
          }}
          placeholder={`Cari 38 provinsi atau ${zones.length || 148} kecamatan...`}
          className="w-full bg-transparent text-sm text-slate-100 placeholder-slate-400 outline-none"
        />
        {query && (
          <button
            type="button"
            onClick={() => {
              setQuery('')
              setOpen(false)
            }}
            className="text-slate-400 hover:text-slate-200"
            aria-label="Hapus pencarian"
          >
            <X className="h-4 w-4" />
          </button>
        )}
      </div>

      {open && query.trim().length > 0 && (
        <div className="absolute left-0 right-0 top-12 z-[1300] max-h-80 overflow-y-auto rounded-xl border border-slate-700/80 bg-slate-900/95 p-1.5 shadow-2xl backdrop-blur-md">
          {results.length === 0 ? (
            <div className="px-3 py-4 text-center text-xs text-slate-400">
              Wilayah &ldquo;{query}&rdquo; tidak ditemukan dalam daftar pantauan.
            </div>
          ) : (
            results.map((item) => {
              const style = getRiskStyle(item.prob, item.isUrban, activeThreshold)
              return (
                <button
                  key={`${item.type}-${item.id}`}
                  type="button"
                  onClick={() => handlePick(item)}
                  className="flex w-full items-center justify-between gap-2 rounded-lg px-3 py-2 text-left transition hover:bg-slate-800/90"
                >
                  <div className="flex min-w-0 items-start gap-2.5">
                    <MapPin className="mt-0.5 h-4 w-4 shrink-0 text-slate-400" />
                    <div className="min-w-0">
                      <div className="truncate text-sm font-medium text-slate-100">
                        {item.title}
                      </div>
                      <div className="truncate text-xs text-slate-400">{item.subtitle}</div>
                    </div>
                  </div>
                  <span
                    className={`shrink-0 rounded-full border px-2 py-0.5 text-[11px] font-semibold ${style.badgeBg}`}
                  >
                    {item.isUrban ? 'Urban' : formatPercent(item.prob, 0)}
                  </span>
                </button>
              )
            })
          )}
        </div>
      )}
    </div>
  )
}