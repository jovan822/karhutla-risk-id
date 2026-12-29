import { useCallback, useEffect, useRef, useState } from 'react'
import L from 'leaflet'
import {
  DEFAULT_DECISION_THRESHOLD,
  escapeHtml,
  formatPercent,
  getRiskStyle,
  getRiskThresholds,
  matchesRiskFilter,
  normalizeProvId,
} from '../utils/riskHelpers'

const INDONESIA_CENTER = [-2.2, 118.0]
const INDONESIA_ZOOM = 5

const BASEMAPS = {
  dark: {
    url: 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}',
    labelUrl:
      'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}',
    attribution: '&copy; Esri, HERE, Garmin, &copy; OpenStreetMap contributors',
  },
  satellite: {
    url: 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
    labelUrl:
      'https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}',
    attribution: '&copy; Esri World Imagery',
  },
}

export default function MapView({
  provincesGeo,
  zonesGeo,
  provinceSummaries,
  zones,
  predictions,
  activeHotspots,
  activeThreshold = DEFAULT_DECISION_THRESHOLD,
  horizon,
  riskFilter = 'all',
  showHeatmap,
  showHotspots,
  basemap,
  selectedProvinceId,
  selectedZone,
  flyTarget,
  onSelectProvince,
  onSelectZone,
  onNeedZonesGeo,
}) {
  const containerRef = useRef(null)
  const mapRef = useRef(null)
  const tileLayerRef = useRef(null)
  const labelTileLayerRef = useRef(null)
  const provLayerRef = useRef(null)
  const zoneLayerRef = useRef(null)
  const zonePolyLayerRef = useRef(null)
  const heatLayerRef = useRef(null)
  const hotspotLayerRef = useRef(null)

  const [zoomLevel, setZoomLevel] = useState(INDONESIA_ZOOM)
  const [heatReady, setHeatReady] = useState(false)

  const isZoomedIn = zoomLevel >= 7
  const isPixelHotspotMode = zoomLevel >= 8

  // Lazy-load GeoJSON poligon kecamatan hanya ketika pengguna masuk ke zoom >= 7
  useEffect(() => {
    if (isZoomedIn && !zonesGeo && typeof onNeedZonesGeo === 'function') {
      onNeedZonesGeo()
    }
  }, [isZoomedIn, zonesGeo, onNeedZonesGeo])

  const getProvinceFeatureStyle = useCallback(
    (feature) => {
      const pid = normalizeProvId(feature.properties.province_id)
      const summary = provinceSummaries.get(pid)
      const isUrban = Boolean(summary?.is_urban_masked || feature.properties.is_urban_masked)
      const st = getRiskStyle(summary?.maxProb ?? null, isUrban, activeThreshold)
      const isSelected = selectedProvinceId === pid
      const isMatch = matchesRiskFilter(summary?.maxProb ?? null, riskFilter, isUrban, activeThreshold)

      if (!isMatch && !isSelected) {
        return {
          fillColor: st.fill,
          fillOpacity: isZoomedIn ? 0.05 : 0.1,
          color: '#334155',
          weight: 0.75,
          dashArray: isUrban ? '4 4' : null,
        }
      }

      return {
        fillColor: st.fill,
        fillOpacity: isZoomedIn ? 0.18 : isSelected ? 0.8 : 0.62,
        color: isSelected ? '#ffffff' : st.stroke,
        weight: isSelected ? 2.5 : 1,
        dashArray: isUrban ? '4 4' : null,
      }
    },
    [provinceSummaries, activeThreshold, selectedProvinceId, isZoomedIn, riskFilter]
  )

  // 1. Inisialisasi peta Leaflet & muat plugin leaflet.heat secara aman di Vite
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return

    window.L = L
    import('leaflet.heat')
      .then(() => setHeatReady(true))
      .catch((err) => console.warn('Gagal memuat leaflet.heat:', err))

    const map = L.map(containerRef.current, {
      center: INDONESIA_CENTER,
      zoom: INDONESIA_ZOOM,
      minZoom: 4,
      maxZoom: 15,
      zoomControl: false,
      preferCanvas: true,
    })

    // Pane khusus agar label nama wilayah tampil di atas warna poligon tanpa menghalangi klik
    map.createPane('basemapLabels')
    map.getPane('basemapLabels').style.zIndex = 450
    map.getPane('basemapLabels').style.pointerEvents = 'none'

    L.control.zoom({ position: 'bottomleft' }).addTo(map)

    tileLayerRef.current = L.tileLayer(BASEMAPS.dark.url, {
      attribution: BASEMAPS.dark.attribution,
      maxZoom: 18,
    }).addTo(map)

    labelTileLayerRef.current = L.tileLayer(BASEMAPS.dark.labelUrl, {
      pane: 'basemapLabels',
      maxZoom: 18,
    }).addTo(map)

    map.on('zoomend', () => {
      setZoomLevel(map.getZoom())
    })

    mapRef.current = map

    return () => {
      map.remove()
      mapRef.current = null
    }
  }, [])

  // 2. Ganti basemap (Dark vs Satelit) beserta layer labelnya
  useEffect(() => {
    const map = mapRef.current
    if (!map) return
    if (tileLayerRef.current) {
      map.removeLayer(tileLayerRef.current)
    }
    if (labelTileLayerRef.current) {
      map.removeLayer(labelTileLayerRef.current)
    }

    const cfg = BASEMAPS[basemap] || BASEMAPS.dark
    tileLayerRef.current = L.tileLayer(cfg.url, {
      attribution: cfg.attribution,
      maxZoom: 18,
    }).addTo(map)
    tileLayerRef.current.bringToBack()

    labelTileLayerRef.current = L.tileLayer(cfg.labelUrl, {
      pane: 'basemapLabels',
      maxZoom: 18,
    }).addTo(map)
  }, [basemap])

  // 3a. Bangun Layer Koroplet 38 Provinsi (hanya saat data/horizon berubah — tidak rebuild saat klik)
  useEffect(() => {
    const map = mapRef.current
    if (!map || !provincesGeo) return

    if (provLayerRef.current) {
      map.removeLayer(provLayerRef.current)
    }

    const layer = L.geoJSON(provincesGeo, {
      style: {
        fillColor: '#334155',
        fillOpacity: 0.5,
        color: '#64748b',
        weight: 1,
      },
      onEachFeature: (feature, fLayer) => {
        const pid = normalizeProvId(feature.properties.province_id)
        const summary = provinceSummaries.get(pid)
        const name = escapeHtml(summary?.name || feature.properties.name)
        const isUrban = Boolean(summary?.is_urban_masked)
        const riskText = escapeHtml(
          isUrban
            ? 'Zona Perkotaan (Dikecualikan)'
            : `${summary?.riskCategory || '—'} (${formatPercent(summary?.maxProb, 1)})`
        )
        const hsCount = escapeHtml(summary?.hotspotCount ?? 0)

        fLayer.bindTooltip(
          `<div style="font-size:12px;line-height:1.4">
            <strong>${name}</strong><br/>
            Risiko H+${escapeHtml(horizon)}: <strong>${riskText}</strong><br/>
            Titik panas 24j: ${hsCount}
          </div>`,
          { sticky: true, direction: 'top', opacity: 0.95 }
        )

        fLayer.on('click', () => {
          onSelectProvince(pid)
          try {
            map.fitBounds(fLayer.getBounds(), { padding: [45, 45], maxZoom: 8 })
          } catch {
            if (summary?.centroid_lat && summary?.centroid_lon) {
              map.flyTo([summary.centroid_lat, summary.centroid_lon], 8, { duration: 0.8 })
            }
          }
        })
      },
    }).addTo(map)

    provLayerRef.current = layer
  }, [provincesGeo, provinceSummaries, activeThreshold, horizon, onSelectProvince])

  // 3b. Perbarui gaya poligon provinsi secara instan via setStyle() tanpa rebuild GeoJSON
  useEffect(() => {
    if (provLayerRef.current) {
      provLayerRef.current.setStyle(getProvinceFeatureStyle)
    }
  }, [getProvinceFeatureStyle, provincesGeo, provinceSummaries, horizon])

  // 4a. Layer Zoom-In Progresif: Poligon Kecamatan + Label Nama (muncul saat zoom >= 7)
  useEffect(() => {
    const map = mapRef.current
    if (!map) return

    if (zoneLayerRef.current) {
      map.removeLayer(zoneLayerRef.current)
      zoneLayerRef.current = null
      zonePolyLayerRef.current = null
    }

    if (!zonesGeo || !isZoomedIn) return

    const predByZone = new Map()
    for (const p of predictions) {
      if (Number(p.horizon) === Number(horizon)) predByZone.set(p.zone_id, p)
    }
    const zoneMetaById = new Map(zones.map((z) => [z.zone_id, z]))

    const group = L.layerGroup()

    const polyLayer = L.geoJSON(zonesGeo, {
      style: (feature) => {
        const zid = feature.properties.zone_id
        const pred = predByZone.get(zid)
        const st = getRiskStyle(pred?.prob_calibrated ?? null, false, activeThreshold)
        return {
          fillColor: st.fill,
          fillOpacity: 0.62,
          color: '#0f172a',
          weight: 1.2,
        }
      },
      onEachFeature: (feature, fLayer) => {
        const zid = feature.properties.zone_id
        const zMeta = zoneMetaById.get(zid) || feature.properties
        const pred = predByZone.get(zid)
        const st = getRiskStyle(pred?.prob_calibrated ?? null, false, activeThreshold)
        const kecSafe = escapeHtml(zMeta.kecamatan_name)
        const kabSafe = escapeHtml(zMeta.kabupaten_name || '')
        const riskSafe = escapeHtml(`${st.label} (${formatPercent(pred?.prob_calibrated, 1)})`)

        fLayer.bindTooltip(
          `<div style="font-size:12px;line-height:1.4">
            <strong>Kec. ${kecSafe}</strong><br/>
            ${kabSafe}<br/>
            Risiko H+${escapeHtml(horizon)}: <strong>${riskSafe}</strong>
          </div>`,
          { sticky: true, direction: 'top' }
        )

        fLayer.on('click', (e) => {
          L.DomEvent.stopPropagation(e)
          if (zMeta) onSelectZone(zMeta)
        })

        const lat = Number(zMeta.lat)
        const lon = Number(zMeta.lon)
        const center =
          !Number.isNaN(lat) && !Number.isNaN(lon)
            ? [lat, lon]
            : fLayer.getBounds().getCenter()

        const pctText = pred ? escapeHtml(` · ${formatPercent(pred.prob_calibrated, 0)}`) : ''
        const labelIcon = L.divIcon({
          className: 'zone-map-label',
          html: `<div class="zone-map-label-pill">${kecSafe}${pctText}</div>`,
          iconSize: [0, 0],
        })

        L.marker(center, {
          icon: labelIcon,
          interactive: false,
          keyboard: false,
        }).addTo(group)
      },
    })

    polyLayer.addTo(group)
    group.addTo(map)
    zoneLayerRef.current = group
    zonePolyLayerRef.current = polyLayer
  }, [zonesGeo, zones, predictions, activeThreshold, horizon, isZoomedIn, onSelectZone])

  // 4b. Sorot kecamatan terpilih & terapkan filter kategori via setStyle() tanpa rebuild 148 poligon
  useEffect(() => {
    if (!zonePolyLayerRef.current) return
    const predByZone = new Map()
    for (const p of predictions) {
      if (Number(p.horizon) === Number(horizon)) predByZone.set(p.zone_id, p)
    }

    zonePolyLayerRef.current.setStyle((feature) => {
      const zid = feature.properties.zone_id
      const pred = predByZone.get(zid)
      const st = getRiskStyle(pred?.prob_calibrated ?? null, false, activeThreshold)
      const isPicked = selectedZone?.zone_id === zid
      const isMatch = matchesRiskFilter(pred?.prob_calibrated ?? null, riskFilter, false, activeThreshold)
      if (!isMatch && !isPicked) {
        return {
          fillColor: st.fill,
          fillOpacity: 0.1,
          color: '#1e293b',
          weight: 0.8,
        }
      }
      return {
        fillColor: st.fill,
        fillOpacity: isPicked ? 0.82 : 0.62,
        color: isPicked ? '#ffffff' : '#0f172a',
        weight: isPicked ? 2.5 : 1.2,
      }
    })
  }, [selectedZone, predictions, horizon, activeThreshold, isZoomedIn, zonesGeo, riskFilter])

  // 5. Layer Heatmap (leaflet.heat) dengan skala gradien selaras threshold dinamis
  useEffect(() => {
    const map = mapRef.current
    if (!map) return

    if (heatLayerRef.current) {
      map.removeLayer(heatLayerRef.current)
      heatLayerRef.current = null
    }

    if (!showHeatmap || !heatReady || typeof L.heatLayer !== 'function') return

    const predByZone = new Map()
    for (const p of predictions) {
      if (Number(p.horizon) === Number(horizon)) predByZone.set(p.zone_id, p)
    }

    const heatPoints = []
    for (const z of zones) {
      const pred = predByZone.get(z.zone_id)
      if (!pred) continue
      if (!matchesRiskFilter(pred.prob_calibrated, riskFilter, false, activeThreshold)) continue
      const intensity = Math.max(0.12, Number(pred.prob_calibrated))
      heatPoints.push([Number(z.lat), Number(z.lon), intensity])
    }

    if (heatPoints.length > 0) {
      const t = getRiskThresholds(activeThreshold)
      const stopLow = Math.max(0.1, Number((t.sedang * 0.6).toFixed(2)))
      const stopMid = Math.max(stopLow + 0.08, Math.min(0.65, t.sedang))
      const stopHigh = Math.max(stopMid + 0.12, Math.min(0.85, t.tinggi))
      const stopExt = Math.max(stopHigh + 0.1, Math.min(1.0, t.ekstrem))

      heatLayerRef.current = L.heatLayer(heatPoints, {
        radius: 34,
        blur: 24,
        maxZoom: 9,
        max: 1.0,
        gradient: {
          [stopLow]: '#22c55e',
          [stopMid]: '#eab308',
          [stopHigh]: '#f97316',
          [stopExt]: '#ef4444',
        },
      }).addTo(map)
    }
  }, [showHeatmap, heatReady, zones, predictions, activeThreshold, horizon, riskFilter])

  // 6. Layer Titik Panas Aktif 24 Jam NASA FIRMS (null-safe untuk zone_id = null)
  useEffect(() => {
    const map = mapRef.current
    if (!map) return

    if (hotspotLayerRef.current) {
      map.removeLayer(hotspotLayerRef.current)
      hotspotLayerRef.current = null
    }

    if (!showHotspots || !activeHotspots || activeHotspots.length === 0) return

    const zoneMetaById = new Map(zones.map((z) => [z.zone_id, z]))
    const getHotspotLocation = (h) => {
      const zMeta = h.zone_id ? zoneMetaById.get(h.zone_id) : null
      if (zMeta) return `Kec. ${zMeta.kecamatan_name}, ${zMeta.kabupaten_name}`
      const provSummary = provinceSummaries.get(normalizeProvId(h.province_id))
      return provSummary
        ? `${provSummary.name} (Luar Zona Sentinel)`
        : 'Area Provinsi (Luar Zona Sentinel)'
    }

    const group = L.layerGroup()

    if (isPixelHotspotMode) {
      const features = activeHotspots
        .filter((h) => h.pixel_geojson)
        .map((h) => ({
          type: 'Feature',
          geometry: h.pixel_geojson,
          properties: h,
        }))

      L.geoJSON(features, {
        style: {
          fillColor: '#ef4444',
          fillOpacity: 0.78,
          color: '#fef08a',
          weight: 1.2,
        },
        onEachFeature: (feat, fLayer) => {
          const h = feat.properties
          const locSafe = escapeHtml(getHotspotLocation(h))
          const confSafe = escapeHtml(String(h.confidence || '').toUpperCase())
          const frpSafe = escapeHtml(h.frp ?? '—')
          const dtSafe = escapeHtml(h.acq_datetime || '—')

          fLayer.bindTooltip(
            `<div style="font-size:11px;line-height:1.4">
              <strong>Piksel Api VIIRS 375m</strong><br/>
              Lokasi: ${locSafe}<br/>
              Confidence: ${confSafe}<br/>
              FRP: ${frpSafe} MW<br/>
              Waktu: ${dtSafe}
            </div>`
          )
        },
      }).addTo(group)
    } else {
      for (const h of activeHotspots) {
        const locSafe = escapeHtml(getHotspotLocation(h))
        const confSafe = escapeHtml(String(h.confidence || '').toUpperCase())
        const frpSafe = escapeHtml(h.frp ?? '—')

        L.circleMarker([Number(h.lat), Number(h.lon)], {
          radius: 4.5,
          fillColor: '#ef4444',
          color: '#fef08a',
          weight: 1,
          fillOpacity: 0.9,
        })
          .bindTooltip(`${locSafe} • VIIRS (${confSafe}) • FRP ${frpSafe} MW`)
          .addTo(group)
      }
    }

    group.addTo(map)
    hotspotLayerRef.current = group
  }, [showHotspots, activeHotspots, zones, provinceSummaries, isPixelHotspotMode])

  // 7. Navigasi kamera saat pengguna memilih dari SearchBar atau Panel Detail
  useEffect(() => {
    const map = mapRef.current
    if (!map || !flyTarget) return
    map.flyTo([flyTarget.lat, flyTarget.lon], flyTarget.zoom || 9, { duration: 0.85 })
  }, [flyTarget])

  return (
    <div className="relative h-full w-full">
      <div ref={containerRef} className="h-full w-full" />

      {/* Indikator Level Zoom Detail di Kiri Bawah (di atas tombol +/-) */}
      <div className="pointer-events-none fixed bottom-24 left-3 z-[1050] hidden rounded-lg border border-slate-700/80 bg-slate-900/90 px-3 py-1.5 text-[11px] text-slate-300 shadow-lg backdrop-blur-md sm:block">
        {isZoomedIn ? (
          <span className="font-medium text-orange-300">
            Mode Detail Kecamatan Aktif (Zoom {zoomLevel})
          </span>
        ) : (
          <span>Zoom-in (level ≥ 7) untuk poligon &amp; nama kecamatan</span>
        )}
      </div>
    </div>
  )
}