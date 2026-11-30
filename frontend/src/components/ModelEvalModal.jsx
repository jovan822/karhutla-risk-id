import { useEffect, useMemo, useState } from 'react'
import { Award, BarChart3, CheckCircle2, X } from 'lucide-react'
import { FEATURE_LABELS, formatPercent } from '../utils/riskHelpers'

export default function ModelEvalModal({ open, onClose, evaluations }) {
  const activeWinner = useMemo(
    () => evaluations.find((m) => m.is_active) || evaluations[0] || null,
    [evaluations]
  )
  const [selectedId, setSelectedId] = useState(null)

  useEffect(() => {
    if (activeWinner && !selectedId) {
      setSelectedId(activeWinner.id)
    }
  }, [activeWinner, selectedId])

  if (!open) return null

  const inspected =
    evaluations.find((m) => m.id === selectedId) || activeWinner || null

  const cm = inspected?.confusion_matrix_json || { tn: 0, fp: 0, fn: 0, tp: 0 }
  const featEntries = inspected?.feature_importance_json
    ? Object.entries(inspected.feature_importance_json).sort((a, b) => b[1] - a[1])
    : []

  const dynamicPct = featEntries
    .filter(([k]) => k !== 'area_km2' && k !== 'hist_fire_density')
    .reduce((acc, [, v]) => acc + Number(v), 0)

  return (
    <div className="fixed inset-0 z-[2000] flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm">
      <div className="flex max-h-[90vh] w-full max-w-5xl flex-col overflow-hidden rounded-2xl border border-slate-700/80 bg-slate-900 shadow-2xl">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-800 px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-orange-500/20 text-orange-400">
              <BarChart3 className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-lg font-bold text-white">
                Evaluasi Model Machine Learning (Test Set 2024–2025)
              </h2>
              <p className="text-xs text-slate-400">
                106.726 sampel uji imbalanced alami (12,57% kejadian api) • Kalibrasi Isotonic Regression (Val 2023)
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-2 text-slate-400 hover:bg-slate-800 hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 space-y-6 overflow-y-auto p-6">
          {/* Banner Model Pemenang Aktif */}
          {activeWinner && (
            <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-emerald-500/40 bg-emerald-950/30 p-4">
              <div className="flex items-center gap-3">
                <Award className="h-8 w-8 shrink-0 text-emerald-400" />
                <div>
                  <div className="flex items-center gap-2">
                    <span className="text-sm font-bold text-emerald-300">
                      Model Aktif Produksi: {activeWinner.model_name}
                    </span>
                    <span className="rounded-full bg-emerald-500/20 px-2 py-0.5 text-[11px] font-semibold text-emerald-300">
                      {activeWinner.scenario}
                    </span>
                  </div>
                  <p className="mt-0.5 text-xs text-slate-300">
                    Akurasi <strong>{formatPercent(activeWinner.accuracy, 2)}</strong> (Target &gt;85% tercapai) •
                    ROC-AUC <strong>{Number(activeWinner.roc_auc).toFixed(4)}</strong> •
                    Brier Score <strong>{Number(activeWinner.brier_score).toFixed(4)}</strong>
                  </p>
                </div>
              </div>
              <div className="text-right text-xs text-slate-400">
                <div>Threshold Optimal: <strong className="text-slate-100">{activeWinner.decision_threshold}</strong></div>
                <div>F1-Score: <strong className="text-slate-100">{Number(activeWinner.f1_score).toFixed(4)}</strong></div>
              </div>
            </div>
          )}

          {/* Tabel Perbandingan 6 Kandidat (Plan A vs Plan B) */}
          <div>
            <div className="mb-2 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-200">
                Perbandingan Plan A (Murni Meteorologi) vs Plan B (Ablation + Kepadatan Spasial)
              </h3>
              <span className="text-xs text-slate-400">Klik baris untuk inspeksi detail</span>
            </div>
            <div className="overflow-x-auto rounded-xl border border-slate-800">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-950/90 text-slate-400">
                  <tr>
                    <th className="px-3 py-2.5">Skenario</th>
                    <th className="px-3 py-2.5">Model</th>
                    <th className="px-3 py-2.5 text-right">Akurasi</th>
                    <th className="px-3 py-2.5 text-right">Precision</th>
                    <th className="px-3 py-2.5 text-right">Recall</th>
                    <th className="px-3 py-2.5 text-right">F1-Score</th>
                    <th className="px-3 py-2.5 text-right">ROC-AUC</th>
                    <th className="px-3 py-2.5 text-right">PR-AUC</th>
                    <th className="px-3 py-2.5 text-right">Brier</th>
                    <th className="px-3 py-2.5 text-center">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800 bg-slate-900/50">
                  {evaluations.map((m) => {
                    const isPicked = inspected && inspected.id === m.id
                    return (
                      <tr
                        key={m.id}
                        onClick={() => setSelectedId(m.id)}
                        className={`cursor-pointer transition ${
                          isPicked ? 'bg-orange-500/15' : 'hover:bg-slate-800/70'
                        }`}
                      >
                        <td className="px-3 py-2.5 font-medium text-slate-300">
                          {m.scenario.includes('Plan A') ? 'Plan A (Cuaca)' : 'Plan B (Ablation)'}
                        </td>
                        <td className="px-3 py-2.5 font-semibold text-white">{m.model_name}</td>
                        <td
                          className={`px-3 py-2.5 text-right font-bold ${
                            m.accuracy >= 0.85 ? 'text-emerald-400' : 'text-slate-200'
                          }`}
                        >
                          {formatPercent(m.accuracy, 2)}
                        </td>
                        <td className="px-3 py-2.5 text-right text-slate-300">
                          {Number(m.precision).toFixed(4)}
                        </td>
                        <td className="px-3 py-2.5 text-right text-slate-300">
                          {Number(m.recall).toFixed(4)}
                        </td>
                        <td className="px-3 py-2.5 text-right font-semibold text-orange-300">
                          {Number(m.f1_score).toFixed(4)}
                        </td>
                        <td className="px-3 py-2.5 text-right text-slate-300">
                          {Number(m.roc_auc).toFixed(4)}
                        </td>
                        <td className="px-3 py-2.5 text-right text-slate-300">
                          {Number(m.pr_auc).toFixed(4)}
                        </td>
                        <td className="px-3 py-2.5 text-right text-slate-300">
                          {Number(m.brier_score).toFixed(4)}
                        </td>
                        <td className="px-3 py-2.5 text-center">
                          {m.is_active ? (
                            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/20 px-2 py-0.5 text-[11px] font-semibold text-emerald-300">
                              <CheckCircle2 className="h-3 w-3" /> Aktif
                            </span>
                          ) : (
                            <span className="text-slate-500">—</span>
                          )}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Detail Inspeksi: Confusion Matrix & Feature Importance */}
          {inspected && (
            <div className="grid gap-6 md:grid-cols-2">
              {/* Confusion Matrix */}
              <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
                <h4 className="text-sm font-semibold text-slate-100">
                  Confusion Matrix — {inspected.model_name}
                </h4>
                <p className="mt-0.5 text-xs text-slate-400">
                  {inspected.scenario} • False Positive Rate:{' '}
                  <strong className="text-slate-200">
                    {formatPercent(inspected.false_positive_rate, 2)}
                  </strong>
                </p>

                <div className="mt-4 grid grid-cols-2 gap-3 text-center">
                  <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/30 p-4">
                    <div className="text-[11px] font-medium text-emerald-300">
                      True Negative (TN)
                    </div>
                    <div className="mt-1 text-2xl font-bold text-white">
                      {Number(cm.tn).toLocaleString('id-ID')}
                    </div>
                    <div className="mt-0.5 text-[10px] text-slate-400">Aman diprediksi aman</div>
                  </div>
                  <div className="rounded-xl border border-amber-500/30 bg-amber-950/25 p-4">
                    <div className="text-[11px] font-medium text-amber-300">
                      False Positive (FP)
                    </div>
                    <div className="mt-1 text-2xl font-bold text-white">
                      {Number(cm.fp).toLocaleString('id-ID')}
                    </div>
                    <div className="mt-0.5 text-[10px] text-slate-400">Alarm palsu</div>
                  </div>
                  <div className="rounded-xl border border-red-500/30 bg-red-950/25 p-4">
                    <div className="text-[11px] font-medium text-red-300">
                      False Negative (FN)
                    </div>
                    <div className="mt-1 text-2xl font-bold text-white">
                      {Number(cm.fn).toLocaleString('id-ID')}
                    </div>
                    <div className="mt-0.5 text-[10px] text-slate-400">Api terlewat</div>
                  </div>
                  <div className="rounded-xl border border-sky-500/30 bg-sky-950/30 p-4">
                    <div className="text-[11px] font-medium text-sky-300">
                      True Positive (TP)
                    </div>
                    <div className="mt-1 text-2xl font-bold text-white">
                      {Number(cm.tp).toLocaleString('id-ID')}
                    </div>
                    <div className="mt-0.5 text-[10px] text-slate-400">Api terdeteksi tepat</div>
                  </div>
                </div>
              </div>

              {/* Feature Importance */}
              <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <h4 className="text-sm font-semibold text-slate-100">
                      Kontribusi Fitur (Feature Importance)
                    </h4>
                    <p className="mt-0.5 text-xs text-slate-400">
                      Bobot fitur dinamis cuaca &amp; musim:{' '}
                      <strong className="text-orange-300">{dynamicPct.toFixed(1)}%</strong>
                    </p>
                  </div>
                </div>

                <div className="mt-3 space-y-2.5">
                  {featEntries.map(([feat, pct]) => {
                    const isSpatial = feat === 'area_km2' || feat === 'hist_fire_density'
                    return (
                      <div key={feat}>
                        <div className="mb-1 flex items-center justify-between text-xs">
                          <span className="truncate text-slate-300">
                            {FEATURE_LABELS[feat] || feat}
                          </span>
                          <span className="ml-2 font-mono font-semibold text-slate-200">
                            {Number(pct).toFixed(2)}%
                          </span>
                        </div>
                        <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                          <div
                            className={`h-full rounded-full ${
                              isSpatial ? 'bg-sky-500' : 'bg-orange-500'
                            }`}
                            style={{ width: `${Math.min(100, Number(pct) * 3.2)}%` }}
                          />
                        </div>
                      </div>
                    )
                  })}
                </div>
                <div className="mt-3 flex items-center gap-4 text-[11px] text-slate-400">
                  <span className="flex items-center gap-1.5">
                    <span className="h-2.5 w-2.5 rounded-sm bg-orange-500" /> Fitur Cuaca &amp; Musim Dinamis
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="h-2.5 w-2.5 rounded-sm bg-sky-500" /> Fitur Spasial Statis
                  </span>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}