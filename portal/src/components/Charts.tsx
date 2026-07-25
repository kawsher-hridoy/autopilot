import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { ClusterState } from '../types'

const LINE_COLORS = ['#f87171', '#60a5fa', '#a78bfa', '#34d399', '#fbbf24', '#f472b6']

const TOOLTIP_STYLE = {
  background: '#101823',
  border: '1px solid #2a3a4f',
  borderRadius: 8,
  fontSize: 12,
} as const

const gpuLabel = (name: unknown) => String(name).replace('gpu', 'GPU-')

/** Merge per-GPU histories onto one shared time axis. */
function mergeSeries(state: ClusterState, field: 'probability' | 'mem_temp' | 'sbe') {
  const withHistory = state.gpus.filter((g) => g.history.length > 0)
  if (withHistory.length === 0) return []

  const t0 = Math.min(...withHistory.map((g) => g.history[0].t))
  const buckets = new Map<number, Record<string, number>>()

  for (const gpu of withHistory) {
    for (const point of gpu.history) {
      const t = Math.round(point.t - t0)
      const row = buckets.get(t) ?? { t }
      row[`gpu${gpu.gpu_id}`] = point[field]
      buckets.set(t, row)
    }
  }

  return [...buckets.values()].sort((a, b) => a.t - b.t)
}

export function ProbabilityChart({ state }: { state: ClusterState }) {
  const data = mergeSeries(state, 'probability')

  return (
    <div className="rounded-xl bg-ink-850 p-4 ring-1 ring-ink-700">
      <div className="mb-1 flex items-baseline justify-between">
        <h3 className="text-sm font-semibold text-slate-200">Failure probability</h3>
        <span className="text-[11px] text-slate-500">
          action threshold {state.model.threshold.toFixed(2)}
        </span>
      </div>
      <p className="mb-3 text-[11px] text-slate-500">
        P(this GPU fails within {state.model.horizon_s.toFixed(0)}s), scored every{' '}
        {state.model.sample_interval_s.toFixed(0)}s
      </p>

      <ResponsiveContainer width="100%" height={220}>
        <LineChart data={data} margin={{ top: 4, right: 8, left: -22, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#1e2b3c" />
          <XAxis dataKey="t" stroke="#64748b" fontSize={10} tickLine={false}
                 tickFormatter={(v) => `${v}s`} />
          <YAxis domain={[0, 1]} stroke="#64748b" fontSize={10} tickLine={false}
                 tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            labelFormatter={(v) => `t + ${v}s`}
            formatter={(v, name) => [`${(Number(v) * 100).toFixed(1)}%`, gpuLabel(name)]}
          />
          <ReferenceLine y={state.model.threshold} stroke="#ef4444" strokeDasharray="4 4" />
          {state.gpus.map((gpu, i) => (
            <Line
              key={gpu.gpu_id}
              type="monotone"
              dataKey={`gpu${gpu.gpu_id}`}
              stroke={LINE_COLORS[i % LINE_COLORS.length]}
              strokeWidth={2}
              dot={false}
              isAnimationActive={false}
              connectNulls
            />
          ))}
        </LineChart>
      </ResponsiveContainer>

      <div className="mt-2 flex flex-wrap gap-3">
        {state.gpus.map((gpu, i) => (
          <span key={gpu.gpu_id} className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <span className="h-0.5 w-3 rounded"
                  style={{ background: LINE_COLORS[i % LINE_COLORS.length] }} />
            GPU-{gpu.gpu_id}
          </span>
        ))}
      </div>
    </div>
  )
}

export function TelemetryChart({ state }: { state: ClusterState }) {
  const data = mergeSeries(state, 'sbe')

  return (
    <div className="rounded-xl bg-ink-850 p-4 ring-1 ring-ink-700">
      <h3 className="text-sm font-semibold text-slate-200">Corrected memory errors</h3>
      <p className="mb-3 text-[11px] text-slate-500">
        Cumulative ECC single-bit errors. These are corrected by the hardware and
        happen harmlessly — it is the <em>acceleration</em> that predicts failure.
      </p>

      <ResponsiveContainer width="100%" height={220}>
        <LineChart data={data} margin={{ top: 4, right: 8, left: -14, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#1e2b3c" />
          <XAxis dataKey="t" stroke="#64748b" fontSize={10} tickLine={false}
                 tickFormatter={(v) => `${v}s`} />
          <YAxis stroke="#64748b" fontSize={10} tickLine={false} />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            labelFormatter={(v) => `t + ${v}s`}
            formatter={(v, name) => [Number(v).toFixed(0), gpuLabel(name)]}
          />
          {state.gpus.map((gpu, i) => (
            <Line
              key={gpu.gpu_id}
              type="monotone"
              dataKey={`gpu${gpu.gpu_id}`}
              stroke={LINE_COLORS[i % LINE_COLORS.length]}
              strokeWidth={2}
              dot={false}
              isAnimationActive={false}
              connectNulls
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}
