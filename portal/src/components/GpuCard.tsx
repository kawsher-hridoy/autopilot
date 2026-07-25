import type { Gpu, GpuStatus } from '../types'

const STATUS: Record<GpuStatus, { label: string; ring: string; text: string; bg: string }> = {
  healthy:  { label: 'HEALTHY',  ring: 'ring-emerald-500/25', text: 'text-emerald-400', bg: 'bg-emerald-500/10' },
  at_risk:  { label: 'AT RISK',  ring: 'ring-red-500/60',     text: 'text-red-400',     bg: 'bg-red-500/10' },
  waiting:  { label: 'HOLDING',  ring: 'ring-blue-500/50',    text: 'text-blue-300',    bg: 'bg-blue-500/10' },
  draining: { label: 'DRAINING', ring: 'ring-amber-500/60',   text: 'text-amber-400',   bg: 'bg-amber-500/10' },
  drained:  { label: 'HEALED',   ring: 'ring-emerald-500/50', text: 'text-emerald-400', bg: 'bg-emerald-500/15' },
  failed:   { label: 'FAILED',   ring: 'ring-slate-600',      text: 'text-slate-400',   bg: 'bg-slate-500/10' },
}

function Metric({ label, value, unit, warn }: {
  label: string; value: number; unit: string; warn?: boolean
}) {
  return (
    <div>
      <div className="text-[10px] uppercase tracking-wider text-slate-500">{label}</div>
      <div className={`tnum text-sm font-semibold ${warn ? 'text-amber-400' : 'text-slate-200'}`}>
        {value.toFixed(0)}<span className="ml-0.5 text-[10px] text-slate-500">{unit}</span>
      </div>
    </div>
  )
}

export function GpuCard({ gpu, onInject, onCheckpoint }: {
  gpu: Gpu
  onInject: (id: number) => void
  onCheckpoint?: (id: number) => void
}) {
  const s = STATUS[gpu.status]
  const { prediction: p, signals: sig } = gpu
  const atRisk = gpu.status === 'at_risk'
  const healed = gpu.status === 'drained'

  return (
    <div
      className={`relative rounded-xl bg-ink-850 p-4 ring-1 ${s.ring} transition-all
        ${atRisk ? 'pulse-danger' : ''} ${healed ? 'heal-in' : ''}`}
    >
      <div className="flex items-center justify-between">
        <div>
          <div className="font-semibold text-slate-100">GPU-{gpu.gpu_id}</div>
          <div className="text-[10px] text-slate-500">RTX A4000</div>
        </div>
        <span className={`rounded px-2 py-0.5 text-[10px] font-bold tracking-wide ${s.bg} ${s.text}`}>
          {s.label}
        </span>
      </div>

      {/* Probability / countdown */}
      <div className="mt-4 min-h-[74px]">
        {healed ? (
          <div className="rounded-lg bg-emerald-500/15 py-4 text-center">
            <div className="text-lg font-bold tracking-wide text-emerald-400">✓ HEALED</div>
            <div className="mt-0.5 text-[11px] text-emerald-500/70">job migrated · zero work lost</div>
          </div>
        ) : p.warming_up ? (
          <div className="pt-3">
            <div className="mb-1.5 text-[11px] text-slate-500">collecting telemetry…</div>
            <div className="h-1.5 overflow-hidden rounded-full bg-ink-700">
              <div
                className="h-full rounded-full bg-slate-500 transition-all duration-500"
                style={{ width: `${p.warmup_progress * 100}%` }}
              />
            </div>
          </div>
        ) : (
          <>
            <div className="flex items-baseline justify-between">
              <span className="text-[10px] uppercase tracking-wider text-slate-500">
                failure risk
              </span>
              <span className={`tnum text-sm font-bold ${atRisk ? 'text-red-400' : 'text-slate-300'}`}>
                {(p.probability * 100).toFixed(0)}%
              </span>
            </div>
            <div className="mt-1.5 h-2 overflow-hidden rounded-full bg-ink-700">
              <div
                className={`h-full rounded-full transition-all duration-500
                  ${atRisk ? 'bg-red-500' : p.probability > 0.3 ? 'bg-amber-500' : 'bg-emerald-500'}`}
                style={{ width: `${Math.min(p.probability * 100, 100)}%` }}
              />
            </div>
            {p.countdown_s !== null && (
              <div className="mt-2.5 text-center">
                <div className="tnum text-2xl font-bold text-red-400">
                  fails in ~{p.countdown_s.toFixed(0)}s
                </div>
              </div>
            )}
          </>
        )}
      </div>

      <div className="mt-4 grid grid-cols-3 gap-2 border-t border-ink-700 pt-3">
        <Metric label="core" value={sig.DCGM_FI_DEV_GPU_TEMP} unit="°C"
                warn={sig.DCGM_FI_DEV_GPU_TEMP > 83} />
        <Metric label="mem" value={sig.DCGM_FI_DEV_MEMORY_TEMP} unit="°C"
                warn={sig.DCGM_FI_DEV_MEMORY_TEMP > 85} />
        <Metric label="power" value={sig.DCGM_FI_DEV_POWER_USAGE} unit="W" />
      </div>

      <div className="mt-2.5 grid grid-cols-2 gap-2 text-[11px]">
        <div className="flex justify-between">
          <span className="text-slate-500">ECC corrected</span>
          <span className="tnum text-slate-300">{sig.DCGM_FI_DEV_ECC_SBE_VOL_TOTAL.toFixed(0)}</span>
        </div>
        <div className="flex justify-between">
          <span className="text-slate-500">uncorrectable</span>
          <span className={`tnum ${sig.DCGM_FI_DEV_ECC_DBE_VOL_TOTAL > 0 ? 'font-bold text-red-400' : 'text-slate-300'}`}>
            {sig.DCGM_FI_DEV_ECC_DBE_VOL_TOTAL.toFixed(0)}
          </span>
        </div>
      </div>

      <div className="mt-3 flex items-center justify-between border-t border-ink-700 pt-3">
        <span className="truncate text-[11px] text-slate-400">
          {gpu.job ? `▶ ${gpu.job.name}` : '— no job'}
        </span>
        <div className="flex gap-1.5">
          {onCheckpoint && gpu.job && gpu.status !== 'drained' && (
            <button
              onClick={() => onCheckpoint(gpu.gpu_id)}
              title="Mark this job as having just saved its progress"
              className="rounded border border-blue-500/30 px-2 py-1 text-[10px] font-semibold
                         text-blue-300 transition hover:bg-blue-500/10"
            >
              CHECKPOINT
            </button>
          )}
          {gpu.status === 'healthy' && !p.warming_up && (
            <button
              onClick={() => onInject(gpu.gpu_id)}
              className="rounded border border-red-500/30 px-2 py-1 text-[10px] font-semibold
                         text-red-400 transition hover:bg-red-500/10"
            >
              INJECT FAULT
            </button>
          )}
        </div>
      </div>

      {gpu.decision && gpu.decision.action !== 'none' && (
        <div className="mt-2.5 rounded-md bg-amber-500/10 p-2 text-[10px] leading-snug text-amber-300/90">
          {gpu.decision.reason}
        </div>
      )}

      {/* Why the auditor held, or which target it picked. */}
      {gpu.cost_verdict && !gpu.cost_verdict.should_move && (
        <div className="mt-2 rounded-md bg-blue-500/10 p-2 text-[10px] leading-snug text-blue-300">
          {gpu.cost_verdict.reason}
        </div>
      )}
      {gpu.target_scores.length > 0 && gpu.status !== 'healthy' && (
        <div className="mt-2 space-y-0.5">
          <div className="text-[9px] uppercase tracking-wider text-slate-500">
            target scores
          </div>
          {gpu.target_scores.slice(0, 3).map((t) => (
            <div key={t.gpu_id} className="flex items-baseline gap-1.5 text-[10px]">
              <span className="tnum w-7 shrink-0 font-semibold text-slate-300">
                {t.eligible ? t.score.toFixed(0) : '—'}
              </span>
              <span className="truncate text-slate-500">GPU-{t.gpu_id}</span>
              <span className="tnum ml-auto text-slate-500">
                {t.free_memory_gb.toFixed(1)}GB · {(t.failure_probability * 100).toFixed(0)}%
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
