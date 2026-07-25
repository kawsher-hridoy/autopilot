import type { ClusterState } from '../types'

const STEPS = [
  { key: 'watch',   label: 'WATCH',   sub: 'DCGM telemetry' },
  { key: 'predict', label: 'PREDICT', sub: 'LightGBM countdown' },
  { key: 'decide',  label: 'DECIDE',  sub: 'controller policy' },
  { key: 'heal',    label: 'HEAL',    sub: 'Kubernetes drain' },
] as const

/** Which stage of the loop is active right now. */
function activeStep(state: ClusterState): number {
  if (state.gpus.some((g) => g.status === 'draining')) return 3
  if (state.gpus.some((g) => g.status === 'at_risk')) return 2
  if (state.gpus.some((g) => g.prediction.probability > 0.15)) return 1
  return 0
}

export function Pipeline({ state }: { state: ClusterState }) {
  const active = activeStep(state)
  const healed = state.gpus.some((g) => g.status === 'drained')

  return (
    <div className="flex items-center gap-1.5 sm:gap-3">
      {STEPS.map((step, i) => {
        const isActive = i === active
        const isDone = i < active || (healed && i === 3)
        const isHeal = i === 3

        return (
          <div key={step.key} className="flex flex-1 items-center gap-1.5 sm:gap-3">
            <div
              className={`flex-1 rounded-lg px-2 py-2.5 text-center ring-1 transition-all duration-500
                ${isActive && isHeal ? 'bg-emerald-500/15 ring-emerald-500/50'
                  : isActive ? 'bg-amber-500/15 ring-amber-500/50'
                  : isDone ? 'bg-emerald-500/10 ring-emerald-500/25'
                  : 'bg-ink-850 ring-ink-700'}`}
            >
              <div
                className={`text-[10px] font-bold tracking-wider sm:text-xs
                  ${isActive && isHeal ? 'text-emerald-400'
                    : isActive ? 'text-amber-400'
                    : isDone ? 'text-emerald-500/80'
                    : 'text-slate-500'}`}
              >
                {step.label}
              </div>
              <div className="mt-0.5 hidden text-[9px] text-slate-500 sm:block">{step.sub}</div>
            </div>
            {i < STEPS.length - 1 && (
              <div className={`text-xs ${i < active ? 'text-emerald-500/60' : 'text-slate-700'}`}>
                →
              </div>
            )}
          </div>
        )
      })}
    </div>
  )
}
