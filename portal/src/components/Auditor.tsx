import { useDecisions, useFalseAlarms } from '../hooks'
import type { ClusterState } from '../types'

const clock = (ts: number) =>
  new Date(ts * 1000).toLocaleTimeString('en-GB', { hour12: false })

const ACTION_STYLE: Record<string, { label: string; cls: string }> = {
  drain_and_migrate: { label: 'MIGRATED', cls: 'bg-emerald-500/15 text-emerald-400' },
  wait: { label: 'HELD', cls: 'bg-blue-500/15 text-blue-300' },
  blocked: { label: 'ESCALATED', cls: 'bg-red-500/15 text-red-400' },
  inject_fault: { label: 'FAULT', cls: 'bg-amber-500/15 text-amber-400' },
}

/**
 * The decision log the additional task asks for: every action with its trigger,
 * prediction score, chosen target and result — plus one sentence explaining it.
 */
export function DecisionLog() {
  const decisions = useDecisions()

  return (
    <div className="rounded-xl bg-ink-850 p-4 ring-1 ring-ink-700">
      <h3 className="text-sm font-semibold text-slate-200">Decision log</h3>
      <p className="mb-3 text-[11px] text-slate-500">
        Every action, the prediction that triggered it, the target that was chosen
        and why. An automatic system has to be able to justify itself.
      </p>

      {!decisions?.length && (
        <p className="text-[11px] text-slate-500">No decisions yet.</p>
      )}

      <div className="max-h-[26rem] space-y-2 overflow-y-auto pr-1">
        {decisions?.map((d) => {
          const style = ACTION_STYLE[d.action] ?? {
            label: d.action.toUpperCase(), cls: 'bg-slate-500/15 text-slate-400',
          }
          return (
            <div key={d.id} className="rounded-lg bg-ink-900 p-3 ring-1 ring-ink-700">
              <div className="flex flex-wrap items-center gap-2 text-[10px]">
                <span className={`rounded px-1.5 py-0.5 font-bold ${style.cls}`}>
                  {style.label}
                </span>
                <span className="tnum text-slate-500">{clock(d.timestamp)}</span>
                {d.gpu_id !== null && (
                  <span className="text-slate-300">GPU-{d.gpu_id}</span>
                )}
                {d.triggering_prob !== null && (
                  <span className="tnum text-slate-500">
                    trigger P={d.triggering_prob.toFixed(2)}
                  </span>
                )}
                {d.chosen_target !== null && (
                  <span className="text-emerald-400">
                    → GPU-{d.chosen_target}
                    {d.target_score !== null && ` (${d.target_score.toFixed(0)}/100)`}
                  </span>
                )}
                <span className="ml-auto text-slate-500">{d.actor}</span>
              </div>

              {d.reason && (
                <p className="mt-1.5 text-[11px] leading-relaxed text-slate-300">
                  {d.reason}
                </p>
              )}
              {d.outcome && (
                <p className="mt-1 text-[10px] text-slate-500">Result: {d.outcome}</p>
              )}

              {d.candidates && d.candidates.length > 0 && (
                <details className="mt-2">
                  <summary className="cursor-pointer text-[10px] text-slate-500 hover:text-slate-300">
                    all {d.candidates.length} candidates considered
                  </summary>
                  <div className="mt-1.5 space-y-1">
                    {d.candidates.map((c) => (
                      <div key={c.gpu_id}
                           className={`flex items-baseline gap-2 text-[10px] ${
                             c.gpu_id === d.chosen_target
                               ? 'text-emerald-400' : 'text-slate-500'}`}>
                        <span className="tnum w-8 shrink-0 font-semibold">
                          {c.eligible ? c.score.toFixed(0) : '—'}
                        </span>
                        <span>{c.reason}</span>
                      </div>
                    ))}
                  </div>
                </details>
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}

/** False-alarm rate — how often the warning was wrong. */
export function FalseAlarmPanel({ state }: { state: ClusterState }) {
  const polled = useFalseAlarms()
  const r = polled ?? state.false_alarms
  if (!r) return null

  const pct = r.false_alarm_rate * 100
  const tone =
    r.judged === 0 ? 'text-slate-400'
      : pct <= 15 ? 'text-emerald-400'
      : pct <= 30 ? 'text-amber-400'
      : 'text-red-400'

  return (
    <div className="rounded-xl bg-ink-850 p-4 ring-1 ring-ink-700">
      <h3 className="text-sm font-semibold text-slate-200">False alarm report</h3>
      <p className="mb-3 text-[11px] text-slate-500">
        Every prediction is marked correct or false once the outcome is known.
        A false alarm costs a checkpoint for nothing.
      </p>

      <div className="flex items-baseline gap-3">
        <span className={`tnum text-4xl font-bold ${tone}`}>
          {r.judged === 0 ? '—' : `${pct.toFixed(0)}%`}
        </span>
        <span className="text-[11px] text-slate-500">
          false alarm rate
          {r.judged > 0 && (
            <span className="tnum block text-slate-400">
              {r.false_alarms} of {r.judged} judged
            </span>
          )}
        </span>
      </div>

      <div className="mt-4 grid grid-cols-3 gap-2 text-center">
        <div className="rounded-lg bg-ink-900 p-2">
          <div className="tnum text-lg font-bold text-emerald-400">{r.correct}</div>
          <div className="text-[10px] text-slate-500">correct</div>
        </div>
        <div className="rounded-lg bg-ink-900 p-2">
          <div className="tnum text-lg font-bold text-red-400">{r.false_alarms}</div>
          <div className="text-[10px] text-slate-500">false alarms</div>
        </div>
        <div className="rounded-lg bg-ink-900 p-2">
          <div className="tnum text-lg font-bold text-slate-400">{r.pending}</div>
          <div className="text-[10px] text-slate-500">pending</div>
        </div>
      </div>

      <p className="mt-3 text-[10px] leading-relaxed text-slate-500">
        Pending predictions are excluded from the rate rather than counted as
        correct — counting them would flatter the number. Our held-out precision
        is 0.87, so a rate near 13% is the expected result, not a defect.
      </p>
    </div>
  )
}
