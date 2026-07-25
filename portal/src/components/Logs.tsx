import { useAudit, useEvents, useIncidents } from '../hooks'

const SEVERITY = {
  critical: { dot: 'bg-red-500', text: 'text-red-300' },
  warning:  { dot: 'bg-amber-500', text: 'text-amber-300' },
  success:  { dot: 'bg-emerald-500', text: 'text-emerald-300' },
  info:     { dot: 'bg-slate-500', text: 'text-slate-400' },
} as const

const clock = (ts: number) =>
  new Date(ts * 1000).toLocaleTimeString('en-GB', { hour12: false })

export function EventLog() {
  const events = useEvents()

  return (
    <div className="rounded-xl bg-ink-850 p-4 ring-1 ring-ink-700">
      <h3 className="mb-3 text-sm font-semibold text-slate-200">Event log</h3>
      <div className="max-h-72 space-y-2 overflow-y-auto pr-1">
        {!events?.length && <p className="text-[11px] text-slate-500">No events yet.</p>}
        {events?.map((e) => {
          const s = SEVERITY[e.severity] ?? SEVERITY.info
          return (
            <div key={e.id} className="slide-in flex gap-2.5 text-[11px]">
              <span className={`mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full ${s.dot}`} />
              <span className="tnum shrink-0 text-slate-600">{clock(e.timestamp)}</span>
              <span className={`leading-snug ${s.text}`}>{e.message}</span>
            </div>
          )
        })}
      </div>
    </div>
  )
}

export function AuditTrail() {
  const actions = useAudit()

  return (
    <div className="rounded-xl bg-ink-850 p-4 ring-1 ring-ink-700">
      <h3 className="text-sm font-semibold text-slate-200">Audit trail</h3>
      <p className="mb-3 text-[11px] text-slate-500">
        Every action with the prediction that caused it — what makes these real
        operations rather than an animation.
      </p>

      <div className="max-h-72 overflow-y-auto">
        {!actions?.length && <p className="text-[11px] text-slate-500">No actions yet.</p>}
        {actions?.length ? (
          <table className="w-full text-[11px]">
            <thead className="sticky top-0 bg-ink-850 text-left text-slate-500">
              <tr>
                <th className="pb-2 font-medium">time</th>
                <th className="pb-2 font-medium">action</th>
                <th className="pb-2 font-medium">gpu</th>
                <th className="pb-2 font-medium">actor</th>
                <th className="pb-2 text-right font-medium">P(fail)</th>
              </tr>
            </thead>
            <tbody className="text-slate-300">
              {actions.map((a) => (
                <tr key={a.id} className="border-t border-ink-700/60">
                  <td className="tnum py-1.5 text-slate-500">{clock(a.timestamp)}</td>
                  <td className="py-1.5">
                    {a.action.replace(/_/g, ' ')}
                    {!a.success && <span className="ml-1 text-red-400">✕</span>}
                  </td>
                  <td className="py-1.5">{a.gpu_id !== null ? `GPU-${a.gpu_id}` : '—'}</td>
                  <td className="py-1.5 text-slate-400">{a.actor}</td>
                  <td className="tnum py-1.5 text-right">
                    {a.triggering_prob !== null ? a.triggering_prob.toFixed(2) : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : null}
      </div>
    </div>
  )
}

export function IncidentReports() {
  const incidents = useIncidents()
  const narrated = incidents?.filter((i) => i.narrative) ?? []

  if (!narrated.length) return null

  return (
    <div className="rounded-xl bg-ink-850 p-4 ring-1 ring-ink-700">
      <h3 className="text-sm font-semibold text-slate-200">Incident reports</h3>
      <p className="mb-3 text-[11px] text-slate-500">
        Written automatically after each heal, grounded strictly in the measured values.
      </p>

      <div className="space-y-3">
        {narrated.slice(0, 3).map((inc) => (
          <div key={inc.id} className="rounded-lg bg-ink-900 p-3 ring-1 ring-ink-700">
            <div className="mb-1.5 flex flex-wrap items-center gap-2 text-[10px]">
              <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 font-semibold text-emerald-400">
                GPU-{inc.gpu_id} HEALED
              </span>
              {inc.lead_time_s !== null && (
                <span className="tnum text-slate-500">
                  {inc.lead_time_s.toFixed(0)}s warning
                </span>
              )}
              {inc.mttr_s !== null && (
                <span className="tnum text-slate-500">{inc.mttr_s.toFixed(1)}s to recover</span>
              )}
            </div>
            <p className="text-[11px] leading-relaxed text-slate-300">{inc.narrative}</p>
          </div>
        ))}
      </div>
    </div>
  )
}
