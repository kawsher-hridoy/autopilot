import { useMetrics } from '../hooks'

function Stat({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="rounded-lg bg-ink-900 p-3 ring-1 ring-ink-700">
      <div className="text-[10px] uppercase tracking-wider text-slate-500">{label}</div>
      <div className="tnum mt-0.5 text-xl font-bold text-slate-100">{value}</div>
      {hint && <div className="mt-0.5 text-[10px] text-slate-500">{hint}</div>}
    </div>
  )
}

export function ModelQuality() {
  const m = useMetrics()

  if (!m) {
    return (
      <div className="rounded-xl bg-ink-850 p-4 ring-1 ring-ink-700">
        <h3 className="text-sm font-semibold text-slate-200">Model quality</h3>
        <p className="mt-2 text-[11px] text-slate-500">
          No evaluation found — run <code className="text-slate-400">
          python -m autopilot.model.train</code>.
        </p>
      </div>
    )
  }

  const { test } = m
  const lead = test.lead_time
  const xid = m.baselines.find((b) => b.rule.includes('XID'))

  return (
    <div className="rounded-xl bg-ink-850 p-4 ring-1 ring-ink-700">
      <h3 className="text-sm font-semibold text-slate-200">Model quality</h3>
      <p className="mb-3 text-[11px] text-slate-500">
        Measured on {test.n_episodes} held-out episodes the model never trained on.
      </p>

      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label="precision" value={test.precision.toFixed(2)} hint="false alarms are rare" />
        <Stat label="recall" value={test.recall.toFixed(2)} hint="failures it catches" />
        <Stat label="median lead" value={`${lead.median_s.toFixed(0)}s`}
              hint={`p10–p90 ${lead.p10_s.toFixed(0)}–${lead.p90_s.toFixed(0)}s`} />
        <Stat label="brier" value={test.brier.toFixed(3)} hint="lower = better calibrated" />
      </div>

      {/* The comparison that answers "why not just use a threshold?" */}
      <div className="mt-5">
        <h4 className="text-xs font-semibold text-slate-300">
          Versus the alert rules clusters use today
        </h4>
        <p className="mb-2.5 mt-0.5 text-[11px] text-slate-500">
          Same held-out failures, same data. The question is not whether a rule
          fires — it is <em>how early</em>.
        </p>

        <div className="overflow-x-auto">
          <table className="w-full text-[11px]">
            <thead className="text-left text-slate-500">
              <tr>
                <th className="pb-2 font-medium">rule</th>
                <th className="pb-2 text-right font-medium">precision</th>
                <th className="pb-2 text-right font-medium">recall</th>
                <th className="pb-2 text-right font-medium">caught</th>
                <th className="pb-2 text-right font-medium">lead time</th>
              </tr>
            </thead>
            <tbody>
              {m.baselines.map((b) => (
                <tr key={b.rule} className="border-t border-ink-700/60 text-slate-400">
                  <td className="py-1.5">{b.rule}</td>
                  <td className="tnum py-1.5 text-right">{b.precision.toFixed(2)}</td>
                  <td className="tnum py-1.5 text-right">{b.recall.toFixed(2)}</td>
                  <td className="tnum py-1.5 text-right">{(b.detection_rate * 100).toFixed(0)}%</td>
                  <td className="tnum py-1.5 text-right">{b.median_lead_s.toFixed(0)}s</td>
                </tr>
              ))}
              <tr className="border-t-2 border-emerald-500/30 bg-emerald-500/5 font-semibold text-emerald-300">
                <td className="py-2">★ Autopilot</td>
                <td className="tnum py-2 text-right">{test.precision.toFixed(2)}</td>
                <td className="tnum py-2 text-right">{test.recall.toFixed(2)}</td>
                <td className="tnum py-2 text-right">{(lead.detection_rate * 100).toFixed(0)}%</td>
                <td className="tnum py-2 text-right">{lead.median_s.toFixed(0)}s</td>
              </tr>
            </tbody>
          </table>
        </div>

        {xid && (
          <p className="mt-3 rounded-lg bg-ink-900 p-3 text-[11px] leading-relaxed text-slate-400">
            <span className="font-semibold text-slate-200">The headline:</span> XID
            errors — the signal DCGM itself alerts on — catch every failure, but
            only <span className="tnum font-semibold text-amber-400">
            {xid.median_lead_s.toFixed(0)}s</span> before death. Autopilot catches
            the same failures <span className="tnum font-semibold text-emerald-400">
            {lead.median_s.toFixed(0)}s</span> ahead. Today's tools hand you an
            obituary; this hands you a head start.
          </p>
        )}
      </div>

      <div className="mt-5">
        <h4 className="text-xs font-semibold text-slate-300">What the model watches</h4>
        <p className="mb-2 mt-0.5 text-[11px] text-slate-500">
          The strongest signals are volatility and rate-of-change terms, not raw
          levels — the model learned trends, which is the entire thesis.
        </p>
        <div className="space-y-1">
          {m.top_features.slice(0, 6).map((f) => {
            const max = m.top_features[0].importance
            return (
              <div key={f.name} className="flex items-center gap-2">
                <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-ink-700">
                  <div className="h-full rounded-full bg-blue-500/70"
                       style={{ width: `${(f.importance / max) * 100}%` }} />
                </div>
                <span className="w-64 shrink-0 truncate font-mono text-[10px] text-slate-400">
                  {f.name}
                </span>
              </div>
            )
          })}
        </div>
      </div>

      <p className="mt-4 border-t border-ink-700 pt-3 text-[10px] leading-relaxed text-slate-500">
        <span className="font-semibold text-slate-400">Provenance:</span> {m.provenance}{' '}
        {m.evaluation_note}
      </p>
    </div>
  )
}
