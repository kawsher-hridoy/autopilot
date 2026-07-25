import { ProbabilityChart, TelemetryChart } from './components/Charts'
import { GpuCard } from './components/GpuCard'
import { DecisionLog, FalseAlarmPanel } from './components/Auditor'
import { AuditTrail, EventLog, IncidentReports } from './components/Logs'
import { ModelQuality } from './components/ModelQuality'
import { Pipeline } from './components/Pipeline'
import { useCluster, useControls } from './hooks'

const CLUSTER_BANNER = {
  healthy:  { bg: 'bg-emerald-500/10', ring: 'ring-emerald-500/25', dot: 'bg-emerald-500', text: 'text-emerald-400', label: 'CLUSTER HEALTHY', sub: 'all GPUs nominal' },
  healing:  { bg: 'bg-amber-500/10',   ring: 'ring-amber-500/40',   dot: 'bg-amber-500',   text: 'text-amber-400',   label: 'AUTOPILOT ACTING', sub: 'failure predicted — healing in progress' },
  holding:  { bg: 'bg-blue-500/10',    ring: 'ring-blue-500/40',    dot: 'bg-blue-500',    text: 'text-blue-300',    label: 'AUTOPILOT HOLDING', sub: 'failure predicted, but moving would cost more than waiting' },
  degraded: { bg: 'bg-red-500/10',     ring: 'ring-red-500/40',     dot: 'bg-red-500',     text: 'text-red-400',     label: 'DEGRADED', sub: 'a GPU has failed' },
} as const

const TOAST_STYLE = {
  injected: { bg: 'bg-red-500', text: 'text-red-950', icon: '⚡' },
  healed: { bg: 'bg-emerald-500', text: 'text-emerald-950', icon: '✓' },
  report: { bg: 'bg-blue-500', text: 'text-blue-950', icon: '✉' },
} as const

function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="rounded-xl bg-ink-850 p-4 ring-1 ring-ink-700">
      <div className="text-[10px] uppercase tracking-wider text-slate-500">{label}</div>
      <div className="tnum mt-1 text-2xl font-bold text-slate-100">{value}</div>
      {sub && <div className="mt-0.5 text-[10px] text-slate-500">{sub}</div>}
    </div>
  )
}

export default function App() {
  const { state, connected, toasts } = useCluster()
  const controls = useControls()

  if (!state) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-ink-950">
        <div className="text-center">
          <div className="text-lg font-semibold text-slate-300">Connecting to Autopilot…</div>
          <code className="mt-3 block rounded-lg bg-ink-850 px-4 py-2 text-xs text-slate-500">
            uvicorn autopilot.api.server:app --port 8000
          </code>
        </div>
      </div>
    )
  }

  const banner = CLUSTER_BANNER[state.cluster_status]
  const { mode, impact } = state
  const liveTelemetry = mode.telemetry_raw === 'dcgm'
  const liveOrchestrator = mode.orchestrator === 'kubernetes'
  const autonomous = mode.control === 'autonomous'

  return (
    <div className="min-h-screen bg-ink-950 text-slate-200">
      {/* Live announcements — stacked so an injection, a heal and the report
          hand-off can all be visible at once during a demo. */}
      {toasts.length > 0 && (
        <div className="fixed inset-x-0 top-0 z-50 space-y-1">
          {toasts.map((t) => {
            const s = TOAST_STYLE[t.kind]
            return (
              <div key={t.id}
                   className={`heal-in flex items-center justify-center gap-3 py-2.5
                               shadow-lg ${s.bg} ${s.text}`}>
                <span className="text-lg font-bold">{s.icon}</span>
                <span className="font-bold tracking-wide">{t.title}</span>
                <span className="hidden text-sm opacity-80 sm:inline">· {t.detail}</span>
              </div>
            )
          })}
        </div>
      )}

      <header className="border-b border-ink-800 bg-ink-900/70 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-4">
          <div>
            <h1 className="text-xl font-bold tracking-tight text-slate-50">
              Autopilot<span className="ml-2 text-sm font-normal text-slate-500">
                the self-healing GPU cluster</span>
            </h1>
            <p className="mt-0.5 text-[11px] text-slate-500">
              predict · decide · act · heal — Cortex Crew, Daffodil International University
            </p>
          </div>

          {/* Mode badges — we never hide which backend is live. */}
          <div className="flex flex-wrap items-center gap-1.5 text-[10px] font-semibold">
            <span className={`rounded px-2 py-1 ${liveTelemetry
              ? 'bg-emerald-500/15 text-emerald-400' : 'bg-amber-500/15 text-amber-400'}`}>
              TELEMETRY: {mode.telemetry}
            </span>
            <span className={`rounded px-2 py-1 ${liveOrchestrator
              ? 'bg-emerald-500/15 text-emerald-400' : 'bg-amber-500/15 text-amber-400'}`}>
              ORCHESTRATOR: {mode.orchestrator.toUpperCase()}
            </span>
            <span className="flex items-center gap-1.5 rounded bg-ink-800 px-2 py-1 text-slate-400">
              <span className={`h-1.5 w-1.5 rounded-full ${connected
                ? 'bg-emerald-500' : 'bg-red-500'}`} />
              {connected ? 'LIVE' : 'RECONNECTING'}
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-5 px-4 py-6">
        {/* Cluster status */}
        <div className={`flex flex-wrap items-center justify-between gap-3 rounded-xl px-4 py-3
                         ring-1 ${banner.bg} ${banner.ring}`}>
          <div className="flex items-center gap-2.5">
            <span className={`h-2 w-2 rounded-full ${banner.dot}`} />
            <div>
              <div className={`text-sm font-bold tracking-wide ${banner.text}`}>{banner.label}</div>
              <div className="text-[11px] text-slate-500">{banner.sub}</div>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={() => controls.setMode(autonomous ? 'recommend_only' : 'autonomous')}
              className="rounded-lg bg-ink-800 px-3 py-1.5 text-[11px] font-semibold
                         text-slate-300 transition hover:bg-ink-700"
              title={autonomous
                ? 'Autopilot acts on its own'
                : 'Every action waits for operator approval'}
            >
              {autonomous ? '⚡ Autonomous' : '👤 Recommend-only'}
            </button>
            <button
              onClick={() => controls.reset()}
              className="rounded-lg bg-ink-800 px-3 py-1.5 text-[11px] font-semibold
                         text-slate-300 transition hover:bg-ink-700"
            >
              ♻ Reset
            </button>
          </div>
        </div>

        {/* Pending approvals */}
        {state.pending_approvals.map((p) => (
          <div key={p.gpu_id}
               className="slide-in flex flex-wrap items-center justify-between gap-3 rounded-xl
                          bg-amber-500/10 px-4 py-3 ring-1 ring-amber-500/40">
            <div>
              <div className="text-sm font-semibold text-amber-300">
                GPU-{p.gpu_id} — drain recommended
              </div>
              <div className="text-[11px] text-amber-400/70">{p.reason}</div>
            </div>
            <button
              onClick={() => controls.approve(p.gpu_id)}
              className="rounded-lg bg-amber-500 px-4 py-1.5 text-[11px] font-bold
                         text-amber-950 transition hover:bg-amber-400"
            >
              ✓ APPROVE DRAIN
            </button>
          </div>
        ))}

        <Pipeline state={state} />

        {/* Impact */}
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <Stat label="incidents healed" value={String(impact.incidents_healed)}
                sub="autonomously" />
          <Stat label="mean recovery" value={`${impact.mean_mttr_s.toFixed(1)}s`}
                sub="detect → job running" />
          <Stat label="mean lead time" value={`${impact.mean_lead_time_s.toFixed(0)}s`}
                sub="warning before failure" />
          <Stat label="GPU-hours saved" value={impact.gpu_hours_saved.toFixed(0)}
                sub="recompute avoided" />
        </div>

        {/* GPUs */}
        <section>
          <h2 className="mb-3 text-sm font-semibold text-slate-300">Cluster</h2>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {state.gpus.map((gpu) => (
              <GpuCard key={gpu.gpu_id} gpu={gpu} onInject={controls.inject}
                       onCheckpoint={controls.checkpoint} />
            ))}
          </div>
        </section>

        <div className="grid gap-4 lg:grid-cols-2">
          <ProbabilityChart state={state} />
          <TelemetryChart state={state} />
        </div>

        <div className="grid gap-4 lg:grid-cols-2">
          <EventLog />
          <AuditTrail />
        </div>

        {/* Decision Auditor — the additional task */}
        <div className="grid gap-4 lg:grid-cols-3">
          <div className="lg:col-span-2"><DecisionLog /></div>
          <FalseAlarmPanel state={state} />
        </div>

        <IncidentReports />
        <ModelQuality />
      </main>

      <footer className="border-t border-ink-800 px-4 py-6">
        <p className="mx-auto max-w-7xl text-center text-[11px] leading-relaxed text-slate-600">
          Autopilot — AI Innovation Hackathon 2026, Daffodil International University.
          {' '}Telemetry is {liveTelemetry ? 'live DCGM' : 'a fault simulator'}; orchestration is
          {' '}{liveOrchestrator ? 'a real Kubernetes cluster' : 'an in-memory scheduler'}.
          {' '}Both are labelled above and switch with one environment variable.
        </p>
      </footer>
    </div>
  )
}
