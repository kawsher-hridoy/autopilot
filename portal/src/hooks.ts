import { useCallback, useEffect, useRef, useState } from 'react'
import type {
  AuditAction, ClusterEvent, ClusterState, DecisionRecord,
  FalseAlarmReport, Incident, Metrics,
} from './types'

/** A short-lived banner shown across the top of the portal. */
export interface Toast {
  id: number
  kind: 'injected' | 'healed' | 'report'
  title: string
  detail: string
}

/** Live cluster state over SSE, with polling as a fallback. */
export function useCluster() {
  const [state, setState] = useState<ClusterState | null>(null)
  const [connected, setConnected] = useState(false)
  const [toasts, setToasts] = useState<Toast[]>([])
  const nextId = useRef(1)

  const pushToast = useCallback((t: Omit<Toast, 'id'>, ttlMs: number) => {
    const id = nextId.current++
    setToasts((prev) => [...prev, { ...t, id }])
    window.setTimeout(
      () => setToasts((prev) => prev.filter((x) => x.id !== id)),
      ttlMs,
    )
  }, [])

  useEffect(() => {
    let source: EventSource | null = null
    let pollTimer: number | null = null
    let cancelled = false

    const poll = async () => {
      try {
        const r = await fetch('/api/state')
        if (r.ok && !cancelled) {
          setState(await r.json())
          setConnected(true)
        }
      } catch {
        if (!cancelled) setConnected(false)
      }
    }

    try {
      source = new EventSource('/api/stream')

      source.onopen = () => setConnected(true)

      source.onmessage = (e) => {
        const msg = JSON.parse(e.data)
        switch (msg.type) {
          case 'state':
            setState(msg.data)
            setConnected(true)
            break
          case 'fault_injected':
            pushToast({
              kind: 'injected',
              title: `FAULT INJECTED — GPU-${msg.data.gpu_id}`,
              detail: `${String(msg.data.mode).replace(/_/g, ' ')} · the GPU is now degrading`,
            }, 12000)
            break
          case 'healed':
            pushToast({
              kind: 'healed',
              title: `HEALED — job migrated off GPU-${msg.data.gpu_id}`,
              detail: msg.data.to_gpu !== null
                ? `now running on GPU-${msg.data.to_gpu} · no human involved`
                : 'no human involved',
            }, 14000)
            break
          case 'report_sent':
            pushToast({
              kind: 'report',
              title: 'INCIDENT REPORT SENT TO ADMINISTRATOR',
              detail: `GPU-${msg.data.gpu_id} · written automatically from the measured values`,
            }, 12000)
            break
        }
      }

      source.onerror = () => {
        setConnected(false)
        // SSE reconnects on its own; poll meanwhile so the UI never goes stale.
        if (!pollTimer) pollTimer = window.setInterval(poll, 2500)
      }
    } catch {
      pollTimer = window.setInterval(poll, 2500)
    }

    void poll()

    return () => {
      cancelled = true
      source?.close()
      if (pollTimer) window.clearInterval(pollTimer)
    }
  }, [pushToast])

  return { state, connected, toasts }
}

/** Poll a JSON endpoint on an interval. */
function usePolled<TResponse, TResult>(
  url: string,
  intervalMs: number,
  pick: (raw: TResponse) => TResult,
) {
  const [data, setData] = useState<TResult | null>(null)
  const pickRef = useRef(pick)
  pickRef.current = pick

  useEffect(() => {
    let cancelled = false
    const load = async () => {
      try {
        const r = await fetch(url)
        if (r.ok && !cancelled) setData(pickRef.current((await r.json()) as TResponse))
      } catch {
        /* transient — next tick retries */
      }
    }
    void load()
    const timer = window.setInterval(load, intervalMs)
    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [url, intervalMs])

  return data
}

export const useEvents = () =>
  usePolled<{ events: ClusterEvent[] }, ClusterEvent[]>(
    '/api/events?limit=40', 2500, (r) => r.events)

export const useAudit = () =>
  usePolled<{ actions: AuditAction[] }, AuditAction[]>(
    '/api/audit?limit=25', 3000, (r) => r.actions)

export const useIncidents = () =>
  usePolled<{ incidents: Incident[] }, Incident[]>(
    '/api/incidents?limit=10', 3000, (r) => r.incidents)

export const useDecisions = () =>
  usePolled<{ decisions: DecisionRecord[] }, DecisionRecord[]>(
    '/api/decisions?limit=25', 2500, (r) => r.decisions)

export const useFalseAlarms = () =>
  usePolled<FalseAlarmReport, FalseAlarmReport>(
    '/api/false-alarms', 2500, (r) => r)

/** Model metrics — static once trained, so fetched once. */
export function useMetrics() {
  const [metrics, setMetrics] = useState<Metrics | null>(null)
  useEffect(() => {
    fetch('/api/metrics')
      .then((r) => (r.ok ? r.json() : null))
      .then(setMetrics)
      .catch(() => setMetrics(null))
  }, [])
  return metrics
}

/** Control actions. */
export function useControls() {
  const post = useCallback(async (path: string, body?: unknown) => {
    const r = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: body ? JSON.stringify(body) : undefined,
    })
    return r.ok
  }, [])

  return {
    inject: (gpuId: number, mode = 'ecc_memory') =>
      post('/api/inject', { gpu_id: gpuId, mode }),
    approve: (gpuId: number) => post(`/api/approve/${gpuId}`),
    setMode: (mode: string) => post('/api/mode', { mode }),
    checkpoint: (gpuId: number) => post('/api/checkpoint', { gpu_id: gpuId }),
    reset: () => post('/api/reset'),
  }
}
