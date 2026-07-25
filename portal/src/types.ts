/** API types — mirror the FastAPI response shapes exactly. */

export interface Signals {
  DCGM_FI_DEV_GPU_TEMP: number
  DCGM_FI_DEV_MEMORY_TEMP: number
  DCGM_FI_DEV_POWER_USAGE: number
  DCGM_FI_DEV_SM_CLOCK: number
  DCGM_FI_DEV_MEM_CLOCK: number
  DCGM_FI_DEV_GPU_UTIL: number
  DCGM_FI_DEV_MEM_COPY_UTIL: number
  DCGM_FI_DEV_FB_USED: number
  DCGM_FI_DEV_ECC_SBE_VOL_TOTAL: number
  DCGM_FI_DEV_ECC_DBE_VOL_TOTAL: number
  DCGM_FI_DEV_PCIE_REPLAY_COUNTER: number
  DCGM_FI_DEV_XID_ERRORS: number
}

export interface Prediction {
  gpu_id: number
  timestamp: number
  probability: number
  countdown_s: number | null
  above_threshold: boolean
  warming_up: boolean
  warmup_progress: number
}

export interface Decision {
  gpu_id: number
  action: 'none' | 'recommend' | 'drain'
  reason: string
  probability: number
  countdown_s: number | null
  timestamp: number
}

export interface Job {
  job_id: string
  name: string
  gpu_id: number
  state: string
  runtime_s: number
  migrations: number
}

export interface HistoryPoint {
  t: number
  probability: number
  temp: number
  mem_temp: number
  power: number
  sm_clock: number
  sbe: number
  dbe: number
}

export type GpuStatus = 'healthy' | 'at_risk' | 'waiting' | 'draining' | 'drained' | 'failed'

export interface CostVerdict {
  should_move: boolean
  cost_of_moving_gpu_s: number
  cost_of_waiting_gpu_s: number
  ratio: number
  failure_probability: number
  work_at_risk_s: number
  gpus_in_job: number
  reason: string
}

export interface TargetScore {
  gpu_id: number
  score: number
  free_memory_gb: number
  failure_probability: number
  prior_faults: number
  eligible: boolean
  disqualified_because: string | null
  reason: string
  breakdown: Record<string, number>
}

export interface Gpu {
  gpu_id: number
  status: GpuStatus
  signals: Signals
  health: string
  prediction: Prediction
  decision: Decision | null
  job: Job | null
  history: HistoryPoint[]
  cost_verdict: CostVerdict | null
  target_scores: TargetScore[]
}

export interface FalseAlarmReport {
  total_predictions: number
  judged: number
  correct: number
  false_alarms: number
  pending: number
  false_alarm_rate: number
  precision: number
}

export interface DecisionRecord {
  id: number
  timestamp: number
  action: string
  gpu_id: number | null
  actor: string
  triggering_prob: number | null
  countdown_s: number | null
  chosen_target: number | null
  target_score: number | null
  candidates: TargetScore[] | null
  reason: string | null
  outcome: string | null
  success: boolean
}

export interface ClusterState {
  timestamp: number
  uptime_s: number
  cluster_status: 'healthy' | 'healing' | 'holding' | 'degraded'
  gpus: Gpu[]
  mode: {
    telemetry: string
    telemetry_raw: 'synthetic' | 'dcgm'
    orchestrator: 'simulated' | 'kubernetes'
    control: 'autonomous' | 'recommend_only'
    gpu_model: string
  }
  model: { threshold: number; horizon_s: number; sample_interval_s: number }
  pending_approvals: Decision[]
  impact: {
    incidents_healed: number
    mean_mttr_s: number
    mean_lead_time_s: number
    gpu_hours_saved: number
    total_actions: number
  }
  false_alarms: FalseAlarmReport
}

export interface ClusterEvent {
  id: number
  timestamp: number
  kind: string
  gpu_id: number | null
  severity: 'info' | 'warning' | 'critical' | 'success'
  message: string
  detail: Record<string, unknown> | null
}

export interface AuditAction {
  id: number
  timestamp: number
  action: string
  gpu_id: number | null
  actor: string
  triggering_prob: number | null
  countdown_s: number | null
  orchestrator: string
  success: boolean
}

export interface Incident {
  id: number
  gpu_id: number
  detected_at: number
  healed_at: number | null
  lead_time_s: number | null
  mttr_s: number | null
  moved_to_gpu: number | null
  gpu_hours_saved: number | null
  narrative: string | null
}

export interface Baseline {
  rule: string
  precision: number
  recall: number
  detection_rate: number
  median_lead_s: number
}

export interface Metrics {
  decision_threshold: number
  horizon_s: number
  n_features: number
  evaluation_note: string
  provenance: string
  test: {
    precision: number
    recall: number
    f1: number
    pr_auc: number
    brier: number
    n_episodes: number
    lead_time: {
      median_s: number
      mean_s: number
      p10_s: number
      p90_s: number
      episodes_caught: number
      episodes_evaluated: number
      detection_rate: number
    }
  }
  baselines: Baseline[]
  top_features: { name: string; importance: number }[]
}
