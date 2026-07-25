# Autopilot — the self-healing GPU cluster

**Predicts a GPU failure ~100 seconds before it happens, then moves the running
job to a safe GPU automatically. No human involved.**

AI Innovation Hackathon 2026 · Daffodil International University
Team **Cortex Crew** · Track: AI for Cluster Intelligence (Predictive Operations)

---

## Quick start

No GPU required. Nothing to configure.

```bash
git clone https://github.com/kawsher-hridoy/autopilot-gpu-cluster.git
cd autopilot-gpu-cluster
make install
make train
make demo
```

Open **<http://localhost:5173>** and click **INJECT FAULT** on any GPU card.

| Service | URL |
|---|---|
| **Public portal** — the main screen | <http://localhost:5173> |
| Operations dashboard | <http://localhost:8501> |
| API documentation | <http://localhost:8000/docs> |

`make install` takes ~2 min · `make train` takes ~3 min on CPU.

<details>
<summary><b>No <code>make</code>, <code>uv</code> or <code>bun</code>? Manual setup</b></summary>

**Requires:** Python 3.11+, Node 18+ (portal only).

```bash
# 1 — Python environment
python3 -m venv .venv
.venv/bin/pip install -e .

# 2 — Train the failure model (~3 min, CPU only)
.venv/bin/python -m autopilot.model.train

# 3 — Backend API
.venv/bin/uvicorn autopilot.api.server:app --host 0.0.0.0 --port 8000

# 4 — Operations dashboard (second terminal)
.venv/bin/streamlit run dashboard/app.py --server.port 8501

# 5 — Public portal (third terminal)
cd portal && npm install && npm run dev
```
</details>

---

## The problem

Large AI models train on thousands of GPUs acting as **one machine**. At that
scale, hardware failure is the steady state, not an edge case.

When Meta trained Llama 3 on 16,384 H100s, they logged **419 unexpected failures
in 54 days** — one every three hours. About 59% were GPU-related.

Because training is **synchronous**, one dying GPU stalls *all* of them. The
cluster rolls back to its last checkpoint and every GPU loses its work.

Existing tooling is **reactive**. DCGM health checks and Prometheus alerts report
a GPU as unhealthy *after* it has already taken the job down. But GPUs rarely die
silently — memory errors climb, temperature creeps, clock speeds drift for a
minute or more beforehand. **That early-warning window is discarded.**

## What Autopilot does

A closed loop, running continuously:

```
 WATCH  ─────→  PREDICT  ─────→  DECIDE  ─────→  HEAL
 DCGM           LightGBM         auditor         Kubernetes
 telemetry      countdown        + policy        cordon/evict
```

1. **Watch** — read 12 GPU vitals every 2 seconds via NVIDIA DCGM.
2. **Predict** — a calibrated LightGBM model reads the *trend* of those vitals
   (67 features: lag, slope, volatility, acceleration) and emits a live
   countdown — *"GPU-0 fails in ~87 seconds."*
3. **Decide** — score every healthy GPU, pick the safest, and verify that moving
   is worth more than it costs.
4. **Heal** — cordon the dying GPU, checkpoint the job, evict it, and reschedule
   onto healthy hardware. Training continues uninterrupted.

Most monitoring projects stop at step 2 and raise a warning. **This one acts.**

---

## Results

Measured on **156 held-out episodes** the model never trained on, compared
against the static alert rules production clusters use today:

| Rule | Precision | Recall | Caught | Median lead time |
|---|---|---|---|---|
| Any DBE error *(DCGM default)* | 1.00 | 0.18 | 32% | 44 s |
| Core temp > 83 °C *(throttle)* | 1.00 | 0.21 | 45% | 42 s |
| Memory temp > 90 °C | 1.00 | 0.04 | 25% | 12 s |
| SBE rate > 5/s | 0.91 | 0.33 | 75% | 70 s |
| Any XID error | 1.00 | 0.29 | 100% | **24 s** |
| **Autopilot** | **0.87** | **0.94** | **100%** | **100 s** |

**The key comparison:** XID errors — the signal NVIDIA's own tooling alerts on —
catch every failure, but only **24 seconds** before death. Autopilot catches the
same failures **100 seconds** ahead.

> Existing tools hand you an obituary. Autopilot hands you a head start.

Supporting metrics: F1 0.90 · PR-AUC 0.94 · Brier 0.024 (well calibrated) ·
lead time p10–p90 76–132 s. Train precision 0.93 vs test 0.87 — not overfit.

Reproduce all of it with `make train`.

---

## Safe Target Picker & Decision Auditor

An autonomous system must also prove it acted **wisely**. Four mechanisms:

### 1 · Target scoring

Before moving a job, every healthy GPU is scored 0–100 from free memory (35
points), current failure risk (45), and prior fault history (20). The safest wins
— not simply the first available one.

```
Chose GPU-2 (88/100) over GPU-1 (62/100) — lower failure risk.
```

Health carries the most weight because migrating onto a degrading GPU means
migrating twice. Memory is a hard constraint: below the job's footprint, a
candidate is disqualified rather than merely penalised.

### 2 · Move-or-wait check

Both options are costed in the same unit — **GPU-seconds of lost work**:

```
cost of moving   = migration_duration × gpus_in_job
cost of waiting  = P(failure) × work_since_last_checkpoint × gpus_in_job
```

A migration is only performed when waiting is clearly more expensive. If the job
checkpointed recently, moving costs more than the failure would — so the system
**holds** and explains why:

```
Waiting — the migration would cost 5 GPU-seconds but only 1 is at risk
(1s since the last checkpoint, 76% failure risk).
```

This is deliberately plain arithmetic rather than a learned policy: an operator
must be able to verify the decision, and *"the model decided"* is not auditable.

### 3 · Decision log

Every action is recorded with its trigger, prediction score, chosen target, all
candidates considered, the outcome, and a one-sentence explanation. Exposed as an
audit table in the portal and at `GET /api/decisions`.

### 4 · False alarm report

Each prediction is marked correct or false once the outcome is known. Predictions
still awaiting an outcome are **excluded** from the rate rather than counted as
correct — counting them would flatter the number.

With held-out precision of 0.87, a false-alarm rate near 13% is the expected
result, not a defect. The cost model is what limits the damage a false alarm can
do.

---

## What is real, and what is simulated

| Layer | Default (`synthetic`) | With real hardware (`dcgm`) |
|---|---|---|
| Telemetry | Fault-physics simulator | Real `dcgm-exporter` → Prometheus |
| Fault injection | Simulated degradation curve | `dcgmi test --inject -f 319` |
| Feature pipeline | **identical** | **identical** |
| Model | **identical** | **identical** |
| Controller & auditor | **identical** | **identical** |
| Orchestration | In-memory scheduler | **Real Kubernetes** cordon/evict/reschedule |

The seam is a single environment variable, and the UI displays which mode is
active at all times — it is never hidden.

The Kubernetes column is not aspirational. Verified with `kubectl`: the evicted
pod enters `Terminating` on the cordoned node while a replacement reaches
`Running` on another.

### Data provenance

| Layer | Source |
|---|---|
| **Healthy baselines** | **MIT Supercloud Dataset** — 74,201 real `nvidia-smi` samples from a production V100 cluster. Idle 45 °C / 48 W and loaded 68 °C / 182 W are measured medians |
| **Fault distribution** | Published field study of **1,250 GPUs over 18 months** — thermal 31%, power 22%, memory 18%. Episodes are generated in that proportion |
| **Degradation curves** | Documented physics — HBM error rates rise exponentially above ~75 °C, cards throttle near 83 °C, corrected ECC errors accelerate before the first uncorrectable one |

**No public dataset provides failure labels.** Supercloud contains
healthy-operation telemetry only; organisations do not publish their dying GPUs.
So the baseline the simulator degrades *from* is real, and the degradation curve
is physics-derived. That distinction is stated rather than blurred.

```bash
./scripts/fetch-supercloud.sh    # ~4 MB, reproduces the baselines
```

### Why the evaluation holds up

- **Split by episode, never by row.** Samples 2 seconds apart are near-identical;
  a row-wise split leaks the answer and produces meaningless ~0.99 scores.
- **The decision threshold is selected on a separate validation split**, then
  applied unchanged to the test set. Tuning against the data you report from
  inflates precision by construction.
- **Benign anomalies in the negative class** — healthy GPUs also produce thermal
  spikes, workload phase changes and error bursts that look dangerous and never
  lead to failure. Without them the task reduces to "did anything move?".
- **Randomised fault onset**, so no fixed countdown can be memorised.
- The highest-weighted features are **volatility and rate-of-change terms**, not
  raw levels — the model learned trends, which is the entire premise.

Two figures are stated assumptions, not measurements: the **4.6 s** migration is
a simulated timeline (step durations in `autopilot/orchestrator/simulated.py`),
and **GPU-hours saved** is 25 per incident by derivation (~15 minutes of
rolled-back work × 100 GPUs).

---

## Testing the system

### The standard demo

1. Open <http://localhost:5173>. Wait ~30 seconds for risk bars to appear — the
   model needs a window of history before it can predict.
2. Click **INJECT FAULT** on GPU-0. A red banner confirms the injection.
3. Nothing visibly changes for ~60 seconds while the fault ramps. Then the risk
   bar climbs and a countdown appears.
4. Autopilot scores the healthy GPUs, cordons GPU-0, and migrates the job — a
   green **HEALED** banner appears, followed by a blue **incident report sent**
   banner.
5. Press **Reset**. The demo is repeatable on command.

### Seeing it decline to move

Press **CHECKPOINT** on a GPU, then **INJECT FAULT** on that same GPU. With
almost no work at risk, the system enters **HOLDING** and shows the arithmetic
behind its refusal.

### End-to-end verification

```bash
make verify
```

Runs the real engine, real model and a real migration in ~90 seconds, printing
the full sequence as text. Expected output:

```
✓ Telemetry flowing, model scoring live
Injecting ECC memory fault into GPU-0…
✓ DETECTED at +47s — P=0.79, countdown ~68s
✓ HEALED at +59s
✓ Job 'llm-train-gpu0' now on GPU-1 (state=running)
✓ PASS — predicted, decided, and healed autonomously in 12.0s
```

### Live cluster state in the terminal

```bash
make watch
```

```
  ●  CLUSTER HEALTHY   telemetry=SYNTHETIC  orchestrator=SIMULATED
     healed=0  mean MTTR=0.0s  mean lead=0.0s

  GPU-0  healthy   [····················]   0.0%
          68°C core  74°C mem  SBE 1  DBE 0   llm-train-gpu0
```

### Reproducing the metrics

```bash
make train
```

Regenerates 520 episodes, retrains, and prints the full evaluation including the
static-rule comparison table.

### Against real Kubernetes

```bash
./scripts/kind-up.sh 4
export AUTOPILOT_ORCHESTRATOR=kubernetes
make demo
```

Observe the real cluster operations from another terminal:

```bash
kubectl get pods -n autopilot -o wide -w
kubectl get nodes -o custom-columns='NAME:.metadata.name,GPU:.metadata.labels.autopilot\.gpu/id,UNSCHEDULABLE:.spec.unschedulable'
```

Requires `kind` and `kubectl`. The script creates a cluster with GPU-labelled
worker nodes and least-privilege RBAC for the controller.

### Against real GPUs

Requires a KVM-virtualised VM with root access, ECC-capable GPUs (RTX A4000,
A100), `nv-hostengine` running in standalone mode, and `dcgm-exporter` scraped by
Prometheus. Container platforms without systemd cannot perform fault injection.

```bash
export AUTOPILOT_TELEMETRY_SOURCE=dcgm
export AUTOPILOT_ORCHESTRATOR=kubernetes
export AUTOPILOT_PROMETHEUS_URL=http://your-prometheus:9090
make demo
```

---

## Deployment

### Local / single machine

`make demo` starts all three services. Suitable for evaluation and development.

### Production shape

```bash
# API — behind a reverse proxy
.venv/bin/uvicorn autopilot.api.server:app --host 0.0.0.0 --port 8000 --workers 1

# Portal — static build, serve dist/ from any web server
cd portal && npm run build && npx serve dist
```

The API must run as a **single worker**: the control loop holds in-memory cluster
state, so multiple workers would each run their own loop.

For a real cluster, deploy the controller as a Kubernetes Deployment using the
`autopilot-controller` ServiceAccount created by `scripts/kind-up.sh`, which
grants only the verbs the heal loop needs (`get`/`list`/`watch`/`patch` on nodes,
plus `pods/eviction`).

### Configuration

All configuration is environment-driven. Copy `.env.example` to `.env`.

| Variable | Default | Purpose |
|---|---|---|
| `AUTOPILOT_TELEMETRY_SOURCE` | `synthetic` | `dcgm` for real hardware |
| `AUTOPILOT_ORCHESTRATOR` | `simulated` | `kubernetes` for real cluster actions |
| `AUTOPILOT_CONTROL_MODE` | `autonomous` | `recommend_only` requires human approval |
| `AUTOPILOT_GPU_COUNT` | `4` | Number of GPUs in the cluster |
| `AUTOPILOT_SAMPLE_INTERVAL_S` | `2.0` | Telemetry and scoring cadence |
| `AUTOPILOT_HORIZON_S` | `90.0` | Prediction horizon |
| `AUTOPILOT_PROMETHEUS_URL` | `http://localhost:9090` | Where `dcgm-exporter` is scraped |
| `AUTOPILOT_K8S_NAMESPACE` | `autopilot` | Namespace for workload jobs |
| `AUTOPILOT_NARRATOR_API_KEY` | *unset* | Anthropic API key for incident reports. Without it, a deterministic template is used |

---

## API reference

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness and active modes |
| `GET` | `/api/state` | Full cluster state — the primary polling endpoint |
| `GET` | `/api/stream` | Server-sent events for live updates |
| `GET` | `/api/decisions` | Decision log — the audit table |
| `GET` | `/api/false-alarms` | False-alarm rate and counts |
| `GET` | `/api/metrics` | Held-out model evaluation, including baselines |
| `GET` | `/api/events` | Event log |
| `GET` | `/api/audit` | Raw audit log |
| `GET` | `/api/incidents` | Incidents with AI-written reports |
| `GET` | `/api/impact` | Cumulative impact metrics |
| `POST` | `/api/inject` | Trigger a fault — `{"gpu_id": 0, "mode": "ecc_memory"}` |
| `POST` | `/api/checkpoint` | Mark a job as just-saved — `{"gpu_id": 0}` |
| `POST` | `/api/approve/{gpu_id}` | Approve a pending drain |
| `POST` | `/api/mode` | Switch control mode |
| `POST` | `/api/reset` | Return the cluster to healthy |

Fault modes: `ecc_memory`, `thermal_runaway`, `power_instability`.

---

## Architecture

```
autopilot/
  telemetry/     synthetic.py  — fault-physics simulator
                 dcgm.py       — real dcgm-exporter via Prometheus
  features/      67 trend features: lag · slope · volatility · acceleration
  model/         dataset · train · scorer · baseline (static-rule comparison)
  auditor/       scorer.py     — safe target selection
                 costmodel.py  — move-or-wait arithmetic
  controller/    policy.py     — hysteresis + cooldown
                 engine.py     — the watch/predict/decide/heal loop
  orchestrator/  simulated.py  — in-memory placement
                 kubernetes.py — real cordon/evict/reschedule
  narrator/      grounded incident reports + deterministic fallback
  store/         SQLite — telemetry, predictions, events, audit log, incidents
  api/           FastAPI + server-sent events
  data/          MIT Supercloud baseline derivation
dashboard/       Streamlit operations view
portal/          React 19 + Tailwind 4 public portal
scripts/         demo.sh · kind-up.sh · watch.sh · fetch-supercloud.sh
```

**Stack:** Python 3.12 · LightGBM · scikit-learn · FastAPI · Kubernetes Python
client · Streamlit · React 19 · Vite · Tailwind 4 · SQLite

### Design decisions

- **LightGBM rather than deep learning.** The input is tabular telemetry with 67
  features. It trains in 3 minutes on CPU with no GPU required, and feature
  importances are directly inspectable.
- **Isotonic calibration.** The controller acts on a probability threshold, so
  "0.65" must genuinely mean 65%. A Brier score of 0.024 confirms it does.
- **Hysteresis and cooldown.** Draining a healthy GPU is worse than the failure
  being avoided, so two consecutive threshold breaches are required before any
  action is taken.
- **Rule-based controller and cost model, not reinforcement learning.** Every
  action must be explainable to an operator in a single sentence.
- **The incident narrator is never load-bearing.** A generative model writes the
  explanation; a deterministic template takes over if the API is unavailable, and
  every response is validated before display. The narrator explains — it never
  decides.

---

## Team

**Cortex Crew** — Daffodil International University

| Member | Role |
|---|---|
| **Md Kawsher Ahmed** | Team lead — ML model, controller, system integration |
| **Shafiur Rahman Shafim** | Infrastructure — telemetry, Kubernetes, deployment |
| **Arnob Kumar Paul** | Product — dashboard, web portal, design |

Mentor: Md. Abdul Hye Zebon, Department of Software Engineering, DIU

## Attribution

> Samsi, S., Weiss, M., Bestor, D., et al. "The MIT Supercloud Dataset."
> *2021 IEEE High Performance Extreme Computing Conference (HPEC)*, 2021.
> Licence: CC BY-NC-ND 4.0.
>
> Gupta, S. et al. "GPU Reliability in AI Clusters: A Study of Failure Modes and
> Effects." *Sarcouncil Journal of Engineering and Computer Sciences*, 2025.
>
> Meta. "The Llama 3 Herd of Models," 2024 — source of the 419-failure figure.

Released for evaluation as part of the AI Innovation Hackathon 2026.
