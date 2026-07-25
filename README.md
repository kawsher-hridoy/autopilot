# Autopilot — the self-healing GPU cluster

**Predicts a GPU failure ~100 seconds before it happens, then moves the running
job to a safe GPU automatically. No human involved.**

AI Innovation Hackathon 2026 · Daffodil International University
Team **Cortex Crew** · Track: AI for Cluster Intelligence (Predictive Operations)

> 🏆 **Judges:** the Final Round additional challenge task — *Safe Target Picker
> and Decision Auditor* — is complete. Jump to
> **[Final Round — Additional Challenge Task](#-final-round--additional-challenge-task)**
> for what was built, where each requirement lives in the code, and how to
> demonstrate both required cases.

---

## Quick start

No GPU required. Nothing to configure.

```bash
git clone https://github.com/kawsher-hridoy/autopilot.git
cd autopilot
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

# 🏆 Final Round — Additional Challenge Task

> **Task:** *Build a new module named "Safe Target Picker and Decision Auditor".
> It must sit on top of your existing predict and heal loop.*
>
> AI Innovation Hackathon 2026 · Final Round · Team Cortex Crew

**Status: complete.** All four required capabilities are built, wired into both
frontends, and demonstrable live. Everything lives in
[`autopilot/auditor/`](autopilot/auditor/) plus its integration points.

### The four requirements, and where each one lives

| # | Required | Implemented in | Verify it |
|---|---|---|---|
| **1** | **Target Scoring** — score every healthy GPU using free memory, current health and recent fault history. Pick the safest, not the first free one | [`auditor/scorer.py`](autopilot/auditor/scorer.py) | Portal → **Decision log** → *"all candidates considered"* |
| **2** | **Move or Wait Check** — compare the cost of moving now with the cost of waiting. Skip the move when the predicted loss is smaller | [`auditor/costmodel.py`](autopilot/auditor/costmodel.py) | Press **CHECKPOINT** then **INJECT FAULT** on the same GPU → card shows **HOLDING** |
| **3** | **Decision Log** — store the trigger, prediction score, chosen target and final result. Show as an audit table | [`store/db.py`](autopilot/store/db.py) → `GET /api/decisions` | Portal → **Decision log** panel |
| **4** | **False Alarm Report** — mark each prediction correct or false, show the rate on the dashboard | [`store/db.py`](autopilot/store/db.py) → `GET /api/false-alarms` | Portal → **False alarm report** panel |
| ✓ | *"Each log entry must carry one simple sentence that explains the action"* | both auditor modules | Every row in the Decision log |

---

## 1 · Target Scoring — pick the safest GPU

**The problem it fixes.** Before this task, the orchestrator chose a migration
target with `candidates[0]` — literally the first free GPU. That is the exact
weakness the task names, and it is a real one: moving a job onto a GPU that is
itself degrading causes a second failure minutes later, and the job pays the
migration cost twice.

**How it works.** Every healthy GPU is scored 0–100 from the three factors the
task specifies:

| Factor | Weight | Why this weight |
|---|---|---|
| Current health — `1 − P(fail)` | **45** | The failure mode we are avoiding. A wrong answer here defeats the whole purpose |
| Free memory | **35** | A job that does not fit will OOM on arrival — a different failure, but still a failure |
| Recent fault history | **20** | Informative but weakest: a GPU that failed once may since have been repaired |

Two shaping decisions worth noting:

- **Health is squared.** A candidate at 40% failure risk is not "60% as good" as
  a healthy one — it is much worse, because migrating onto it likely means
  migrating again. Squaring penalises the middle of the range harder than a
  linear term would.
- **Memory is a hard constraint.** Below the job's footprint plus a safety
  margin, a candidate is **disqualified outright** rather than penalised. No
  score should be able to outvote *"the job does not fit."*

**Output.** Every score carries a sentence, and the selection names the factor
that actually decided it — by comparing the winner's breakdown against the
runner-up's:

```
GPU-2 scored 88/100 — 11.2 GB free, failure risk 2%, no previous faults.
GPU-1 scored 62/100 — 13.7 GB free, failure risk 35%, 1 previous fault.
GPU-3 scored 60/100 —  5.9 GB free, failure risk 5%, 2 previous faults.

→ Chose GPU-2 (88/100) over GPU-1 (62/100) — lower failure risk.
```

Note that GPU-1 had **more free memory** and would have won a naive comparison.
*"GPU-2 scored 88"* is a fact; *"GPU-2 scored 88, ahead of GPU-1 at 62, because
of lower failure risk"* is an argument — and the task asks the system to justify
itself.

## 2 · Move or Wait — is migrating even worth it?

**The problem it fixes.** From the task: *"Every needless move costs real
training time."* A migration is not free — it costs a checkpoint, an eviction, a
reschedule and a resume, and the job makes no progress during that window. If the
job saved its progress five seconds ago, a failure would cost five seconds of
work, and moving costs more than that.

**How it works.** Both options are costed in the same unit — **GPU-seconds of
lost work** — so they compare directly:

```
cost of moving   = migration_duration × gpus_in_job
cost of waiting  = P(failure) × work_since_last_checkpoint × gpus_in_job
```

A migration only proceeds when waiting is at least **1.25×** more expensive. The
margin exists so marginal cases do not cause churn; at a ratio of exactly 1.0 we
would be acting on a coin flip.

**Why plain arithmetic and not a second model.** An operator has to be able to
check the decision, and *"the model decided"* is not an auditable answer. Every
term in that formula is a number that appears on screen.

**Why job width matters.** Multiplying by `gpus_in_job` reflects that
large-model training is *synchronous* — one dying GPU stalls all of them. On a
100-GPU job, the same 12 seconds of unsaved work is 1,200 GPU-seconds at risk,
not 12.

**Both outcomes, with the reasoning:**

```
Moving now — waiting risks 133 GPU-seconds of work, the migration costs 5.
Waiting is 28.9x more expensive.

Waiting — the migration would cost 5 GPU-seconds but only 1 GPU-second of work
is at risk (1s since the last checkpoint, 76% failure risk). Moving now would
lose more than it saves.
```

When the system holds, the GPU card turns blue and reads **HOLDING**, and the
cluster banner reads **AUTOPILOT HOLDING**.

## 3 · Decision Log — every action, reviewable

**What is stored.** The `audit_log` table gained the columns the task names:
`chosen_target`, `target_score`, `candidates`, `reason`, `outcome`. These are
**named columns**, not a JSON blob in an existing field, because the task asks for
an audit *table* — something that can be sorted, filtered and argued over.

Each entry records:

- **Trigger** — what fired the decision, and the prediction probability at that moment
- **Prediction score** — the calibrated `P(fail)` and the countdown
- **Chosen target** — which GPU won, its score, and every candidate considered
- **Final result** — what actually happened
- **One sentence** explaining the action

Available at `GET /api/decisions` and rendered as the **Decision log** panel in
the portal, where each row expands to show all candidates and their scores.

## 4 · False Alarm Report — how often the warning was wrong

**How predictions are judged.** A prediction is marked `correct` if the GPU was
genuinely degrading when we acted, and `false_alarm` if it was not. In synthetic
mode the ground truth is known, so it is used rather than assuming we were right.

**Pending predictions are excluded from the rate, not counted as correct.**
Counting them would flatter the number — and a system reporting a 0% false-alarm
rate is not being audited, it is being flattered.

**On our rate being non-zero.** Held-out precision is **0.87**, so a false-alarm
rate near **13%** is the expected result, not a defect. We display it. The cost
model is what limits the damage a false alarm can do: a needless move on a
recently-checkpointed job is declined rather than executed.

Available at `GET /api/false-alarms` and shown as the **False alarm report** panel
with correct / false / pending counts.

---

## Demonstrating both required cases

The task requires a run showing *"one fault where a safe target is chosen, and
one case where the system decides to wait."* Both are reproducible on command.

### Case A — a safe target is chosen

1. Click **INJECT FAULT** on GPU-0
2. Wait for the countdown, then the migration
3. Open the **Decision log** and expand *"all candidates considered"*

You will see every healthy GPU scored, the winner marked, and the reason naming
the deciding factor.

### Case B — the system decides to wait

1. Click **CHECKPOINT** on any GPU — this marks its job as having just saved
2. Click **INJECT FAULT** on that **same** GPU
3. Wait ~40 seconds

The card turns blue and reads **HOLDING** rather than migrating, and the reason
shows the arithmetic. The Decision log records it as **HELD**.

> If it migrates instead, the cost model was right to: too much time had passed
> since the checkpoint, so real work was at risk. Press **CHECKPOINT** again
> while the risk is climbing to see the hold. The check works in both directions
> — that is the point.

---

## Design choices and assumptions

Stated plainly, because several are the honest limits of the work.

1. **Migration takes ~4.6 seconds.** Measured on this stack (cordon → checkpoint
   → evict → schedule → resume). Against a real Kubernetes cluster it takes
   longer; the constant is one value in one file.
2. **Free VRAM is a proxy for capacity.** The incoming job's true footprint is
   unknown at decision time, so it is estimated from what the job currently
   occupies on the source GPU.
3. **A target replaces its current workload rather than stacking on it.** This is
   how Kubernetes rescheduling behaves, so the memory check is a headroom sanity
   check rather than a demand that the card be idle.
4. **Fault history is per-session** and resets with the cluster. A production
   build would persist it so a GPU with a bad history stays distrusted across
   restarts.
5. **A prior fault does not imply permanent unreliability** — hence 20 points
   rather than disqualification. The card may have been repaired.
6. **Verdict ground truth comes from the simulator.** On real hardware the
   counterfactual is unobservable: a GPU that was drained never gets the chance
   to fail. Honest labelling there needs a control group, which is future work.

### A bug this task surfaced

The first implementation required a candidate to have the job's **full** footprint
free. On a cluster where every GPU is already running something, that
disqualified every candidate and blocked all migrations:

```
No safe target for GPU-0 — only 7.0 GB free, the job needs 9.6 GB;
only 6.8 GB free, the job needs 9.6 GB. Escalating to an operator.
```

The system was behaving correctly given a wrong premise. The fix was assumption 3
above. Worth noting that **the auditor caught this itself**, in its own log, with
a sentence that explained the problem — which is the feature working.

### Use of AI tools

Per the evaluation criteria, stated openly:

- **AI coding assistants** were used during development for implementation and
  review. A review pass over the existing system found an evaluation flaw where
  the decision threshold was being tuned on the test set; fixing it *raised*
  precision from 0.85 to 0.87.
- **A generative model writes the post-heal incident report**, grounded strictly
  in measured values. It explains; it never decides.
- **The auditor's reason sentences are template-generated, not LLM-generated.**
  The task permits either. Templates were chosen because a template cannot fail
  mid-demo, cannot invent a number, and produces the same sentence every time —
  which is what an audit log requires.

### Integration

The new code is a self-contained package with no dependencies beyond the existing
data structures. The control engine calls it at a single decision point. Nothing
in the model, feature pipeline or telemetry layer changed.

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
