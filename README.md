# Autopilot — the self-healing GPU cluster

**Autopilot predicts a GPU failure about 100 seconds before it happens, then
moves the running job to a safe GPU by itself. No human involved.**

AI Innovation Hackathon 2026 · Daffodil International University
Team **Cortex Crew** · Track: AI for Cluster Intelligence (Predictive Operations)

> 🏆 **Judges:** the Final Round additional challenge task — *Safe Target Picker
> and Decision Auditor* — is complete. Jump to
> **[Final Round — Additional Challenge Task](#-final-round--additional-challenge-task)**
> for what was built, where each requirement lives in the code, and how to
> demonstrate both required cases.

---

### In one paragraph

Training a large AI model uses hundreds or thousands of GPUs locked together as
one machine. If a single GPU dies, all of them stop and the job restarts from its
last save point — hours of work, gone. Today's monitoring tools only report the
death *after* it happens. But GPUs almost never die instantly: their temperature,
memory-error rate and clock speeds drift for a minute or more first. Autopilot
learns that drift. It reads 12 hardware sensors from every GPU every 2 seconds,
feeds their *trends* to a machine-learning model that outputs a live countdown
(*"GPU-0 fails in ~87 seconds"*), decides whether moving the job is actually worth
the cost, picks the safest GPU to move it to, and performs the migration through
Kubernetes — all before the failure occurs.

**You can run the whole thing on a laptop with no GPU.** See
[Quick start](#3-quick-start).

---

## Contents

| | Section | For |
|---|---|---|
| 1 | [The problem](#1-the-problem) | Everyone |
| 2 | [What Autopilot does](#2-what-autopilot-does) | Everyone |
| 3 | [Quick start](#3-quick-start) | Anyone running it |
| 4 | [What you see when it runs](#4-what-you-see-when-it-runs) | Anyone running it |
| 5 | [Results](#5-results) | Evaluators |
| 6 | [🏆 Final Round — Additional Challenge Task](#-final-round--additional-challenge-task) | **Judges** |
| 7 | [How it works, in detail](#7-how-it-works-in-detail) | Engineers |
| 8 | [What is real, and what is simulated](#8-what-is-real-and-what-is-simulated) | Evaluators |
| 9 | [Testing and verifying](#9-testing-and-verifying) | Anyone checking claims |
| 10 | [Configuration and deployment](#10-configuration-and-deployment) | Operators |
| 11 | [API reference](#11-api-reference) | Integrators |
| 12 | [Repository map](#12-repository-map) | Engineers |
| 13 | [Glossary](#13-glossary) | **Read this if any term above was unfamiliar** |
| 14 | [Questions we expect](#14-questions-we-expect) | Everyone |
| 15 | [Team and attribution](#15-team-and-attribution) | — |

Every acronym in this document — DCGM, ECC, XID, cordon, MTTR, Brier — is defined
in plain English in the [Glossary](#13-glossary).

---

## 1. The problem

### For anyone

Imagine 16,000 people carrying one enormous table together. Everyone must step at
exactly the same moment. If one person trips, **everybody** has to stop, walk back
to the last spot they all remember, and start again.

That is what training a large AI model looks like. The people are GPUs. The
tripping is hardware failure. And at that scale, someone trips constantly.

When Meta trained Llama 3 on **16,384 GPUs**, they recorded **419 unexpected
failures in 54 days** — one every three hours. About 59% were GPU-related.

The obvious question: *why not catch the person before they fall?* Right now,
nobody does. The industry's tools shout **"someone fell!"** — never **"someone is
about to."**

### For engineers

Large-scale training is **synchronous**: every step is an all-reduce across the
whole job, so one degraded rank stalls the entire collective. The recovery path is
a rollback to the last checkpoint, which discards work for *every* GPU in the job,
not just the failed one.

Existing tooling is **reactive by construction**:

| Tool | What it reports | When |
|---|---|---|
| DCGM health checks | GPU is unhealthy | After the fault is already fatal |
| XID error alerts | The driver logged a fatal error | ~24 s before the job dies |
| Prometheus threshold rules | A sensor crossed a fixed line | Only if the fault crosses that exact line |

But GPUs rarely die silently. Corrected memory errors climb, memory temperature
pulls away from core temperature, clocks drift, power draw becomes unstable —
for a minute or more beforehand. **That early-warning window is thrown away**,
because a static threshold cannot see a trend. It only sees a level.

Autopilot's entire thesis is that **the trend is the signal**.

---

## 2. What Autopilot does

A closed loop, running continuously, every 2 seconds:

```
   ┌──────────┐   ┌───────────┐   ┌──────────┐   ┌────────────┐
   │  WATCH   │──▶│  PREDICT  │──▶│  DECIDE  │──▶│    HEAL    │
   ├──────────┤   ├───────────┤   ├──────────┤   ├────────────┤
   │ 12 DCGM  │   │ LightGBM  │   │ auditor  │   │ Kubernetes │
   │ sensors  │   │ countdown │   │ + policy │   │ cordon,    │
   │ per GPU  │   │ P(fail)   │   │ move or  │   │ evict,     │
   │ every 2s │   │ in ≤90s   │   │ wait?    │   │ reschedule │
   └──────────┘   └───────────┘   └──────────┘   └────────────┘
        │                                              │
        └──────────────── every 2 seconds ─────────────┘
```

1. **Watch** — read 12 GPU vitals every 2 seconds via NVIDIA DCGM
   ([which 12](#the-12-signals)).
2. **Predict** — a calibrated LightGBM model reads the *trend* of those vitals
   ([67 features](#the-67-features): lag, slope, volatility, acceleration) and
   emits a live countdown — *"GPU-0 fails in ~87 seconds."*
3. **Decide** — score every healthy GPU, pick the safest, and verify that moving
   is worth more than it costs ([the auditor](#-final-round--additional-challenge-task)).
4. **Heal** — cordon the dying GPU, checkpoint the job, evict it, and reschedule
   onto healthy hardware. Training continues.

Most monitoring projects stop at step 2 and raise a warning. **This one acts.**

### One incident, second by second

This is what a real run looks like. Times are from injection.

| Time | What happens inside | What you see on screen |
|---|---|---|
| `+0s` | Fault injected into GPU-0 | Red banner: **fault injected into GPU-0** |
| `+0–40s` | Degradation begins. Corrected ECC errors tick up, memory temp starts pulling away from core temp. Still below every static threshold | Nothing obvious. Numbers creep |
| `~+40s` | The *rate of change* becomes distinctive. Model probability crosses the decision threshold | Risk bar turns amber, then red |
| `~+45s` | Second consecutive breach — hysteresis satisfied, the controller is allowed to act | Card reads **AT RISK**, countdown appears: *fails in ~68s* |
| `~+46s` | **Cost check:** is moving worth it? Compares migration cost against work at risk | Decision log gains an entry |
| `~+46s` | **Target scoring:** every healthy GPU scored 0–100, safest wins | *"Chose GPU-2 (88/100) over GPU-1 (62/100) — lower failure risk"* |
| `~+47s` | Cordon GPU-0 → checkpoint → evict → reschedule on GPU-2 | Card reads **DRAINING** (amber) |
| `~+52s` | Job running on the new GPU | Green banner: **HEALED**. Card shows *job migrated · zero work lost* |
| `~+55s` | Incident report written and delivered | Blue banner: **incident report sent to admin** |
| — | Failure would have occurred around here | It never does |

The gap at `+0–40s` is the whole point: it is time that today's tools do not have.

---

## 3. Quick start

**No GPU required. No cluster required. Nothing to configure.** The default mode
runs a physics-based GPU simulator on your laptop.

### Prerequisites

| Needed | Version | Check with | If missing |
|---|---|---|---|
| Python | 3.11+ | `python3 --version` | [python.org](https://www.python.org/downloads/) |
| `uv` | any | `uv --version` | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Node + `bun` *(portal only)* | Node 18+ | `bun --version` | `curl -fsSL https://bun.sh/install \| bash` |

No `uv` or `bun`? Expand **Manual setup** below — plain `venv`, `pip` and `npm`
work fine.

### Three commands

```bash
git clone https://github.com/kawsher-hridoy/autopilot.git
cd autopilot

make install     # ~2 min — creates .venv, installs Python deps + portal deps
make demo        # starts all three services and prints the URLs
```

Then open **<http://localhost:5173>** and click **INJECT FAULT** on any GPU card.

> **Nothing else to download.** The trained model (`models/failure_model.joblib`)
> and the dataset sample it is grounded in (`data/supercloud/`) are both
> committed, so `make demo` starts immediately and the Model Quality panel is
> populated on first load.
>
> Training data is *generated*, not stored — `make train` synthesises 520
> episodes from fixed seeds and retrains in ~2-3 min on CPU. Run it if you want
> to reproduce [Results](#5-results) yourself; you do not need it to run the
> demo. If you ever delete the model, `make demo` retrains on demand.

### The three services, and which one to look at

| Service | URL | What it is | Look here if you are… |
|---|---|---|---|
| **Public portal** | <http://localhost:5173> | React app. The demo screen — GPU cards, live banners, decision log | …watching the demo. **Start here** |
| Operations dashboard | <http://localhost:8501> | Streamlit. Dense operator view — raw telemetry charts, audit tables, model internals | …inspecting the data behind a decision |
| API + docs | <http://localhost:8000/docs> | FastAPI with interactive Swagger UI | …integrating, or driving the demo by script |

All three read the same backend. The portal is the story; the dashboard is the
evidence.

### Other useful commands

```bash
make help        # list every target
make verify      # end-to-end proof in ~90 s, printed as text (no browser needed)
make watch       # live cluster state in the terminal
make api         # API only        (:8000)
make dashboard   # Streamlit only  (:8501)
make portal      # React portal    (:5173)
make kind        # spin up a real 4-node Kubernetes cluster
make clean       # delete the local database and caches
```

<details>
<summary><b>No <code>make</code>, <code>uv</code> or <code>bun</code>? Manual setup</b></summary>

**Requires:** Python 3.11+, Node 18+ (portal only).

```bash
# 1 — Python environment
python3 -m venv .venv
.venv/bin/pip install -e .

# 2 — Optional: retrain the failure model (~2-3 min, CPU only).
#     A trained model already ships in models/ — skip unless you want to
#     reproduce it, or you deleted it.
.venv/bin/python -m autopilot.model.train

# 3 — Backend API
.venv/bin/uvicorn autopilot.api.server:app --host 0.0.0.0 --port 8000

# 4 — Operations dashboard (second terminal)
.venv/bin/streamlit run dashboard/app.py --server.port 8501

# 5 — Public portal (third terminal)
cd portal && npm install && npm run dev
```

Note: `scripts/demo.sh` expects `.venv/` to exist, so create it with the name
above.
</details>

<details>
<summary><b>Troubleshooting</b></summary>

| Symptom | Cause | Fix |
|---|---|---|
| Cards say *"collecting telemetry…"* and never change | Normal for the first ~15–30 s — the model needs a trailing window of history before a trend exists | Wait. A progress bar fills |
| **INJECT FAULT** button is not visible | The button only renders on a GPU that is `healthy` **and** finished warming up | Wait for warm-up, or press **Reset** |
| Portal loads but every value is blank | The API on :8000 is not running or not reachable | Check <http://localhost:8000/health>. Look at `.run/api.log` |
| `make demo` exits with *"No venv"* | `make install` did not complete | Re-run `make install`, or use the manual setup above |
| `Address already in use` | Ports 8000 / 8501 / 5173 are taken by an older run | `pkill -f uvicorn` and `pkill -f streamlit`, then retry. The ports are fixed in the `Makefile` if you need to change them |
| *"Skipping portal"* during `make demo` | `portal/node_modules` is missing | `cd portal && bun install` (or `npm install`) |
| No model found | `models/failure_model.joblib` was deleted — it ships with the repo | `make train`, or just re-run `make demo` — it trains on demand |
| `ModuleNotFoundError` after `make install` | A different virtualenv was active in your shell and captured the install | `deactivate`, then `make install` again. The `Makefile` pins `VIRTUAL_ENV` to guard against this |
| A fault was injected but nothing happened after 2 min | The cost model may have **declined** the move on purpose | Open the decision log — a `HELD` entry with its arithmetic is a correct outcome, not a bug |
| Incident reports look templated, not AI-written | `AUTOPILOT_NARRATOR_API_KEY` is unset | Expected and safe — see [Configuration](#configuration). The template is always accurate |

Logs for every service live in `.run/` after `make demo`: `api.log`,
`dashboard.log`, `portal.log`.
</details>

---

## 4. What you see when it runs

### The portal, top to bottom

```
┌──────────────────────────────────────────────────────────────────────────┐
│  🛰  AUTOPILOT          ● CLUSTER HEALTHY      SYNTHETIC · SIMULATED     │  ← mode badges, never hidden
├──────────────────────────────────────────────────────────────────────────┤
│  healed 3   ·   mean MTTR 12.4s   ·   mean lead 98s   ·   75 GPU-h saved │  ← cumulative impact
├──────────────────────────────────────────────────────────────────────────┤
│  ┌────────────┐ ┌────────────┐ ┌────────────┐ ┌────────────┐             │
│  │ GPU-0      │ │ GPU-1      │ │ GPU-2      │ │ GPU-3      │             │  ← one card per GPU
│  │    AT RISK │ │    HEALTHY │ │    HEALTHY │ │    HEALTHY │             │
│  │            │ │            │ │            │ │            │             │
│  │ risk   82% │ │ risk    3% │ │ risk    2% │ │ risk    4% │             │
│  │ ██████████ │ │ █          │ │ █          │ │ █          │             │
│  │            │ │            │ │            │ │            │             │
│  │ fails in   │ │            │ │            │ │            │             │
│  │    ~68s    │ │            │ │            │ │            │             │  ← the countdown
│  │            │ │            │ │            │ │            │             │
│  │ core   91°C│ │ core   68°C│ │ core   67°C│ │ core   69°C│             │
│  │ mem    97°C│ │ mem    74°C│ │ mem    73°C│ │ mem    75°C│             │
│  │ power 203W │ │ power 182W │ │ power 179W │ │ power 184W │             │
│  │            │ │            │ │            │ │            │             │
│  │ ECC corr 47│ │ ECC corr  1│ │ ECC corr  0│ │ ECC corr  2│             │
│  │ uncorr    0│ │ uncorr    0│ │ uncorr    0│ │ uncorr    0│             │
│  │            │ │            │ │            │ │            │             │
│  │ ▶ llm-tr-0 │ │ ▶ llm-tr-1 │ │ ▶ llm-tr-2 │ │ ▶ llm-tr-3 │             │
│  │ [CHECKPT]  │ │ [CHECKPT]  │ │ [CHECKPT]  │ │ [CHECKPT]  │             │
│  │            │ │  [INJECT]  │ │  [INJECT]  │ │  [INJECT]  │             │  ← only on healthy GPUs
│  └────────────┘ └────────────┘ └────────────┘ └────────────┘             │
├──────────────────────────────────────────────────────────────────────────┤
│  Pipeline: WATCH ─▶ PREDICT ─▶ DECIDE ─▶ HEAL     (stage lights up live)  │
│  Charts:   failure probability · temperature · ECC rate, per GPU          │
│  Decision log · False alarm report · Event log · Incidents · Model quality│
└──────────────────────────────────────────────────────────────────────────┘
```

### The six GPU states

| Badge | Colour | Means |
|---|---|---|
| **HEALTHY** | green | Below threshold. Running its job normally |
| **AT RISK** | red, pulsing | Model probability crossed the threshold. Countdown is live |
| **HOLDING** | blue | Predicted to fail — but the cost model decided **not** to move. The reason is shown |
| **DRAINING** | amber | Migration in progress: cordon → checkpoint → evict → reschedule |
| **HEALED** | green | Job successfully moved. *"zero work lost"* |
| **FAILED** | grey | The GPU died before anything could be done (only reachable if the controller is disabled) |

The cluster banner above the cards mirrors this: **CLUSTER HEALTHY** →
**AUTOPILOT HEALING** → **AUTOPILOT HOLDING** → **CLUSTER DEGRADED**.

### The three banners

These appear across the top and are the things to watch during a demo:

| Banner | Colour | Fires when |
|---|---|---|
| **fault injected into GPU-*n*** | red | You press INJECT FAULT — confirms the injection actually landed |
| **HEALED — job migrated to GPU-*n*** | green | The migration completed |
| **incident report sent to admin** | blue | The written incident report was generated and delivered |

### Running the demo

1. Open <http://localhost:5173>. Wait ~15–30 s for the risk bars to appear — the
   model needs a window of history before a trend exists.
2. Click **INJECT FAULT** on GPU-0. A red banner confirms it.
3. Nothing visibly changes for ~40 s while the fault ramps. Then the risk bar
   climbs and a countdown appears.
4. Autopilot scores the healthy GPUs, cordons GPU-0, migrates the job → green
   **HEALED** banner, then a blue **incident report sent** banner.
5. Press **Reset**. It is repeatable on command, as many times as you like.

**To see it decline to move:** press **CHECKPOINT** on a GPU, then **INJECT
FAULT** on that same GPU. With almost no work at risk it goes to **HOLDING** and
shows the arithmetic behind its refusal. Full walkthrough:
[Demonstrating both required cases](#demonstrating-both-required-cases).

---

## 5. Results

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

**How to read this table.** *Caught* is the share of failures the rule detected at
all. *Lead time* is how long before death it fired. A rule can have perfect
precision and still be useless if it fires too late to act on.

**The key comparison:** XID errors — the signal NVIDIA's own tooling alerts on —
catch every failure, but only **24 seconds** before death. That is not enough time
to checkpoint and migrate a job. Autopilot catches the same failures **100 seconds**
ahead, which is.

> Existing tools hand you an obituary. Autopilot hands you a head start.

Supporting metrics: F1 0.90 · PR-AUC 0.94 · Brier 0.024 (well calibrated) ·
lead time p10–p90 76–130 s. Train precision 0.93 vs test 0.87 — the gap is small,
so the model is not overfit.

The model that produced these numbers is committed, and `models/metrics.json`
holds the full evaluation. Reproduce all of it with `make train` — the seeds are
fixed, so the numbers are the numbers. Why this evaluation is trustworthy:
[Why the evaluation holds up](#why-the-evaluation-holds-up).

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

## 7. How it works, in detail

### The 12 signals

Every 2 seconds, each GPU reports these. The field names are **real DCGM
identifiers**, so the same code consumes a simulator and a live `dcgm-exporter`
without modification.

| DCGM field | Unit | What it is | Why it matters for failure |
|---|---|---|---|
| `DCGM_FI_DEV_GPU_TEMP` | °C | Core temperature | Cards throttle near 83 °C; sustained heat degrades silicon |
| `DCGM_FI_DEV_MEMORY_TEMP` | °C | Memory (HBM/GDDR) temperature | **Memory pulling away from core is the ECC signature** |
| `DCGM_FI_DEV_POWER_USAGE` | W | Board power draw | Instability shows up as variance before it shows up as a level |
| `DCGM_FI_DEV_SM_CLOCK` | MHz | Compute clock | Drops when throttling or when power delivery falters |
| `DCGM_FI_DEV_MEM_CLOCK` | MHz | Memory clock | Same, for the memory subsystem |
| `DCGM_FI_DEV_GPU_UTIL` | % | Compute utilisation | Context: separates a real fault from a workload change |
| `DCGM_FI_DEV_MEM_COPY_UTIL` | % | Memory-bandwidth utilisation | Same |
| `DCGM_FI_DEV_FB_USED` | MiB | Framebuffer (VRAM) in use | Drives the memory term in target scoring |
| `DCGM_FI_DEV_ECC_SBE_VOL_TOTAL` | count | Single-bit errors — **corrected** | Common and survivable. **Their acceleration is the earliest warning** |
| `DCGM_FI_DEV_ECC_DBE_VOL_TOTAL` | count | Double-bit errors — **uncorrectable** | Fatal, and *late*. By the time this moves, the job is already dying |
| `DCGM_FI_DEV_PCIE_REPLAY_COUNTER` | count | PCIe retransmissions | Link instability |
| `DCGM_FI_DEV_XID_ERRORS` | count | Driver-level fatal errors | What NVIDIA's tooling alerts on — ~24 s of warning |

The distinction between the last four and the first eight matters: they are
**monotonic counters**, so their raw value says more about uptime than health.
They are differentiated into per-second rates before use.

### The 67 features

Raw values do not predict failure. A GPU at 78 °C might be perfectly healthy or
ten seconds from death; what separates them is whether that temperature is flat
or climbing, and how fast. So over a trailing **30-second window** (15 samples),
each signal becomes five numbers:

| Suffix | Meaning | What it catches |
|---|---|---|
| `_now` | Current value | What a threshold rule would use — and all it would use |
| `_delta` | Change across the window | Direction of travel |
| `_slope` | Least-squares slope per second | The trend itself |
| `_std` | Volatility | Instability appears here before the mean moves |
| `_accel` | Change in slope between window halves | Curvature — *is the trend steepening?* |

The arithmetic:

```
  8 gauge signals   × 5 statistics                = 40
  4 counter signals × (5 statistics + 1 total)    = 24
  3 domain composites                             =  3
                                                    ──
                                                    67 features
```

The three composites encode domain knowledge a tree cannot easily discover on its
own:

| Composite | Formula | Signature it captures |
|---|---|---|
| `mem_core_temp_gap` | memory temp − core temp | Memory failing *ahead of* the core — the ECC pattern |
| `clock_power_ratio` | SM clock ÷ power draw | MHz per watt collapsing = throttling or power instability |
| `thermal_headroom` | 83 − core temp | Distance to the throttle point |

The same `FeatureExtractor` class serves both offline training and live scoring,
so **train/serve skew is structurally impossible**.

### The model

| | |
|---|---|
| Algorithm | LightGBM (gradient-boosted trees) |
| Target | `P(this GPU fails within the next 90 seconds)` |
| Calibration | Isotonic regression — so "0.65" genuinely means 65% |
| Training data | 520 simulated episodes: 260 healthy, 260 faulty |
| Split | **By whole episode**, never by row — 70% train / 30% test, then 25% of train carved off as validation |
| Threshold | Chosen **on validation**: the lowest threshold still holding precision ≥ 0.85, then maximum recall among those |
| Training cost | ~2–3 minutes, CPU only, no GPU required |

**What an "episode" is.** One simulated GPU's life, start to finish: a warm-up
period of 60–140 s at healthy baselines, then either nothing (a healthy episode,
200–340 s long, containing benign anomalies) or a fault injected at a randomised
moment followed by 260 s of degradation. Each 2-second sample inside an episode is
labelled `1` if failure occurs within 90 s, `0` otherwise.

**Why the split is by episode.** Two samples 2 seconds apart from the same GPU are
nearly identical. A random row-wise split puts near-copies on both sides and
produces meaningless ~0.99 scores. Whole episodes go to one side or the other.

**Why healthy episodes contain benign anomalies.** Real healthy GPUs also throw
thermal spikes, workload phase changes and error bursts that look alarming and
never lead to failure. Without them in the negative class, the task collapses to
*"did anything move?"* and any threshold scores perfectly.

**Fault modes and their mix.** Three modes are simulated —
`ecc_memory`, `thermal_runaway`, `power_instability` — sampled at **25% / 44% /
31%**. Those weights come from a published field study of 1,250 GPUs, not from a
uniform guess. See [Data provenance](#data-provenance).

### The controller

Prediction alone is not enough; acting on every spike would be worse than not
acting at all. The policy layer:

| Guard | Value | Why |
|---|---|---|
| Decision threshold | selected on validation | Below it, nothing happens |
| **Hysteresis** | 2 consecutive breaches | A single noisy sample must never drain a healthy GPU |
| **Cooldown** | 60 s per GPU | Prevents action storms on the same card |
| **Cost check** | ratio ≥ 1.25 | Moving must be clearly better than waiting |
| **Target scoring** | 0–100 | The destination must itself be safe |
| Control mode | `autonomous` \| `recommend_only` | `recommend_only` requires a human to approve every drain |

If no candidate qualifies, the system **escalates to an operator** rather than
guessing — visible in the log as *"no healthy GPU available to migrate onto."*

### The heal

| Step | Simulated orchestrator | Kubernetes orchestrator |
|---|---|---|
| 1. Cordon | Mark unschedulable in memory | `kubectl cordon` equivalent — patch `spec.unschedulable` |
| 2. Checkpoint | Record checkpoint time | Record checkpoint time |
| 3. Evict | Remove job from GPU | **Eviction API** on the pod |
| 4. Reschedule | Place on chosen GPU | New Job with node affinity — required *"is a GPU node"*, preferred *"is the chosen node"* |
| 5. Confirm | Job state → running | Poll until the named job's pod reaches `Running` |

The Kubernetes path is real. Verified with `kubectl`: the evicted pod enters
`Terminating` on the cordoned node while a replacement reaches `Running` on
another.

---

## 8. What is real, and what is simulated

Hackathon projects invite exactly one question — *how much of this is a demo?*
The answer is on screen at all times, in two badges the UI never hides.

| Layer | Default (`synthetic`) | With real hardware (`dcgm`) |
|---|---|---|
| Telemetry | Fault-physics simulator | Real `dcgm-exporter` → Prometheus |
| Fault injection | Simulated degradation curve | `dcgmi test --inject -f 319` |
| Feature pipeline | **identical** | **identical** |
| Model | **identical** | **identical** |
| Controller & auditor | **identical** | **identical** |
| Orchestration | In-memory scheduler | **Real Kubernetes** cordon/evict/reschedule |

The seam is a single environment variable. Four of the six layers are the *same
code object* on both paths — not a parallel implementation.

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

**Check it yourself — the evidence is in the repo.** The four Supercloud job
traces (3.7 MB, 74,201 readings) are committed under `data/supercloud/`, along
with the derived summary in `data/supercloud_profile.json` and the attribution
and licence in [`data/supercloud/README.md`](data/supercloud/README.md). Nothing
to download.

```bash
python -m autopilot.data.supercloud   # re-derives the baselines from the CSVs
```

That rewrites `data/supercloud_profile.json`; diff it against the committed copy
to confirm the numbers quoted above come out of the data.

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

## 9. Testing and verifying

### End-to-end verification, no browser needed

```bash
make verify
```

Runs the real engine, the real trained model and a real migration in ~90 seconds,
printing the full sequence as text:

```
================================================================
  AUTOPILOT — end-to-end verification
================================================================

  Cluster: 4 GPUs, job 'llm-train-gpu0' on GPU-0
  Warming up feature windows…
  ✓ Telemetry flowing, model scoring live

  Injecting ECC memory fault into GPU-0…
  ✓ DETECTED at +47s — P=0.79, countdown ~68s
  ✓ HEALED at +59s
  ✓ GPU-0 drained: True
  ✓ Job 'llm-train-gpu0' now on GPU-1 (state=running)

----------------------------------------------------------------
  Lead time (predicted)   ~68s
  Detection latency       47.0s after injection
  MTTR (detect → healed)  12.0s
  Peak probability        0.79
  Audit log entries       3
  GPU-hours saved         25.0

================================================================
  ✓ PASS — predicted, decided, and healed autonomously in 12.0s
================================================================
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
static-rule comparison table from [Results](#5-results). Seeds are fixed
(`42` for generation, `7` and `17` for the splits), so the output is
deterministic — two runs on the same machine produce byte-identical metrics.

It overwrites `models/failure_model.joblib` and `models/metrics.json`, both of
which are committed. Retraining should reproduce the committed values exactly:

```
threshold 0.67 · precision 0.8745 · recall 0.9354 · F1 0.9039
PR-AUC 0.9369 · Brier 0.0244 · lead median 100.4 s · 75/75 caught
```

`git diff models/metrics.json` afterwards is the cleanest check that the numbers
quoted in this README came out of this code.

### Driving it from the command line

Everything the UI does is an HTTP call, so the whole demo scripts cleanly:

```bash
curl -s localhost:8000/health | jq
curl -s -X POST localhost:8000/api/inject -H 'content-type: application/json' \
     -d '{"gpu_id": 0, "mode": "ecc_memory"}'
watch -n2 "curl -s localhost:8000/api/state | jq '.gpus[] | {gpu_id, status, p: .prediction.probability}'"
curl -s localhost:8000/api/decisions | jq '.[0]'
curl -s -X POST localhost:8000/api/reset
```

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
Prometheus. Container platforms without systemd cannot perform fault injection,
which is why a plain cloud container will not work for this path.

```bash
export AUTOPILOT_TELEMETRY_SOURCE=dcgm
export AUTOPILOT_ORCHESTRATOR=kubernetes
export AUTOPILOT_PROMETHEUS_URL=http://your-prometheus:9090
make demo
```

---

## 10. Configuration and deployment

### Configuration

All configuration is environment-driven. Copy `.env.example` to `.env`.

| Variable | Default | Purpose |
|---|---|---|
| `AUTOPILOT_TELEMETRY_SOURCE` | `synthetic` | `dcgm` for real hardware |
| `AUTOPILOT_ORCHESTRATOR` | `simulated` | `kubernetes` for real cluster actions |
| `AUTOPILOT_CONTROL_MODE` | `autonomous` | `recommend_only` requires human approval before every drain |
| `AUTOPILOT_GPU_COUNT` | `4` | Number of GPUs in the cluster |
| `AUTOPILOT_SAMPLE_INTERVAL_S` | `2.0` | Telemetry and scoring cadence |
| `AUTOPILOT_HORIZON_S` | `90.0` | Prediction horizon — *fails within N seconds* |
| `AUTOPILOT_FEATURE_WINDOW_S` | `30.0` | Trailing window for trend features |
| `AUTOPILOT_DECISION_THRESHOLD` | `0.60` | Fallback only — the trained model ships its own threshold, chosen on validation |
| `AUTOPILOT_CONSECUTIVE_HITS_REQUIRED` | `2` | Hysteresis |
| `AUTOPILOT_ACTION_COOLDOWN_S` | `60.0` | Minimum gap between actions on one GPU |
| `AUTOPILOT_PROMETHEUS_URL` | `http://localhost:9090` | Where `dcgm-exporter` is scraped |
| `AUTOPILOT_K8S_NAMESPACE` | `autopilot` | Namespace for workload jobs |
| `AUTOPILOT_NARRATOR_ENABLED` | `true` | Written incident reports |
| `AUTOPILOT_NARRATOR_API_KEY` | *unset* | Anthropic API key for incident reports. Without it, a deterministic template is used — always accurate, never a demo risk |

The narrator key is deliberately **not** the ambient `ANTHROPIC_API_KEY`: in
development environments that variable often points at tooling credentials that
are not meant to serve application traffic.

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
state, so multiple workers would each run their own independent loop and fight
each other.

For a real cluster, deploy the controller as a Kubernetes Deployment using the
`autopilot-controller` ServiceAccount created by `scripts/kind-up.sh`, which
grants only the verbs the heal loop needs (`get`/`list`/`watch`/`patch` on nodes,
plus `pods/eviction`).

---

## 11. API reference

Interactive docs at <http://localhost:8000/docs> once running.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness and active modes |
| `GET` | `/api/state` | Full cluster state — the primary polling endpoint |
| `GET` | `/api/stream` | Server-sent events for live push updates |
| `GET` | `/api/gpus/{gpu_id}/history` | Time series for one GPU |
| `GET` | `/api/decisions` | Decision log — the audit table |
| `GET` | `/api/false-alarms` | False-alarm rate and counts |
| `GET` | `/api/metrics` | Held-out model evaluation, including baselines |
| `GET` | `/api/events` | Event log |
| `GET` | `/api/audit` | Raw audit log |
| `GET` | `/api/incidents` | Incidents with written reports |
| `GET` | `/api/impact` | Cumulative impact metrics |
| `POST` | `/api/inject` | Trigger a fault — `{"gpu_id": 0, "mode": "ecc_memory"}` |
| `POST` | `/api/checkpoint` | Mark a job as just-saved — `{"gpu_id": 0}` |
| `POST` | `/api/approve/{gpu_id}` | Approve a pending drain (`recommend_only` mode) |
| `POST` | `/api/mode` | Switch control mode |
| `POST` | `/api/reset` | Return the cluster to healthy |

Fault modes: `ecc_memory`, `thermal_runaway`, `power_instability`.

---

## 12. Repository map

```
autopilot/
  config.py        every mode switch and tunable, in one place
  telemetry/       base.py       — the GpuSample contract + TelemetrySource ABC
                   synthetic.py  — fault-physics simulator
                   dcgm.py       — real dcgm-exporter via Prometheus
  features/        pipeline.py   — 67 trend features: now · delta · slope · std · accel
  model/           dataset.py    — episode generation, episode-wise splitting
                   train.py      — LightGBM + isotonic calibration + threshold selection
                   scorer.py     — live inference
                   baseline.py   — the static-rule comparison table
  auditor/         scorer.py     — safe target selection      ← Final Round task
                   costmodel.py  — move-or-wait arithmetic    ← Final Round task
  controller/      policy.py     — hysteresis + cooldown
                   engine.py     — the watch/predict/decide/heal loop
  orchestrator/    base.py       — the Orchestrator ABC
                   simulated.py  — in-memory placement
                   kubernetes.py — real cordon/evict/reschedule
  narrator/        reporter.py   — grounded incident reports + deterministic fallback
  store/           db.py         — SQLite: telemetry, predictions, events, audit, incidents
  api/             server.py     — FastAPI + server-sent events
  data/            supercloud.py — MIT Supercloud baseline derivation
  verify.py        the end-to-end proof run by `make verify`

dashboard/         app.py        — Streamlit operations view
portal/src/        App.tsx · hooks.ts · types.ts
                   components/   GpuCard · Pipeline · Charts · Auditor · Logs · ModelQuality
scripts/           demo.sh · kind-up.sh · watch.sh · fetch-supercloud.sh

models/            failure_model.joblib — the trained model, committed
                   metrics.json         — its full held-out evaluation
data/supercloud/   4 MIT Supercloud job traces (74,201 readings) + licence
data/              supercloud_profile.json — baselines derived from those traces
```

`models/` and `data/` are committed on purpose: the model so `make demo` starts
without waiting for training, the traces so the provenance claims in
[Data provenance](#data-provenance) can be checked offline. The SQLite database
is *not* committed — it is created on first run.

**Stack:** Python 3.12 · LightGBM · scikit-learn · FastAPI · Kubernetes Python
client · Streamlit · React 19 · Vite · Tailwind 4 · SQLite

### Design decisions

- **LightGBM rather than deep learning.** The input is tabular telemetry with 67
  features. It trains in minutes on CPU with no GPU required, and feature
  importances are directly inspectable — which matters when an operator asks
  *why*.
- **Isotonic calibration.** The controller acts on a probability threshold, so
  "0.65" must genuinely mean 65%. A Brier score of 0.024 confirms it does.
- **Hysteresis and cooldown.** Draining a healthy GPU is worse than the failure
  being avoided, so two consecutive threshold breaches are required before any
  action is taken.
- **Rule-based controller and cost model, not reinforcement learning.** Every
  action must be explainable to an operator in a single sentence. *"The model
  decided"* is not an auditable answer.
- **An abstract base class at each hardware boundary.** `TelemetrySource` and
  `Orchestrator` are ABCs with two implementations each. That is what makes the
  simulator and the real cluster genuinely the same system.
- **The incident narrator is never load-bearing.** A generative model writes the
  explanation; a deterministic template takes over if the API is unavailable, and
  every response is validated before display. The narrator explains — it never
  decides.

---

## 13. Glossary

Everything in this README, in plain English.

**Hardware and monitoring**

| Term | Meaning |
|---|---|
| **GPU** | Graphics Processing Unit — the chip that does the maths for AI training |
| **DCGM** | *Data Center GPU Manager*. NVIDIA's official tool for reading GPU health sensors. Autopilot's field names come straight from it |
| **`dcgm-exporter`** | A service that publishes DCGM readings so Prometheus can collect them |
| **Prometheus** | The standard open-source system for storing time-series metrics |
| **ECC** | *Error-Correcting Code* — memory that can detect and fix bit errors |
| **SBE** | *Single-Bit Error*. Corrected automatically. Common, survivable — **but their acceleration is the earliest warning of memory failure** |
| **DBE** | *Double-Bit Error*. **Uncorrectable and fatal.** Arrives late: by then the job is already dying |
| **XID** | An NVIDIA driver error code for a fatal GPU event. What most alerting is built on — and it fires ~24 s before death |
| **HBM** | *High Bandwidth Memory* — the fast memory stacked next to the GPU die |
| **VRAM / framebuffer** | The GPU's own memory. A job that does not fit in it crashes on arrival |
| **Throttling** | The GPU slowing itself down to avoid overheating, typically near 83 °C |

**Cluster operations**

| Term | Meaning |
|---|---|
| **Kubernetes / k8s** | The standard system for running workloads across many machines |
| **Node** | One machine in a cluster. Here, one GPU maps to one node |
| **Cordon** | Mark a node *"do not put new work here."* Existing work keeps running |
| **Drain** | Cordon, then move the existing work off |
| **Evict** | Ask Kubernetes to stop a specific pod, politely and through the proper API |
| **Reschedule** | Start the job again on a different node |
| **Checkpoint** | A saved copy of training progress. Recovery means going back to the last one — everything since is lost |
| **`kind`** | *Kubernetes IN Docker* — runs a throwaway real cluster on your laptop |
| **MTTR** | *Mean Time To Recovery* — average time from detecting a problem to being healthy again |
| **Synchronous training** | Every GPU must finish each step before any can continue. It is why one failure stops all of them |

**Machine learning**

| Term | Meaning |
|---|---|
| **LightGBM** | A gradient-boosted decision-tree algorithm. Fast, CPU-only, and inspectable |
| **Feature** | One number fed to the model. Autopilot builds 67 from 12 raw sensors |
| **Episode** | One simulated GPU's life from start to finish. The unit of training data — and the unit of the train/test split |
| **Horizon** | The question the model answers: *will this fail within the next 90 seconds?* |
| **Precision** | Of the alarms raised, how many were real. Low precision = crying wolf |
| **Recall** | Of the real failures, how many were caught. Low recall = missing failures |
| **F1** | The single number balancing precision and recall |
| **PR-AUC** | Area under the precision-recall curve — quality across *all* thresholds, not just the chosen one. Better than ROC-AUC for rare events |
| **Brier score** | How honest the probabilities are. Lower is better; 0.024 means "70%" really happens about 70% of the time |
| **Calibration** | Making probability outputs mean what they say. Autopilot uses isotonic regression |
| **Lead time** | Seconds between the alarm and the failure. **The metric that decides whether you can act** |
| **Leakage** | Accidentally letting test information into training. The reason the split is by episode, and the threshold chosen on validation |
| **Hysteresis** | Requiring a condition to hold for several samples before acting. Kills single-sample flapping |

---

## 14. Questions we expect

**Is this a real system or a simulation?**
Both, deliberately. Telemetry and fault injection are simulated by default; the
feature pipeline, model, controller, auditor and — with one environment variable —
the Kubernetes orchestration are real. The UI shows which mode is active at all
times. See [What is real, and what is simulated](#8-what-is-real-and-what-is-simulated).

**Why not just use a temperature threshold?**
Because thresholds see levels, not trends, and they are late. Every static rule we
could construct is in the [Results](#5-results) table. The best of them gives 24
seconds of warning; Autopilot gives 100.

**How can you predict failures without real failure data?**
We cannot, and we do not claim to. No organisation publishes telemetry from its
dying GPUs. What we do: take **real** healthy baselines from the MIT Supercloud
Dataset, apply **published** fault-mode frequencies from a 1,250-GPU field study,
and drive degradation with **documented** physics. The honest framing is that the
baseline is real and the degradation curve is derived. See
[Data provenance](#data-provenance).

**What happens if the model is wrong?**
Two things limit the damage. Hysteresis means one bad sample cannot trigger
anything. The cost model means a false alarm on a recently-checkpointed job is
*declined* rather than executed. And the false-alarm rate is displayed rather than
hidden — at 0.87 precision it sits near 13%, which is what it should be.

**What if there is no safe GPU to move to?**
It escalates to a human instead of guessing, and says why:
*"no healthy GPU available to migrate onto."* Verified by injecting faults into
every GPU at once — three heal, the fourth escalates, nothing crashes.

**Does the AI make the decisions?**
No. A machine-learning model produces a probability; a **rule-based** controller
and a **plain-arithmetic** cost model decide what to do with it. A generative
model writes the human-readable incident report afterwards, and is validated
before display. It explains; it never decides.

**Can I break it?**
Please try. Inject into every GPU at once. Inject repeatedly. Press Reset
mid-migration. Restart the backend while the portal is open — it reconnects.

**Would this work on a real cluster?**
The orchestration path already does; that column is verified in `kubectl`. The
telemetry path needs `dcgm-exporter` and a KVM-virtualised host with ECC-capable
GPUs for injection. See [Against real GPUs](#against-real-gpus).

---

## 15. Team and attribution

**Cortex Crew** — Daffodil International University

| Member | Role |
|---|---|
| **Md Kawsher Ahmed** | Team lead — ML model, controller, system integration |
| **Shafiur Rahman Shafim** | Infrastructure — telemetry, Kubernetes, deployment |
| **Arnob Kumar Paul** | Product — dashboard, web portal, design |

Mentor: Md. Abdul Hye Zebon, Department of Software Engineering, DIU

### Attribution

> Samsi, S., Weiss, M., Bestor, D., et al. "The MIT Supercloud Dataset."
> *2021 IEEE High Performance Extreme Computing Conference (HPEC)*, 2021.
> Licence: CC BY-NC-ND 4.0.
>
> Gupta, S. et al. "GPU Reliability in AI Clusters: A Study of Failure Modes and
> Effects." *Sarcouncil Journal of Engineering and Computer Sciences*, 2025.
>
> Meta. "The Llama 3 Herd of Models," 2024 — source of the 419-failure figure.

Released for evaluation as part of the AI Innovation Hackathon 2026.
