# LicenseGuard AI

**Intelligent anomaly detection for software monetization.** LicenseGuard AI reads software-licensing telemetry, finds misuse (credential sharing, abnormal activations, suspicious feature consumption, piracy and trial abuse), puts a dollar value on the revenue leak, explains every alert, and recommends a proportionate business action.

Final-year B.Tech (CSE-DA) project, GLA University, session 2025-26.

| Team member | Roll no. |
|---|---|
| Ayushman Shukla | CH-2315200008 |
| Achintya Rai | CH-2315200003 |
| Mohd. Almas | CH-2315200019 |
| Sanskar Tripathi | CH-2315200027 |
| Akshat Tripathi | CH-2315200006 |

Project supervisor: Mr. Rahul Pradhan, Associate Professor.

---

## What it does

| Problem statement asks for | Where it lives in the code |
|---|---|
| Evaluate licensing telemetry | Canonical event schema (`licenseguard/schemas.py`), ingestion gateway with signature check and pseudonymisation (`ingest.py`, `privacy.py`) |
| Credential sharing | Identity resolution estimates *people per login*, not devices (`features/identity.py`); sharing rules (`detection/rules.py`) |
| Abnormal activations | VM clone families, machines over licensed nodes, activation bursts, fingerprints reused across accounts |
| Suspicious feature consumption | Unentitled module use against the price-book entitlement, tampered-client and missing-heartbeat signals |
| Learn normal usage patterns | Per-account behaviour compared with peer cohorts (`detection/baselines.py`) and unsupervised models (`detection/unsupervised.py`) |
| Score abuse risk | Noisy-OR fusion with benign-context discount, confidence, severity bands (`scoring/fusion.py`); supervised LightGBM once analysts have labelled alerts (`detection/supervised.py`) |
| Detect hidden revenue leakage | Expected and recoverable revenue with P10–P90 ranges, priced from the price book (`scoring/leakage.py`) |
| Explainable risk alerts | Reason codes, cohort deviations, SHAP drivers, counterfactual, and three audience views: analyst, sales, customer (`explain/narratives.py`) |
| Recommend proactive business actions | A0–A7 action ladder chosen by expected value with guardrails and human approval (`actions/recommender.py`) |

## Architecture

```
 Client SDK (signed)  Licence server   IdP / SSO   Billing / price book
          \               |               |              /
           v              v               v             v
        FastAPI ingestion gateway: schema check, HMAC signature, pseudonymise e-mails / hardware IDs, IP -> /24
                                         |
                       PostgreSQL + TimescaleDB (events hypertable)   [SQLite for local runs]
                                         |
                       Feature engineering: sessions, identity resolution (people per login),
                       entitlement, integrity and context features
                                         |
   L1 rules ── L2 peer baselines ── L3 PyOD/iForest/HBOS/ECOD/autoencoder ── L4 NetworkX graph ── L5 LightGBM
                                         |
                 Fusion (noisy-OR, benign discount) -> P(abuse), confidence, severity, misuse class
                                         |
                 Leakage ($ P10/P50/P90) -> Explanations (SHAP + narratives) -> Action recommender (EV + guardrails)
                                         |
              Alerts table -> FastAPI endpoints + Streamlit dashboard -> analyst decisions -> labels (feedback loop)
                                         |
                                MLflow run tracking
```

### Detection layers

| Layer | Technique | Catches |
|---|---|---|
| L1 rules | Deterministic entitlement and integrity checks, each with a reason code. *Hard* rules (entitlement, integrity) are never discounted; *soft* behavioural rules are | Over-cap use, clones, unentitled modules, tampered clients, key leaks, trial recycling, people over seats, hand-offs, impossible travel |
| L2 baselines | Robust z-score (median/MAD) against peers on the same product, licence model and size band | Accounts unusual *for their kind of customer* |
| L3 unsupervised | Isolation Forest, HBOS, ECOD (PyOD) and a scikit-learn autoencoder; mean of the top-2 detector percentiles | Multivariate oddities no single rule describes |
| L4 graph | Account–device–payment graph, Louvain communities | Trial farms and fingerprints shared across accounts |
| L5 supervised | LightGBM on analyst decisions, calibrated (isotonic/sigmoid), out-of-fold predictions for labelled accounts | Learns what analysts confirm; activates after `MIN_LABELS_FOR_SUPERVISED` labels |

**Fusion.** `R = 1 − Π(1 − wᵢ·sᵢ)` with weights rules 0.9, graph 0.7, ML 0.6, baseline 0.4. Soft evidence is multiplied by `(1 − β·benign_context)`, β = 0.6, where benign context is the share of VDI/terminal-server, CI/headless, VPN and cloud sessions plus customer-declared environments. In the supervised phase `P = R + 0.6·g·(P_sup − R)`, where `P_sup` gets the same benign discount and the gate `g` is 1 when some rule fired or `R ≥ 0.15`, otherwise 0.25, so a model trained on few labels cannot raise alerts on its own.

**Priority** = P(abuse) × money at stake × confidence, so analysts see the most valuable and most certain cases first.

**People per login.** Devices on one login are merged into one person when they are never used at the same time, are not used from far-apart cities on the same days, and have a similar feature-usage mix (Jensen–Shannon distance). Running the merge with a lenient and a strict threshold gives the low/high estimate. Machine sessions (headless CI, containers) are not counted as people.

**Leakage.** Seat sharing: `(people − seats) × seat price × months to renewal`; floating: `(peak − cap) × concurrent price`; clones: `(machines − nodes) × node price`; feature overuse: `users × premium upgrade price`; trial recycling: `linked trials × expected conversion value + compute`. Piracy by people outside the customer is reported as sales *pipeline*, not leakage. Expected = P × P50; recoverable = expected × the recommended action's conversion rate.

**Actions.** `EV(a) = P·recover·conv − (1−P)·(churn·ARR + goodwill) − cost`. A5–A7 (technical control, audit, legal) always need human approval, and technical enforcement is never proposed above the ARR limit or close to renewal.

## Quick start (local, SQLite)

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m licenseguard.cli demo      # ~3 min: generate 500 accounts, detect, simulate analyst review, detect again
python scripts/dummy_app.py --mode proof --trigger-run   # ingest live device telemetry & score
streamlit run dashboard/app.py       # http://localhost:8501
uvicorn licenseguard.api.main:app --host 0.0.0.0 --port 8000   # http://localhost:8000/docs (LAN-ready)
pytest -q                            # 24 tests, ~45s
```

Individual steps: `generate --accounts 500 --days 90 --seed 42`, `run`, `feedback`, `evaluate`.
On a slow laptop use `python -m licenseguard.cli demo --accounts 200`.

## Quick start (Docker, PostgreSQL + TimescaleDB)

```bash
cp .env.example .env
docker compose up --build
```

The `init` service builds the demo dataset and runs detection once (it skips this if runs already exist), then the dashboard (8501), API (8000) and MLflow UI (5000) start.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status and latest run |
| POST | `/v1/accounts` | Register or update account and licence metadata for live telemetry |
| POST | `/v1/events:batch` | Ingest up to 10,000 signed events (idempotent on `event_id`; auto-provisions unseen accounts) |
| POST | `/v1/accounts/{id}/score` | Fast incremental L1+L4 scoring for a single live account (`<1s` with `fp_hash` index) |
| GET | `/v1/alerts` | Alert queue; filters `status`, `severity`, `misuse_class`, `min_priority`, `limit`, `run_id` |
| GET | `/v1/alerts/{id}` | Full alert with explanation and evidence |
| GET | `/v1/alerts/{id}/explanation?audience=analyst\|sales\|customer` | One explanation view |
| POST | `/v1/alerts/{id}/disposition` | Analyst decision: `confirmed`, `benign_explained` (+ `env_type`), `false_positive` |
| POST | `/v1/actions/{id}/approve` | Human approval for A5–A7 |
| GET | `/v1/accounts/{id}/risk` | Account score and layer components |
| POST | `/v1/accounts/{id}/environments` | Declare VDI / CI / VPN / travel / lab environment (suppression) |
| GET | `/v1/runs` | Run history with metrics |
| POST | `/v1/pipeline/run`, GET `/v1/pipeline/status` | Trigger full batch detection in the background |

`scripts/dummy_app.py` (interactive & CLI `--mode 1..7 / proof`) and `scripts/send_sample_events.py` sign events with `licenseguard.sdk.signed_event` and post them to `/v1/events:batch`.

## Dashboard

![Overview](docs/screenshots/overview.png)
![Alert detail](docs/screenshots/alert-detail.png)
![Evidence: session timeline per device](docs/screenshots/alert-evidence.png)

* **Overview**: open and critical alerts, expected leakage, recoverable revenue, piracy pipeline, live telemetry banner, revenue by misuse class, severity by source (`Live device` vs `Synthetic`), and clickable top-priority alerts.
* **Alert queue**: search bar, source/severity/class/status filters, and single-click preview.
* **Alert detail**: P(abuse), misuse-specific KPIs, leakage P10–P90 range, reason codes, client-tier & live telemetry badges, recommended action & EV table, `Analyst` / `Sales` / `Customer` / `Session & evidence` tabs, analyst disposition form, and enforcement approval.
* **Live telemetry proof**: live device metrics (`0` signature failures, clean GLA team accounts vs caught proof cases) and recent signed events stream.

## Synthetic data

`licenseguard/generator/synthetic.py` simulates 500 accounts over 90 days on three products (named-user CAD, floating simulation suite, node-locked render nodes) plus trials, about 1,010,000 events. It includes six **benign look-alikes** that a naive detector would flag (multi-device user, travelling consultant, VPN user, CI/CD runner, VDI pool, shift team) and seven **abuse personas** (multi-city sharer, turn-taking sharer who never overlaps, VM clone family, trial recycler, feature unlocker with a tampered client, leaked key, compliance drift). Every synthetic account has a ground-truth label used only for evaluation, never as a model feature.

### Results on the default demo (seed 42)

| Metric | Run 1 (no labels) | Run 2 (after analyst feedback) |
|---|---|---|
| Alerts | 49 of 500 accounts | 48 |
| Precision | 0.98 | 1.00 |
| Recall | 1.00 | 1.00 |
| Look-alike false-positive rate | 0% | 0% |
| Abuse personas caught | 7/7 | 7/7 |
| Expected leakage found | ≈ $147k | ≈ $144k |

**Read these numbers honestly.** The generator and the detector were written by the same team, so the synthetic personas are cleaner than real customers. Treat the demo as proof that the pipeline works end to end, not as an accuracy estimate. On real telemetry the first job is to measure a baseline, review a stratified sample of alerts, and tune thresholds from analyst decisions.

## Project structure

```
licenseguard/
  config.py, catalog.py         settings, product catalogue and price book
  privacy.py, sdk.py            pseudonymisation, IP truncation, HMAC event signing
  schemas.py, ingest.py         event schema v1.2 and ingestion gateway
  db.py                         SQLAlchemy tables (PostgreSQL/TimescaleDB or SQLite)
  generator/                    synthetic world and geography
  features/                     sessions, identity resolution, account features
  detection/                    rules, baselines, unsupervised, graph, supervised
  scoring/                      fusion, confidence, severity, leakage
  explain/                      reason codes and audience narratives
  actions/                      EV-based action recommender with guardrails
  feedback.py                   dispositions, suppression, simulated analyst review
  evaluation.py, pipeline.py    metrics and end-to-end run (+ MLflow logging)
  api/main.py                   FastAPI service
  cli.py                        command line
dashboard/app.py                Streamlit dashboard
scripts/dummy_app.py            interactive & CLI live device telemetry client
scripts/send_sample_events.py   example SDK client
docs/THALES_FOLLOWUP_PLAN.md    Thales x GLA University MoM execution plan
tests/                          unit and end-to-end tests
Dockerfile, docker-compose.yml  containers (TimescaleDB, init, API, dashboard, MLflow)
```

## Privacy and security notes

* Raw e-mails and hardware IDs never reach storage: the gateway replaces them with keyed HMAC pseudonyms; IPs are cut to /24; no GPS or document content is collected.
* Events carry an HMAC-SHA256 signature; failures are recorded (`sig_ok`) and lower confidence. Production would use per-install asymmetric keys.
* Customer-facing text never uses the words piracy, fraud or theft, and enforcement needs a named approver.
* Before using real data: legal basis per region (GDPR legitimate interest with a DPIA; India's DPDP Act needs notice and consent), retention limits, and changed `SDK_SECRET` / `PSEUDONYM_SALT`.

## Known limitations

* The SDK, licence-server adapters and CRM/billing integrations are represented by the event API and the price book; connectors to Keygen, LicenseSpring, FlexNet, Salesforce or Stripe are future work.
* Detection runs in batch (about 90 s for 500 accounts). Real-time streaming (Kafka/Flink) and a feature store are on the production roadmap.
* Narratives are template-based. An LLM narrative layer would need the validator described in the design.
* The time zone of a login is approximated from longitude, which is enough for working-day analysis but not exact.
