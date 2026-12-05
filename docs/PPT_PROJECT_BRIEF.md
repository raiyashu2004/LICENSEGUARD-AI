# LicenseGuard AI — Complete Project Brief (PPT Generation Reference)

> Use this file directly with ChatGPT (or any slide generator) to create a complete presentation deck. Every number, formula, architecture layer, and result below is verified against the running codebase and database.

---

## 1. Project Metadata & Team
- **Project Title:** LicenseGuard AI — Intelligent Anomaly Detection for Software Monetization
- **Academic Context:** Final-Year B.Tech (CSE-DA) Capstone Project, GLA University, Mathura (Session 2025–26)
- **Industry Alignment:** Thales × GLA University Collaborative Problem Statement (Industry Representative: Mr. Tribhuwan Bisht, Thales)
- **Supervisors:** Mr. Rahul Pradhan (Associate Professor), Mr. Shubham Shukla (GLA University)
- **Team Members:**
  - Achintya Rai (`CH-2315200003`) — Project Lead
  - Ayushman Shukla (`CH-2315200008`)
  - Mohd. Almas (`CH-2315200019`)
  - Sanskar Tripathi (`CH-2315200027`)
  - Akshat Tripathi (`CH-2315200006`)

---

## 2. Executive Summary & Problem Statement
Independent Software Vendors (ISVs) lose significant recurring revenue to subtle licence misuse—such as credential sharing across multiple engineers, commercial production use of discounted academic/evaluation licences (**compliance drift**), VM cloning, unentitled feature unlocking, and key leaks.

**Why naive detectors fail:**
- Naive rules flag legitimate power users (e.g., an engineer using both a laptop and desktop, a travelling consultant, a VPN user, a VDI Citrix pool, or automated CI/CD containers).
- Harsh automated lockouts (`A5`) on high-ARR enterprise or defense/critical-infrastructure accounts risk catastrophic mission disruption or contract churn.
- Alerts without dollar impact or plain-English evidence are ignored by Sales and Customer Success teams.

**What LicenseGuard AI solves:**
1. Ingests signed software-licensing telemetry with privacy-preserving edge pseudonymisation.
2. Estimates **actual people per login** (not just device count) to catch both concurrent and zero-overlap turn-taking credential sharing without falsely flagging multi-device users.
3. Detects **7 misuse categories**—with primary focus on **Credential Sharing** and **Compliance Drift** (Thales MoM directives)—via a **5-layer hybrid AI/rule engine**.
4. Quantifies hidden revenue leakage (**P10 / P50 / P90 dollar ranges**) from the vendor's price book.
5. Generates **three audience-tailored explanations** (Analyst, Sales, and non-accusatory Customer draft).
6. Recommends the highest **Expected Value (EV)** business action (`A0`–`A7`) constrained by **client-tier safety guardrails** and human-in-the-loop approval.

---

## 3. Thales MoM Alignment (4 Core Directives)
Following the 4 November 2026 review with Thales, four specific directives were built into the system:

| Thales Directive | Implementation in LicenseGuard AI |
|---|---|
| **1. Primary Focus: Credential Sharing** | Dedicated identity resolution engine (`licenseguard/features/identity.py`) estimating *people per login* via Jensen–Shannon feature divergence, temporal concurrency, staggered 5-minute handoffs, impossible geo-velocity (>900 km/h), and working-day span. |
| **2. New Misuse Category: Compliance Drift** | Detects purpose mismatch (e.g., 85%-discounted Academic or free Evaluation licences running on corporate ASNs or commercial production scale) via `RC_COMPLIANCE_DRIFT`, commercial pricing-gap leakage valuation, and tailored explanations. |
| **3. Client-Tier Adaptive Recommendations** | Segments accounts into 5 tiers (`defense_critical`, `strategic_enterprise`, `mid_market`, `academic_research`, `smb_self_serve`) in `licenseguard/actions/recommender.py`, strictly suppressing technical lockouts (`A5`) on Defense and Strategic Enterprise accounts. |
| **4. Phased Data Proof Strategy** | Progressed from synthetic simulation (`500` accounts, `1.02M` events) → real local/team device telemetry via `scripts/dummy_app.py` (`11` live accounts, `2,800` HMAC-SHA256 signed events). |

---

## 4. End-to-End System Architecture

```
Client SDK / Dummy App (HMAC-SHA256 signed JSON)
        │
        ▼
FastAPI Ingestion Gateway (/v1/events:batch, /v1/accounts)
  • Schema v1.2 validation (Pydantic)
  • HMAC-SHA256 signature verification (sig_ok)
  • Keyed HMAC pseudonymisation (emails & hardware IDs never stored raw)
  • IP truncation (IPv4 -> /24, IPv6 -> /48) & auto-provisioning
        │
        ▼
Database Layer (SQLite locally / PostgreSQL + TimescaleDB in Docker)
        │
        ▼
Feature Engineering & Identity Resolution (28 model features + per-credential stats)
        │
        ▼
5-Layer Hybrid Detection Pipeline
  • L1: 17 Deterministic Entitlement & Behavioural Rules (hard vs. soft)
  • L2: Peer Cohort Baselines (robust median / MAD z-scores)
  • L3: Unsupervised Ensemble (IForest, HBOS, ECOD, MLP Autoencoder + SHAP)
  • L4: Identity & Device Graph (NetworkX + Louvain communities)
  • L5: Calibrated Supervised LightGBM (activated once >= 60 analyst labels exist)
        │
        ▼
Risk Fusion (Noisy-OR + Benign-Context Discount) → P(abuse), Confidence, Severity
        │
        ▼
Leakage Valuation (P10 / P50 / P90 $) → Audience Narratives → EV Action Recommender (A0–A7)
        │
        ▼
FastAPI REST Endpoints + 4-Page Streamlit Analyst Dashboard → Analyst Dispositions (Feedback Loop)
```

---

## 5. Key Algorithms & Mathematical Formulations

### 5.1 Privacy & Security by Design (`licenseguard/privacy.py`, `ingest.py`)
- **Zero raw PII in storage:** Emails (`user_ref`), email domains (`user_domain`), and hardware IDs (`fp_hash`) are replaced with keyed HMAC-SHA256 pseudonyms (`PSEUDONYM_SALT`) before DB write.
- **Coarse IP network:** IPv4 addresses truncated to `/24`, IPv6 to `/48`.
- **Tamper-evident SDK telemetry:** Events carry canonical JSON HMAC-SHA256 signatures (`SDK_SECRET`). Signature failures lower data confidence (`sig_ok_rate`) and flag integrity issues.
- **Non-accusatory customer comms:** Automated tests verify customer-facing messages never contain words like `"piracy"`, `"fraud"`, or `"theft"`.

### 5.2 Identity Resolution — People per Login (`licenseguard/features/identity.py`)
Devices sharing one login are merged into **one person** only when:
1. Sessions never overlap in time.
2. Devices do not appear in distant cities on the same days (geo-velocity `<= 900 km/h`, excluding VPN/hosting).
3. Devices exhibit similar feature-usage distributions (**Jensen–Shannon Distance**).
- Running clustering at lenient vs. strict thresholds produces `est_humans_low`, `est_humans_mid`, and `est_humans_high`.
- Headless CI/CD and container sessions (`is_machine`) are excluded from human headcounts.

### 5.3 Five Detection Layers (`licenseguard/detection/`)
1. **L1 Rules (`rules.py`, 17 rules):**
   - *Soft behavioural rules (discounted for benign context):* `RC_HUMANS_OVER_SEATS`, `RC_DEVICES_PER_CRED`, `RC_STAGGERED_HANDOFF` (<5 min device swap), `RC_GEO_VELOCITY` (>900 km/h), `RC_MULTI_CITY`, `RC_LONG_ACTIVE_DAY` (15–22h).
   - *Hard entitlement/integrity rules (never discounted):* `RC_CONCURRENCY_OVER_CAP`, `RC_CLONE_FAMILY`, `RC_NODES_OVER_ENTITLED`, `RC_ACTIVATION_BURST`, `RC_FINGERPRINT_REUSE`, `RC_UNENTITLED_FEATURE`, `RC_TAMPERED_CLIENT`, `RC_MISSING_HEARTBEAT`, `RC_KEY_LEAK`, `RC_TRIAL_RECYCLING`, `RC_COMPLIANCE_DRIFT`.
2. **L2 Peer Baselines (`baselines.py`):** Compares each account to peers sharing `(product_id, license_model, size_band)` using robust median/MAD z-scores (`z >= 3.0`).
3. **L3 Unsupervised Ensemble (`unsupervised.py`):** Isolation Forest + HBOS + ECOD (PyOD) + scikit-learn MLP Autoencoder (`16-4-16`); ensemble score is the mean of top-2 detector percentiles (`ML_TOP_SHARE = 0.08`), with TreeSHAP feature drivers.
4. **L4 Graph (`graph.py`):** Account–Device–Payment bipartite graph with Louvain community detection to expose trial farms and cross-account fingerprint reuse.
5. **L5 Supervised (`supervised.py`):** Calibrated LightGBM classifier (`CalibratedClassifierCV` isotonic/sigmoid, out-of-fold predictions for labelled accounts) trained on analyst dispositions once `MIN_LABELS_FOR_SUPERVISED = 60` is reached.

### 5.4 Risk Fusion & Prioritisation (`licenseguard/scoring/fusion.py`)
- **Weighted Noisy-OR (Unsupervised Phase):**
  $$R = 1 - \prod_i (1 - w_i \cdot s_i)$$
  Weights: `rule = 0.9`, `graph = 0.7`, `ml = 0.6`, `baseline = 0.4`.
- **Benign-Context Discount:** Soft evidence is multiplied by $(1 - \beta \cdot b)$ where $\beta = 0.6$ and $b \in [0, 1]$ reflects VDI, CI/headless, VPN, cloud hosting, or customer-declared environments (`vdi`, `ci`, `vpn`, `travel`, `lab`).
- **Supervised Blending (Phase 2):**
  $$P = R + 0.6 \cdot g \cdot (P_{\text{sup\_adj}} - R)$$
  where gate $g = 1.0$ if rules fired or $R \ge 0.15$, else $0.25$.
- **Alert Threshold & Severity:** Threshold `0.30`; bands `critical` ($\ge 0.85$, requires `confidence > 0.7`), `high` ($\ge 0.60$), `medium` ($\ge 0.30$), `low` ($< 0.30$).
- **Priority Queue Formula:** $\text{Priority} = P(\text{abuse}) \times \text{Value at Stake} \times \text{Confidence}$.

### 5.5 Revenue Leakage Valuation (`licenseguard/scoring/leakage.py`)
- **Credential Sharing:** $(\text{est\_humans} - \text{seats}) \times \text{monthly seat price} \times \text{months remaining}$
- **Compliance Drift:** $(\text{Commercial List Price} - \text{Discounted Paid Price}) \times \text{active units} \times \text{months remaining}$ (85% gap on Academic; 100% gap on Evaluation)
- **Floating Overuse / Clones / Feature Overuse / Trial Abuse:** Priced directly from `catalog.py` (`cad-pro` `$100/mo`, `sim-suite` `$250/mo`, `render-node` `$80/mo`) with P10–P90 uncertainty intervals.
- **External Piracy:** Reported separately as **Sales Pipeline** (expected conversion 15%).

### 5.6 Expected-Value Action Recommender & Client-Tier Guardrails (`licenseguard/actions/recommender.py`)
Graduated ladder **A0–A7**:
- `A0` Monitor | `A1` In-product upgrade nudge | `A2` Customer-success usage review | `A3` Sales-led seat true-up | `A4` Step-up login verification | `A5` Technical control (cap/revoke/re-key, approval required) | `A6` Formal licence audit (approval required) | `A7` Legal escalation (approval required).
- **Expected Value:**
  $$EV(a) = P \cdot \text{recover} \cdot \text{conv}_a - (1 - P) \cdot (\text{churn}_a \cdot \text{mult} \cdot \text{ARR} + \text{goodwill}_a) - \text{opcost}_a$$
- **Client-Tier Guardrails:**
  1. `defense_critical` (Defense / Security / Critical): `A5` (technical lockout), `A7` (legal), and `A1` (nudges) strictly suppressed; routed to **Defense Compliance / CISO Liaison** (`1.5×` churn multiplier).
  2. `strategic_enterprise` (`ARR >= $50,000` or enterprise band): `A5` suppressed; nudges suppressed above `$30k` ARR; routed via Executive Review (`A2`/`A3`).
  3. `academic_research`: `A5` suppressed in favour of academic liaison review.
  4. **General Guardrail:** No `A5` technical enforcement when `ARR > $50,000` or renewal is within `120` days.

---

## 6. Datasets, Live Proof & Evaluation Results

### 6.1 Two Datasets in `data/licenseguard.db`
1. **Synthetic Benchmark Dataset (`synthetic.py`):**
   - `500` accounts · `1,020,609` events over `90` days (`2026-08-30` to `2026-11-29`).
   - Covers 7 abuse personas (`compliance_drift`, `multi_city_sharer`, `turn_taking_sharer`, `vm_clone_family`, `trial_recycler`, `feature_unlocker`, `leaked_key`), 6 benign look-alikes (`multi_device`, `traveller`, `vpn_user`, `ci_runner`, `vdi_pool`, `shift_team`), `8` `benign_academic` accounts, `20` `benign_trial`, and `376` ordinary customers.
   - `0` invalid/negative session durations (`6.01` to `450.0` min across all sessions).
2. **Live Device Telemetry Dataset (`scripts/dummy_app.py --mode proof`):**
   - `11` real-world proof accounts · `2,800` HMAC-SHA256 signed events (`0` signature failures) ingested via FastAPI (`/v1/accounts` & `/v1/events:batch`), anchored to local Mac hardware (`DEV-251D0D851257B22A`).
   - **5 GLA University Team Benign Accounts (100% Clean, 0 False Positives):**
     - `acct_achintya` (2 devices: Mac + Lab PC, `P=0.1053`), `acct_ayushman` (`P=0.0364`), `acct_almas` (declared VPN, `P=0.1360`), `acct_sanskar` (declared travel, `P=0.1599`), `acct_akshat` (`P=0.0364`).
   - **6 Live Misuse & Guardrail Proof Cases (100% Caught):**
     - `acct_thales_demo` (*Acme Corp Concurrent Credential Sharing*, `P=0.9252`, `sharing`, `A3`)
     - `acct_turn_sharing` (*Bharat Precision Zero-Overlap Turn-Taking*, `P=0.9222`, `sharing`, `A3`)
     - `acct_defense_sharing` (*Hindustan Aeronautics & Defense*, `P=0.9423`, `sharing`, `defense_critical` → `A2` Defense Compliance / CISO Liaison)
     - `acct_academic_drift` (*GLAU Commercial Spinout Academic → Commercial*, `P=0.8907`, `compliance_drift`)
     - `acct_eval_drift` (*NovaTech Robotics Evaluation → Production*, `P=0.8854`, `compliance_drift`)
     - `acct_enterprise_overuse` (*Apex Heavy Industries Strategic Enterprise*, `P=0.9099`, `feature_overuse`, `A2` Customer Success)

### 6.2 Observed Run Metrics
| Run | Phase | Accounts | Labels | Alerts | Precision (Bench) | Recall | Look-alike FP | Expected Leakage | Recoverable |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`run-001`** | Unsupervised | `500` | `0` | `48` | `1.00` | `1.00` | `0%` | `$135,007` | `$82,441` |
| **`run-002`** | Supervised | `500` | `98` | `50` | `0.96` | `1.00` | `0%` | `$135,116` | `$79,852` |
| **`run-003` / `run-004`** | Supervised (+Live) | `511` | `98` | `54` (`48` + `6` live) | `1.00` | `1.00` | `0%` | `$147,477` | `$85,263` |

- **Automated Test Suite:** `pytest -q` passes `24/24` unit and end-to-end integration tests.
- **Fast Single-Account Scoring:** `POST /v1/accounts/{id}/score` executes in `0.26s` (indexed on `fp_hash` / `payment_fp`).

---

## 7. User Interface & API Overview
- **Streamlit Dashboard (`http://localhost:8501`, 4 streamlined views):**
  1. **Overview:** Executive KPIs, Live Telemetry summary banner, revenue-at-stake by misuse class, alerts by severity & source, clickable top-priority alerts.
  2. **Alert queue:** Search bar, source/severity/class/status filters, one-click row inspection.
  3. **Alert detail:** Prev/Next navigation, client-tier & live-telemetry badges, reason codes, EV table & guardrail callouts, 4 explanation tabs (`Analyst view`, `Sales brief`, `Customer message`, `Session & evidence` timeline & city origins), and analyst disposition/approval form.
  4. **Live telemetry proof:** Side-by-side comparison of clean GLA team devices vs. caught live proof alerts + recent signed event stream.
- **FastAPI Service (`http://localhost:8000/docs`, LAN-ready on `0.0.0.0:8000`):**
  - `GET /health`, `POST /v1/accounts`, `POST /v1/events:batch`, `POST /v1/accounts/{id}/score`, `GET /v1/alerts`, `GET /v1/alerts/{id}`, `GET /v1/alerts/{id}/explanation`, `POST /v1/alerts/{id}/disposition`, `POST /v1/actions/{id}/approve`, `GET /v1/accounts/{id}/risk`, `POST /v1/accounts/{id}/environments`, `GET /v1/runs`, `POST /v1/pipeline/run`, `GET /v1/pipeline/status`.

---

## 8. Technology Stack
- **Language & Runtime:** Python 3.11+
- **API & Schemas:** FastAPI, Uvicorn, Pydantic v2
- **Data & ML:** Pandas, NumPy, SciPy, PyOD (IForest, HBOS, ECOD), scikit-learn (MLP Autoencoder, CalibratedClassifierCV), LightGBM, SHAP, NetworkX, python-louvain
- **Storage & Deployment:** SQLAlchemy Core, SQLite (local) / PostgreSQL + TimescaleDB (Docker Compose)
- **Dashboard & Visualisation:** Streamlit, Plotly
- **Testing:** Pytest, FastAPI TestClient, Streamlit AppTest

---

## 9. Recommended 12-Slide PPT Structure (Ready to Prompt ChatGPT)

1. **Slide 1 — Title Slide:** LicenseGuard AI: Intelligent Anomaly Detection for Software Monetization (GLA University × Thales, Team & Supervisors).
2. **Slide 2 — The Problem:** Revenue leakage from credential sharing, compliance drift, and piracy—and why static thresholds fail (false positives on VDI/VPN/travel & churn risk on enterprise lockouts).
3. **Slide 3 — Thales MoM Alignment:** The 4 directives (Credential Sharing focus, Compliance Drift, Client-Tier Guardrails, Phased Data Strategy).
4. **Slide 4 — End-to-End Architecture:** Visual flow from Signed SDK → Privacy Gateway → DB → 5-Layer Detection → Fusion & Leakage → Action Recommender → Dashboard.
5. **Slide 5 — Privacy & Ingestion Security:** HMAC-SHA256 signing, salted pseudonymisation (`user_ref`, `fp_hash`), `/24` IP truncation, non-accusatory comms.
6. **Slide 6 — Deep Dive: Credential Sharing & Identity Resolution:** Estimating *people per login* (temporal overlap, Jensen–Shannon feature divergence, >900 km/h geo-velocity, 5-min handoffs) + handling multi-device look-alikes.
7. **Slide 7 — Deep Dive: Compliance Drift & 5-Layer Fusion:** Academic/Evaluation corporate drift detection, noisy-OR fusion formula, benign-context discount, and L5 calibrated LightGBM feedback loop.
8. **Slide 8 — Financial Leakage & EV Action Recommender:** P10/P50/P90 leakage formulas + `A0–A7` Expected Value model + Defense/Enterprise/Academic guardrails.
9. **Slide 9 — Datasets & Live Device Proof:** Synthetic world (`500` accounts, `1.02M` events) + Live telemetry via `dummy_app.py` (`11` accounts, `2,800` signed events, `5/5` GLA team clean, `6/6` proof cases caught).
10. **Slide 10 — Evaluation & Results:** `run-001` (`1.00` precision/recall) → `run-003` (`54` alerts, `$147.5k` expected leakage, `$85.3k` recoverable, `0%` look-alike FP, `24/24` tests passing).
11. **Slide 11 — Live Dashboard Walkthrough:** Screenshots/highlights of Overview, Alert Queue, Alert Detail (Analyst/Sales/Customer/Timeline), and Live Telemetry Proof.
12. **Slide 12 — Limitations, Roadmap & Conclusion:** Kafka/Flink streaming, Keygen/Sentinel/Stripe connectors, LLM narrative validator, and live demo Q&A.

### Suggested Prompt to Paste into ChatGPT:
> "Using the attached `PPT_PROJECT_BRIEF.md`, create a polished 12-slide PowerPoint presentation (`.pptx`) for our final-year B.Tech capstone and Thales industry review. Use a clean executive theme (Navy `#0E1726`, Accent Orange `#F08A3C`, Steel Blue `#3E7BC4`, light background `#F5F3EE`). Keep slides concise with bullet points, tables, architecture diagrams, and speaker notes—using only the exact numbers and metrics from the document."
