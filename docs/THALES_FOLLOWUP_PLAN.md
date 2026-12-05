# LicenseGuard AI — Thales Follow-up & MoM Execution Plan

**Thales × GLA University — Session 2025–26**  
**Follow-up Meeting Preparation (On or after 20 November 2026)**  
*Industry Representative: Mr. Tribhuwan Bisht (Thales)*  
*Faculty Supervisors: Dr. Rahul Pradhan, Mr. Shubham Shukla (GLA University)*  
*Presenter / Project Lead: Achintya Rai (IV Year, GLA University)*  
*Team Members: Ayushman Shukla, Mohd. Almas, Sanskar Tripathi, Akshat Tripathi*

---

## 1. Summary of MoM Directives & Deliverables

In the initial discussion (4 November 2026), Thales provided specific guidance on scope, methodology, and demonstration. Here is how each directive is fulfilled:

| MoM Feedback / Decision | Thales Requirement | LicenseGuard AI Implementation |
|---|---|---|
| **Primary Scope Focus** | Concentrate primarily on **Credential Sharing** (as Thales already handles activations, feature overuse, piracy, and trial abuse). | Built dedicated identity resolution engine (`features/identity.py`) that calculates *people per login* via Jensen-Shannon feature divergence, temporal concurrency, staggered handoffs, and impossible travel. |
| **New Misuse Category** | Explore **Compliance Drift** (access granted for one purpose, used for another, e.g., non-prod/academic $\to$ commercial). | Added `RC_COMPLIANCE_DRIFT` rule, `compliance_drift` misuse category, commercial pricing gap leakage formula, and tailored narrative explanations. |
| **Client-Tier Adaptation** | Adapt recommendations and outputs to diverse client segments (Defense, Enterprise, SMB). | Implemented multi-tier client profiling in `actions/recommender.py` (`defense_critical`, `strategic_enterprise`, `mid_market`, `academic_research`, `smb_self_serve`) with defense safety guardrails. |
| **Data & Demo Strategy** | Phased progression: Synthetic data $\to$ Team devices $\to$ Dummy application. | Built `scripts/dummy_app.py`: an interactive telemetry client capturing genuine hardware fingerprints, public IPs, and multi-device sharing scenarios. |

---

## 2. Technical Architecture Updates

### 2.1 Credential Sharing Engine (`licenseguard/features/identity.py`, `rules.py`)

Credential sharing is detected across multiple independent behavioral signals to avoid false positives on legitimate multi-device users (e.g. phone + laptop):
* **Temporal Overlap & Concurrency**: Two or more sessions active simultaneously under the same named-user credential.
* **Jensen-Shannon Feature Divergence**: Devices on the same login exhibiting drastically different feature distributions (e.g. User A only uses drafting while User B uses CFD simulation).
* **Geo-Velocity (Impossible Travel)**: Consecutive sessions occurring >900 km/h apart without VPN or hosting network flags.
* **Staggered Device Hand-offs**: A session ends on Device 1 and immediately begins on Device 2 within 5 minutes across distant locations.
* **Working Day Span**: A single credential active for 18–22 hours in a 24-hour cycle.

### 2.2 Compliance Drift Engine (`licenseguard/detection/rules.py`, `scoring/leakage.py`)

Thales specifically asked for detection of purpose mismatch:
* **Academic $\to$ Commercial Drift**: Educational licenses (priced at ~15% of list) operating continuously inside corporate ASNs or running commercial production modeling.
* **Evaluation / PoC $\to$ Production Drift**: 30-day evaluation sandbox licenses embedded into 24/7 automated pipelines.
* **Rule `RC_COMPLIANCE_DRIFT`**: Fires when an account with a declared restricted purpose (`academic`, `evaluation`, `non_production`) exhibits corporate network origin, excessive session velocity, or automated workload scale.
* **Financial Leakage**:
  $$\text{Leakage} = (\text{List Commercial Price} - \text{Discounted Paid Price}) \times \text{Active Units} \times \text{Months Remaining}$$

### 2.3 Client-Tier Adaptive Recommendation (`licenseguard/actions/recommender.py`)

To satisfy the open question on adapting recommendations for different types of clients:

1. **Defense & Critical Infrastructure (`defense_critical`)**:
   * **Hard Constraint**: Technical lockouts (`A5`) are strictly suppressed. Terminating access could jeopardize defense missions or operational readiness.
   * **Communication**: Automated marketing nudges (`A1`) are disabled; escalations route exclusively to "Defense Compliance / CISO Liaison".
2. **Strategic Enterprise (`strategic_enterprise`)**:
   * **Churn Mitigation**: Hard enforcement (`A5`) is suppressed to protect high-ARR multi-year contracts.
   * **Action Path**: Addressed via Executive Business Reviews (`A2`) and sales-led contract true-ups (`A3`) scheduled around renewal windows.
3. **Mid-Market Commercial (`mid_market`)**:
   * Balanced EV ladder targeting recoverable revenue with standard commercial incentives.
4. **Academic & Research (`academic_research`)**:
   * Suppression of lockouts; routed to academic liaison reviews for campus-wide conversion.
5. **SMB & Self-Serve (`smb_self_serve`)**:
   * Automated, low-touch resolution via in-product upgrade prompts (`A1`), step-up MFA (`A4`), and automated node limits.

---

## 3. Dummy Telemetry Application Guide (`scripts/dummy_app.py`)

The dummy application is designed for the GLA University team members to run on their personal laptops to generate genuine device telemetry.

### Running the Client
```bash
# In one terminal, ensure the FastAPI server is running:
uvicorn licenseguard.api.main:app --port 8000

# In another terminal (or on a colleague's laptop on the same network):
python scripts/dummy_app.py
```

### Demonstration Modes Available:
1. **Mode 1 — Normal Work Session**:
   Captures the local machine's hostname, OS, genuine hardware ID hash, and public IP/city, transmitting authenticated `session.start`, `feature.use`, and `session.end` events.
2. **Mode 2 — Live Credential Sharing Simulation**:
   Emulates two separate machines (e.g. Achintya's laptop + Ayushman's laptop) logging in under `shared.engineer@acme-corp.com`, generating multi-device concurrent sessions.
3. **Mode 3 — Live Compliance Drift Simulation**:
   Emulates an academic license transmitting heavy commercial simulation workloads across corporate networks, immediately raising a `compliance_drift` alert.
4. **Mode 4 — Continuous Background Daemon**:
   Acts like a resident client agent, periodically sending heartbeats and feature consumption.
5. **Mode 5 — Live Status & Alert Triaging**:
   Directly queries `/v1/alerts` and prints open alerts in the terminal.

---

## 4. Agenda for the Follow-up Meeting (On/After 20 Nov 2026)

1. **Welcome & Recap (2 mins)**:
   * Reiterate the feedback received from Mr. Tribhuwan Bisht in the Nov 4 MoM.
2. **Credential Sharing In-Depth Presentation (10 mins)**:
   * Demonstrate the identity resolution pipeline (distinguishing 1 person with 2 devices from 2 people sharing 1 login).
   * Show timeline evidence, Jensen-Shannon feature divergence, and impossible travel detection.
3. **Compliance Drift Demonstration (8 mins)**:
   * Walk through the purpose-mismatch logic, synthetic scenarios, and commercial leakage valuation.
4. **Client-Tier Adaptive Recommendations (5 mins)**:
   * Show how the recommender automatically modifies actions, owners, and EV formulas for Defense vs. Enterprise vs. SMB clients.
5. **Live Multi-Device Telemetry Demo (5 mins)**:
   * Launch `scripts/dummy_app.py` live across team members' devices to demonstrate genuine ingestion and real-time alert generation.
6. **Q&A and Next Milestones (10 mins)**:
   * Collect Thales feedback on final integration, data thresholds, and pilot deployment opportunities.
