# Cost-Sensitive Information Verification for LLM Agents in Maritime Supply Chain Disruptions

**University of Hamburg - Winter 2026/27**

**MSc Intelligent Adaptive Systems** | Joint KPIS + BIAI Research Proposal

## 1. Aim

- Our priority is a publishable KPIS experimental paper.
- BIAI will be a separate, focused review. 
- Both must independently satisfy their seminar requirements. 
- Publication and custom-topic approval are not guaranteed.
  
## 2. Research Questions
  
### KPIS 
How do LLM interpretation errors and source unreliability impact the Expected Value of Sample Information (EVSI) during maritime supply-chain disruption mitigation?

### BIAI
How do neural and biologically inspired computational models determine when to gather additional information and when to commit to a decision?

## 3. KPIS: Empirical Study
### 3.1. Scenario
A critical maritime shipment delay may cause factory downtime. A system chooses whether to pay a " verification fee" (representing labor or premium API telemetry) for an additional status report, then decides to Wait or Expedite a replacement. The setting serves as a simulated proxy of supply chain disruption.

### 3.2. Methodology
We utilize a Trace-Driven Simulation (Semi-Synthetic Data), grounding baseline routes and freight costs in real public maritime datasets, over which we programmatically inject synthetic disruptions. Two bounded LLM extraction roles read messy, semi-synthetic shipment statuses and replacement quotes. A Python controller validates their outputs and calculates the cost-minimizing action within the constrained model. We compare the exact same 240 cases using perfect structured data (control) versus LLM-extracted contents (variable) to isolate extraction errors. No autonomous agent negotiation, model training, live integrations, or database infrastructure.

### 3.3. Policies
(1) Never verify; (2) Always verify; (3) LLM chooses whether to verify; (4) Expected Value of Sample Information (EVSI) rule. The EVSI policy checks only when the expected reduction in decision loss exceeds the verification fee. Every policy uses the same final-action rule.

### 3.4. Core Design
Baseline transit times and maritime freight costs are sampled from empirical open datasets. We inject synthetic disruption parameters: downtime penalty multipliers, alternative air-freight premiums, and verification fees. We use 24 development cases and 240 held-out cases, paired across policies and conditions. Text templates include plain statements, negation, and explicitly superseded updates. Before freezing the design, we will verify that the parameter variances are wide enough to change the optimal action across cases.

### 3.5. Primary Outcome 
Paired differences in actual simulated total cost (downtime loss, replacement cost, plus verification fees). We will also report checking disagreements, extraction errors, fallback frequency, and results stratified by verification fee and source reliability. We use paired case-level bootstrap intervals and describe wording-family results without claiming broad language generalization.

### 3.6. Validity Safeguards
Test the Bayesian and EVSI calculations mathematically; audit generated held-out text for ambiguity; freeze prompts, model settings, case generation, and analysis after the pilot. 

We will log failed outputs, seeds, calls, and costs. EVSI optimality under correct inputs serves as a mathematical baseline, not our claimed discovery.

## 4. Intended Scientific Contribution
We aim to demonstrate the sensitivity of EVSI calculations to LLM extraction errors and source unreliability in semi-synthetic environments. Existing research addresses value-based clarification and unreliable tool-calling; novelty is a question to investigate, not a fact to assert. The contribution will be demonstrated by measuring how textual misinterpretation alters verification choices and artificially inflates downstream decision costs compared to prior work.

## 4. BIAI: Neural Models of Active Information Seeking

### Working Title: Neural Models of Active Information Seeking: How Agents Decide When to Sample and When to Stop.

Focus the review on neural evidence-accumulation mechanisms and learned neural information-sampling models, using cost-sensitive Bayesian decision models as theoretical background rather than treating them as inherently bio-inspired. 

Compare how models respond to sampling cost, evidence reliability, and stopping decisions. Review approximately 12–16 selected primary studies and record search limits. 

Distinguish mathematical predictions, behavioral evidence, neural implementation, and neural evidence in a comparison matrix. Produce the required 10-page BIAI survey.

## 5. Publication and Work Plan

### 5.1. KPIS Target
NAACL 2027 Student Research Workshop, Research Papers category, short archival paper (up to 4 content pages). Student-led work in progress is eligible if it reports preliminary results; a proposal alone is not sufficient. Target mentorship by 16 November and submission by 11 January 2027 (23:59 Anywhere on Earth). Confirm the current official rules, anonymity, and student-status evidence before submission. If results are not strong enough, submit the seminar paper and consider a later venue.

### 5.2. Schedule
Dates        | Desc                 | 
:------------|----------------------|
**20.10**    | KPIS topic choice     
22.10 18:00  | BIAI topic priority       
27.10        | KPIS milestones   
03.11        | KPIS paper outline
05.11 18:00  | BIAI paper outline
08.11        | Development pilot
15.11        | Freeze core method
10.12 18:00  | BIAI paper draft
15.12        | KPIS results target
05.01        | KPIS draft paper
07.01 18:00  | BIAI review
12.01        | KPIS review
19.01        | KPIS final paper
21.01 18:00  | BIAI slides draft

- KP Seminar: Group 1 - Wednesday 16:15-17:45, HdI 02-646
- **KP Final Presentation: Wed 20 + 27 Jan 18:00 (Group 1)**

### 5.3. Responsibilities

Person     | Scope (Responsibilities) | Course     | 
:----------|--------------------------|------------|
Sea / Sia  | LLM Agents & Extraction: Code the LLM prompts, structured data extraction, and tool-calling boundaries. | KPIS |
Sea / Sia  | Data Generation: Build the trace-driven semi-synthetic data (injecting simulated text delays into real logistics baselines). | KPIS |
Sea / Sia  | Neural Mechanisms: Survey literature on neural evidence-accumulation (e.g., Drift-Diffusion models) and active sampling. | BIAI
Sia / Sea  | The Controller & Math: Code the Python EVSI controller, decision thresholds, and cost calculation logic. | KPIS |
Sia / Sea  | Evaluation Pipeline: Code the experimental testing loop, bootstrap intervals, and metric logging. | KPIS |
Sia / Sea  | Mathematical Theory: Survey literature on cost-sensitive Bayesian decision models and optimal stopping theories. | BIAI |
Both       | System Integration: Wire the LLM extractors (Seannie) to the EVSI controller (Sia) for the 240-case pilot and final run.	| KPIS |
Both       | Synthesis & Writing: Compile the BIAI evidence matrix, write the 10-page BIAI survey, and draft the 4-page NAACL paper. |	KPIS & BIAI |

#### Checklist
- [ ] Code / Experiments 
- [ ] Literature Review / Evidence Matrix
- [ ] Methodology
- [ ] Mathematics
- [ ] Results
- [ ] Writing. 
- [ ] References & AI Claims
- [ ] Use one accessible LLM for the core study. 
- [ ] Confirm API spending with the pilot (provisional ceiling €30).

**Prioritize advisor approval, reproducibility, and course submissions over optional features.**

## 6. Key References
* Dong et al. (2026), Value of Information for Human–Agent Communication — https://aclanthology.org/2026.acl-long.1987/
* To Call or Not to Call (2026 preprint) — https://arxiv.org/abs/2605.00737
* Kurfali & Östling (2025), Conflicting Needles in a Haystack — https://aclanthology.org/2025.emnlp-main.1742/
* CAVEAT (2026 preprint), reliability-aware verification — https://doi.org/10.21203/rs.3.rs-11035327/v1
* Gottlieb & Oudeyer (2018), active sampling — https://doi.org/10.1038/s41583-018-0078-0
* Kobayashi & Kable (2024), neural information seeking — https://doi.org/10.1016/j.neuron.2024.04.008
* D’Ambrogio et al. (2026), neural models of information gathering — https://doi.org/10.1038/s41593-026-02342-9
* NAACL SRW official call — https://2027.naacl.org/calls/srw/
