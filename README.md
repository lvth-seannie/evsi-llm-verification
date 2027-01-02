# When Is Checking Worth It?

**How LLM extraction errors affect verification decisions in maritime shipment delays**

*M.Sc. Intelligent Adaptive Systems, University of Hamburg, Winter 2026/27*

***Knowledge Processing Seminar (KPIS)***

- Code and Data for KPIS Seminar Paper.
- Authors: Vo Thien Hai Le, Sia Lee.

## Research area

A factory waits for a delayed shipment. It reads two short messages (a delay notice and a quote for an
expedited replacement), then decides whether to pay for a verification report and whether to wait or expedite.
The decision is made by a fixed EVSI controller: it buys the report only when the expected saving is larger than the fee.

We feed the same controller the facts in three ways and compare the decisions and costs:

| Condition | Where the facts come from |
|:---|:---|
| Clean | The true facts (reference) |
| LLM | `qwen3.5:4b` reads the messages |
| Rules | A regex parser reads the messages |

**RQ:** How do extraction errors change the verification decision of an EVSI-based controller,
and does an LLM extractor lead to better decisions and lower cost than a simple rule-based parser?

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

ollama pull qwen3.5:4b        # only once; afterwards check the ID (see Frozen Setup)
python3 -m pytest             # fast tests (add RUN_LLM_TESTS=1 to also test the LLM)
```

Without `data/processed/` (not shared), `test_case_files_match_the_code` fails; all other tests run.

### Run order

Run everything from the project root. Steps 1 to 3 are already done and frozen; rerun them only if an input changes.
They need the data files that are not shared (see [Data](#data)). Steps 4 to 6 work with the cases in `data/cases/`.

| Step | Command | Output |
|---|---|---|
| 1. Clean the data | `notebooks/01_data_cleaning.ipynb` | `data/processed/` |
| 2. Check feasibility | `notebooks/02_feasibility.ipynb` | `results/feasibility/` |
| 3. Generate cases | `python3 src/cases.py` | `data/cases/` |
| 4. Run the experiment | `python3 src/run_experiment.py` | `results/runs/<date>_<time>_heldout/` |
| 5. Error-injection test | `python3 src/error_injection.py` | `results/tables/` (tables 9 and 10) |
| 6. Analyse | `notebooks/03_results_analysis.ipynb` | `results/tables/`, `results/figures/` |

Useful options for step 4: `--split dev` (development cases), `--no-llm` (clean and rules only), `--repeats 3` (LLM runs per case).
LLM answers are cached, so a rerun takes seconds.

Step 5 needs no LLM and is also run by the notebook in step 6. The notebook reads the newest held-out run
and needs a run with the LLM, so run step 4 without `--no-llm` first.

### Paper figures

Section 7 of `notebooks/03_results_analysis.ipynb` creates Figures 2 to 5 in `results/figures/`.

| Paper | File | Shows |
|---|---|---|
| Fig. 1 | `fig_study_design.tex` | Study design (LaTeX diagram, compile with pdfLaTeX) |
| Fig. 2 | `fig_wording_families.pdf` | Accuracy and changed decisions per wording family |
| Fig. 3 | `fig_parser_errors.pdf` | Parser errors by type and how often they change the decision |
| Fig. 4 | `fig_error_injection.pdf` | Changed decisions by size of the error (exploratory) |
| Fig. 5 | `fig_extra_cost.pdf` | Extra cost compared with the true facts, per setting |

## Project structure

```
evsi-llm-verification/
├── README.md
├── requirements.txt           exact package versions
├── .gitignore                 keeps .venv/, data/raw/ and results/cache/ out of git
│
├── data/
│   ├── raw/                   original downloads, never edited, not shared
│   ├── processed/             cleaned tables (evsi_baseline_dt.csv, parameter_table.csv, ...)
│   └── cases/                 24 development + 240 held-out cases, selection log and summary
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_feasibility.ipynb
│   └── 03_results_analysis.ipynb
│
├── src/
│   ├── config.py              all paths and assumed numbers in one place
│   ├── feasibility_check.py   parameter grid for the feasibility check
│   ├── controller.py          EVSI rule, reference policies, report, cost and regret
│   ├── cases.py               case generation and selection
│   ├── templates.py           message templates and wording families
│   ├── extract_llm.py         LLM extractor (Ollama, JSON schema, cache, log)
│   ├── extract_rules.py       rule-based parser
│   ├── validates.py           shared validation and fallback
│   ├── metrics.py             accuracy, decision changes, error types, bootstrap
│   ├── run_experiment.py      runs all conditions, settings and policies
│   └── error_injection.py     changes one true fact by a fixed amount (exploratory test)
│
├── prompts/
│   ├── extract_status_v1.txt  delay notice -> delay in days
│   └── extract_quote_v1.txt   quote -> price and lead time
│
├── tests/                     run with: python3 -m pytest
│
└── results/
    ├── cache/                 raw LLM answers and call log (not in git)
    ├── feasibility/           feasibility tables
    ├── runs/                  one folder per experiment run (not in git)
    ├── tables/                result tables (CSV; LaTeX versions not in git)
    └── figures/               paper figures (PDF and PNG; Fig. 1 as .tex)
```

## Frozen setup (freeze-v1, 21.11.2026)

| Item | Value |
|---|---|
| Ollama | `0.40.16` |
| Python Client `ollama` | `0.6.3` |
| Python | `3.11.14` |
| Model | `qwen3.5:4b`, ID `7f3251fa6878`, 4.5B parameters, quantization nvfp4, Apache 2.0 |
| Our Settings (`config.py`) | `thinking` off, `temperature` 0, `seed` 2026 (+ repeat number), `num_ctx` 4096 |
| Model Defaults | `presence_penalty` 1.5, `top_k` 20, `top_p` 0.95, `min_p` 0, `repeat_penalty` 1 |
| Prompts | `extract_status_v1.txt`, `extract_quote_v1.txt` (0 revision rounds; 72/72 on development cases) |
| Parser | `rules_v1` (2 rounds of rules; 72/72 on development cases) |
| Tests | All passed with `RUN_LLM_TESTS=1 python3 -m pytest`, incl. 3-seed stability on all development cases |

Before any held-out run, check that `ollama list` still shows ID `7f3251fa6878`.
If the ID differs, the model was updated and results are no longer comparable. Do not run `ollama pull` again.

After the freeze, these files stay unchanged: `config.py`, `cases.py`, `templates.py`, `controller.py`,
`validates.py`, `extract_rules.py`, `extract_llm.py`, the prompts and `data/cases/`.
A real bug fix gets its own commit with the reason, and the tests are rerun.

`error_injection.py` was added after the freeze and after the main run. It only reads the frozen files and does not change them.

## Key settings

| Parameter | Value | Note |
|---|-----|---|
| Stock buffer | 25 days | Most decision-relevant value in the feasibility check |
| Extra delay (long state) | 10 days | UNCTAD (2024) - about 31 vs. 41 days via Suez vs. Cape of Good Hope |
| Prior probability (long state) | 0.30 | Assumption (check: 0.45) |
| Downtime cost | 6,000 USD/day | Scenario setting (checks: 4,000 and 8,000) |
| Verification fee | 500 USD | Assumption (check: 2,000) |
| Report reliability | 0.85 | Assumption (checks: 0.70 and 0.95) |
| Replacement lead time | 7 days | No effect on decisions in our setting |
| Report delay | 1 day | No effect on decisions in our setting |

## Data

| Data | Source | Terms |
|---|---|---|
| Freight Price | [Xeneta Shipping Index by Compass, XSICFENE](https://www.compassft.com/indice/xsicfene/) | Reuse terms not verified |
| Transit Time | [World Bank LPI 2.0, LT_M](https://data360.worldbank.org/en/indicator/LT_M) | CC BY 4.0 |
| Delay and Reliability | [Sea-Intelligence, Global Liner Performance, issue 162](https://www.sea-intelligence.com/press-room/311-2024-global-schedule-reliability-trend-continuing-in-2025) | Reuse terms not verified |
| Long-state Delay | [UNCTAD, Review of Maritime Transport 2024, ch. 2](https://unctad.org/system/files/official-document/rmt2024ch2_en.pdf) | Cited value only |

Because the Xeneta and Sea-Intelligence terms are not verified, `data/raw/` and `data/processed/` are not in this repository.
`data/cases/` still contains delays and replacement quotes derived from these sources.

## Limits

- Messages are generated from templates, and costs are assumed scenario values. Results hold for this simulated setting only.
- The parser was built on the development cases by an author who knew all templates.
- Held-out cases of the seen wording families use the same sentence templates as the development cases and differ only in their
  values. The parser's 100% accuracy on them is therefore expected; only the unseen families test new wording.
- The error-injection test was added after the main run and is exploratory.
- One local LLM was tested, and it made only two errors. Harder, real messages are future work.

## License

The code in this repository is released under the MIT License (see `LICENSE`). The data keeps the terms of its sources (see [Data](#data)), and the model `qwen3.5:4b` keeps its own Apache 2.0 license.
