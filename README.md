
## Frozen Setup (freeze-v1, 21.11.2026)

| Item | Value |
|---|---|
| Ollama | 0.40.16 |
| Python client `ollama` | 0.6.3 |
| Python | 3.11.14 |
| Model | `qwen3.5:4b`, ID `7f3251fa6878`, 4.5B parameters, quantization nvfp4, Apache 2.0 |
| Our settings (config.py) | thinking off, temperature 0, seed 2026 (+ repeat number), num_ctx 4096 |
| Model defaults left unchanged | presence_penalty 1.5, top_k 20, top_p 0.95, min_p 0, repeat_penalty 1 |
| Prompts | `extract_status_v1.txt`, `extract_quote_v1.txt` (0 revision rounds; 72/72 on development cases) |
| Parser | `rules_v1` (2 rounds of rules; 72/72 on development cases) |
| Tests | 34/34 passed with `RUN_LLM_TESTS=1 python3 -m pytest`, incl. 3-seed stability on all development cases |

Before any held-out run, check that `ollama list` still shows ID `7f3251fa6878`.
If the ID differs, the model was updated and results are no longer comparable.

```
evsi-llm-verification/
├── README.md                  start here
├── requirements.txt           pandas, numpy, ollama, pytest ... with versions
├── .gitignore                 .venv/, data/raw/, results/cache/
│
├── data/
│   ├── raw/                   original downloads, never edited, not in a public repo
│   │   ├── xeneta_shp_idx.csv
│   │   ├── wb_lt_m.csv
│   │   └── glp_issue162.xlsx
│   ├── clean/                 output of 01_data_cleaning
│   │   ├── evsi_baseline_dt.csv
│   │   ├── parameter_table.csv
│   │   └── ... (xeneta, wb, glp clean files)
│   └── cases/                 output of the case generator (frozen)
│       ├── dev_cases.jsonl          24 cases: message + clean facts + true state
│       ├── heldout_cases.jsonl      240 cases
│       └── selection_log.csv        which group each case came from
│
├── notebooks/                 exploration and figures, numbered in run order
│   ├── 01_data_cleaning.ipynb
│   ├── 02_feasibility.ipynb
│   └── 03_results_analysis.ipynb    tables and figures for the paper
│
├── src/                       the real code, imported by notebooks and scripts
│   ├── config.py              ALL assumed numbers in one place (c, f, r, p, buf, ...)
│   ├── feasibility_check.py
│   ├── controller.py          EVSI rule, Never and Always verify, final action, cost, regret
│   ├── cases.py               case generator + selection rule
│   ├── templates.py           message templates and wording families
│   ├── extract_llm.py         Ollama call, JSON schema, cache
│   ├── extract_rules.py       regex and date parser
│   ├── validate.py            shared validation + fallback
│   ├── metrics.py             flips, decision-critical errors, error types, bootstrap
│   └── run_experiment.py      runs all three conditions on a case file
│
├── prompts/
│   └── extract_v1.txt         the frozen prompt (never edit, make v2 instead)
│
├── tests/                     run with: pytest
│   ├── test_evsi.py           hand-checked cases, useless report gives EVSI 0
│   ├── test_policies.py       sanity checks for Never, Always, EVSI
│   ├── test_parser.py
│   └── test_pipeline.py       5 cases end to end
│
└── results/
    ├── cache/                 raw LLM responses (so reruns cost nothing)
    ├── runs/                  one folder per run: config, model tag, seed, outputs
    ├── feasibility_grid.csv
    ├── feasibility_central.csv
    └── figures/

```