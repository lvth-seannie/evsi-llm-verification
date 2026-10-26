# EVSI EDA package

Open EVSI_EDA.html to read the executed analysis without installing anything.
Open EVSI_EDA.ipynb in Jupyter to edit and rerun, or run `python run_eda.py` from this folder.
Dependencies: Python 3, pandas, numpy, matplotlib, seaborn. Jupyter is needed only for interactive notebook use.

data/ contains unchanged copies of the four supplied input files. tables/ and figures/ contain generated outputs.
parameter_table_eda_v1.csv changes two explanatory notes only; numerical baseline parameters are unchanged.
The exploratory buffer sweep is not a frozen experiment or a selected held-out set.
The provided source terms are unresolved; this package is intended for the user's project review, not public redistribution.

The notebook was executed cell-by-cell in Python with captured outputs; no Jupyter kernel was available in the authoring environment.
Input SHA-256 hashes are recorded in tables/input_manifest.csv.

Validation update: read VALIDATION_REPORT.md. Run python validate_eda.py after the analysis. It checks the separate joint-probability implementation and writes tables/validation_results.json. Original grid summaries are preserved; feasibility_grid_stable_ties.csv and the focused sweep use conservative numerical tie handling.

## Savings and decision margins
The notebook, HTML, and Python script now include net savings, always-verify comparisons, year-specific monetary summaries, and cumulative decision-margin bands. New tables: monetary_and_margin_by_setting_year.csv, monetary_summary.csv, decision_margin_summary.csv, and purchased_savings_distribution.csv. Figures 07–08 show margins and purchased savings. These are expected-cost calculations under the supplied assumptions, not measured LLM performance.

Validation review: new monetary and margin outputs are now independently checked across every full-grid setting and year slice. Dollar-band and histogram boundaries use a 1e-7 USD tolerance; see VALIDATION_REPORT.md.

Additional audit: `python audit_exact.py` checks the full grid with exact integer arithmetic and diagnoses timing invariance and the zero-benefit mass in the $100 margin band. See the final section of VALIDATION_REPORT.md before choosing evaluation cases.
