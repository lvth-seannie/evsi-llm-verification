# EVSI LLM Verification

This repository contains analyses and validation artifacts for the EVSI
LLM-verification project.

## EVSI exploratory data analysis

The [`evsi_eda`](evsi_eda/README.md) folder contains the executed notebook,
Python scripts, input data, generated tables, and validation reports.

To rerun the analysis:

```bash
cd evsi_eda
python run_eda.py
python validate_eda.py
python audit_exact.py
```

Open [`evsi_eda/EVSI_EDA.html`](evsi_eda/EVSI_EDA.html) to review the executed
analysis without installing Jupyter.

> The included source data is intended for project review and should not be
> redistributed publicly until its terms have been confirmed.