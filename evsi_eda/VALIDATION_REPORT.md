# Updated EDA: verification and validation

## Result

The revised package runs successfully from a clean extraction. The original inputs and results are preserved. The savings analysis passes an independent calculation. A numerical boundary issue in the new margin counts was found and corrected.

## Correction

The first version used raw floating-point comparisons for dollar bands. A value mathematically equal to $100 could land slightly above $100 and be excluded from the “within $100” count. The corrected version uses the same absolute $0.0000001 tolerance as the decision rules. Histogram values within that tolerance of a bin edge are assigned to the edge before binning.

| Verification margin within $100 | Before | Corrected |
|---|---:|---:|
| Full grid | 26.30% | 28.82% |
| Baseline slice | 23.43% | 27.64% |

The savings amounts, purchase decisions, and headline verification shares are unchanged. The margin tables, notebook, HTML, plots, and script have been refreshed. These bands are diagnostics, not extraction-error probabilities. A $100 fee with zero benefit itself produces a $100 margin.

## Checks completed

- Extracted the delivered ZIP into a clean working directory and reran all analysis code.
- All four data files match the original uploaded ZIP byte for byte.
- Reproduced 23 unchanged table files byte for byte, including monetary_summary.csv; the newly corrected boundary-count tables are checked independently.
- Notebook code and run_eda.py have identical parsed syntax. All ten code cells executed without errors.
- All eight embedded figures decode correctly and match the standalone PNG files. The corrected margin plot was visually inspected.
- Rebuilt the HTML from the corrected notebook and checked its eight embedded images. Browser rendering was not tested.
- Independently reproduced all 11,664 original settings, all 11,664 stable-comparison settings, and all 7,776 focused settings. Maximum share difference: 1.11e-16.
- Repeated the existing 2,000 random/boundary scenarios (16,000 cases). Maximum cost difference: 2.33e-10 USD.
- Extended validate_eda.py to independently check savings, purchase counts, action and verification margin bands, numerical ties, histogram counts, and all published summaries across every full-grid setting and all three year slices: 34,992 setting–year rows.
- Maximum difference in independently calculated dollar totals: 5.96e-08 USD. Count checks match exactly.

## Meaning and limits

These checks verify the implementation and reproducibility under the supplied assumptions. They do not establish that replacement costs, delay states, report properties, or source joins are empirically realistic. The original raw files and cleaning pipeline remain unavailable. No LLM performance or real-world policy saving is validated by this EDA.

The notebook was executed sequentially in Python. A Jupyter kernel and formal nbformat schema validator were unavailable; notebook structure, code, saved outputs, and images were checked directly.

## Reproduce

From the extracted evsi_eda directory:

```bash
MPLBACKEND=Agg python run_eda.py
python validate_eda.py
```

The first command refreshes tables and figures. The second checks them against the independent implementation and writes tables/validation_results.json. Notebook and HTML outputs are saved snapshots.

## Additional review of arithmetic and experimental coverage

An exact integer implementation checked all 11,664 full-grid settings, covering 52,488,000 case–setting pairs. In this supplied grid, state costs are whole dollars and probability products are hundredths, so joint expected costs can be evaluated in integer cents. No floating-point tolerance is used for its decision, tie, margin, or histogram comparisons. All counts agree with the corrected outputs. The largest difference in aggregated dollar totals is $5.96e-8, due to floating-point summation in the EDA. Run `python audit_exact.py`; results are saved in tables/exact_arithmetic_audit.json.

Three issues need to be clear before the experiment is frozen:

1. **Timing does not affect the baseline or focused sweep.** The maximum replacement arrival after verification is 19 days, below the 25-day baseline and the smallest focused buffer of 22 days. All nine replacement-lead-time/verification-duration combinations are equivalent at fixed other inputs. Removing them leaves 144 baseline combinations and 864 focused combinations. The full grid includes some timing effects at buffer 15, but the baseline/focused findings cannot support sensitivity claims about these time parameters.
2. **The $100 verification-margin band is mostly a fee effect.** Of the full-grid pairs within that band, 98.26% have exactly zero benefit before the fee (95.61% in the baseline slice). Their gap is the $100 fee. Only 0.50% of all full-grid pairs, or 1.21% of baseline pairs, are within $100 and have nonzero benefit. These figures do not measure extraction-error vulnerability; specific input perturbations are still needed.
3. **The baseline transit-time interpretation needs justification.** The model adds schedule-relative delay to a remaining-time baseline derived from observed mean transit. The supplied files do not establish that the mean excludes delay. Possible double counting is a modelling concern to resolve against source definitions, not a proven data error.

The notebook now states these limitations where the relevant findings are discussed. The savings and purchase rates are unchanged. The analysis is verified for the supplied model, but its assumptions and final experiment are not empirically validated.
