# Causal inference and treatment targeting

This project analyzes a randomized email experiment to answer two questions:
(1) Does sending a men's-merchandise email increase website visits?
(2) Can a targeting model outperform a simple customer-recency rule at a fixed contact budget?

## Data and design

The [Hillstrom email marketing experiment](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) includes 64,000 customers assigned to three experimental arms. This analysis compares **Men's E-Mail** with **No E-Mail** (42,613 records), using `visit` as the binary outcome. The women's-email arm represents a different treatment and is excluded.

Features are restricted to pre-campaign information. Post-treatment `conversion` and `spend` are excluded from the predictors. An 80/20 stratified split separates model development (34,090 rows) from a holdout evaluation (8,523 rows).

## Methods

- Data preparation: type conversion, missing-value imputation, and one-hot encoding, with transformations fit inside the model pipeline.
- Outcome models: separate histogram gradient-boosting classifiers for treatment and control.
- ATE estimation: five-fold cross-fitting with a custom augmented inverse-propensity weighted (AIPW) estimator. The propensity is 0.5 by randomized design.
- Model checks: out-of-fold Brier score, log loss, AUC, and probability calibration.
- Heterogeneity: exploratory AIPW subgroup contrasts with Holm-adjusted p-values and Bonferroni family-wise confidence intervals for the three specified comparisons.
- Policy analysis: compare predicted-uplift targeting, a recent-customer rule, and random targeting at equal contact budgets. The plots give **pointwise**, not simultaneous, confidence intervals.

## Reproduce

Python 3.11+ is recommended. Run from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m scripts.download_data
python -m scripts.run_experiment --data data/raw/hillstrom.csv --output results
mkdir -p results/diagnostics
python -m scripts.run_diagnostics --data data/raw/hillstrom.csv --output results/diagnostics
```

The original CSV is downloaded into `data/raw/` and is not committed. A mirror of the original file is [available here](https://github.com/W-Tran/uplift-modelling/blob/master/data/hillstrom/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv).

The analyzed raw CSV had SHA-256 `27bab8c5d3669f26ec08ebb50a0a78317542f29501156f2e2af6781fab4cd7e2`. The recorded run used seed 42 and 70 boosting iterations; Python package versions are recorded in `results/metrics.json`.

## Results

| Estimate | Result |
| --- | ---: |
| Training RCT ATE | +7.57 percentage points |
| Training cross-fitted AIPW ATE | +7.58 pp; 95% CI [+6.85, +8.31] |
| Holdout model targeting vs random, 50% budget | -0.50 pp; 95% CI [-1.24, +0.24] |
| Holdout model targeting vs recent-customer rule, 50% budget | -1.24 pp; 95% CI [-2.23, -0.25] |

The out-of-fold outcome models improve Brier score and log loss over constant-rate baselines, but their discrimination remains moderate (AUC 0.636 control; 0.608 treatment). Of three exploratory subgroup contrasts, none is significant at the 5% family-wise level after adjustment.

**Interpretation:** Email contact has a positive average effect on website visits. This does not establish that model-based *individualized targeting* improves allocation decisions. At a 50% contact budget, the selected model does not outperform the recent-customer baseline on the inspected holdout sample.

**Limitations:** This evaluates visits, not marketing profit. Reported standard errors use normal approximations and do not fully reflect model-selection uncertainty. The holdout has already been inspected; it should not be reused as a new untouched test set after model tuning. The subgroup contrasts are exploratory.

## Code and output

- `src/causal_uplift/data.py` — data loading and validation
- `src/causal_uplift/estimation.py` — cross-fitting, AIPW, uncertainty estimates
- `src/causal_uplift/policy.py` — fixed-budget policy selection and evaluation
- `src/causal_uplift/diagnostics.py` — OOF diagnostics, subgroup contrasts, policy comparisons
- `scripts/run_experiment.py`, `scripts/run_diagnostics.py` — reproducible analyses
- `tests/` — unit and smoke tests
- `results/` — selected real-data summaries and plots; logs and raw CSV are not committed
