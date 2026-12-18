# ATXAI-LLM: Code for Questions 1–3

This package contains a focused Python script based on the user's original
`ATXAI_LLM_Complete_Research_Code.ipynb` implementation.

## What it covers

1. **Q1 – Feature reference / missing-value imputation**
   - Numeric: median
   - Categorical: most frequent value (mode)
   - Numeric scaling: `StandardScaler(with_mean=False)`
   - Categorical encoding: `OneHotEncoder(handle_unknown="ignore")`
   - Preprocessing is fitted within the model pipeline on training data.

2. **Q2 – Study 1 protocol**
   - Stratified 60% train / 20% validation / 20% test split
   - Random seed 42
   - Baseline models and hyperparameters copied from the original notebook
   - Adaptive weights derived from validation ROC-AUC:
     `w_i = max(0, AUC_i) / sum_j(max(0, AUC_j))`
   - Uniform weights are used only if the sum of non-negative scores is zero
   - Classification threshold: 0.5
   - Exports actual per-dataset weights and test metrics.

3. **Q3 – SHAP figure protocol**
   - Random Forest baseline
   - `shap.TreeExplainer`
   - Up to 150 randomly selected test instances per dataset
   - Random seed 42
   - Exports SHAP summary figures and a CSV with actual sample counts.

## Run in Google Colab

```python
!pip -q install ucimlrepo shap xgboost scikit-learn pandas numpy matplotlib
```

Upload `atxai_q1_q3_reproducibility.py` to Colab, then run:

```python
%run atxai_q1_q3_reproducibility.py
```

The script downloads the UCI datasets and runs the experiments. Internet access
is required. XGBoost is included only if its import succeeds.

## Output folder

`ATXAI_Q1_Q3_Results/`

Important outputs:
- `Q1_preprocessing_protocol.json`
- `Q2_study1_protocol.json`
- `Q2_split_counts.csv`
- `Q2_validation_ensemble_weights.csv`
- `Q2_all_model_test_metrics.csv`
- `Q3_SHAP_run_details.csv`
- `figures/shap_summary_*.png`
- `runtime_library_versions.json`

## Integrity notes

- The script computes metrics and weights at runtime; it does not insert
  fabricated results.
- Adult target labels are normalized to remove trailing periods/whitespace
  before binary encoding (for example, `>50K.` and `>50K` are treated as
  the same label). This is a defensive data-cleaning correction to the original
  notebook's Adult target handling.
- The runtime package versions may differ from those previously observed in
  the user's Colab session. Use the versions exported by this run when describing
  the final reproducibility environment.
- Q1's median/mode values describe imputation rules, not SHAP background values.
- The script uses the same original train/validation/test design; it does not
  substitute the later repeated-CV code.
