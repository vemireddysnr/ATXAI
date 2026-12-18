# ATXAI: Adaptive and Trustworthy Explainable AI

Code, results and manuscript files for the paper
*An Adaptive and Trustworthy Explainable AI Framework Integrating Large Language Models, Causal Reasoning, and Hybrid Machine Learning for Intelligent Decision Support*
(AUTHORS, YEAR, JOURNAL; add the DOI when published).

ATXAI joins an adaptively weighted ensemble of five classifiers with feature attribution, a gated causal layer,
group diagnostics and an evidence contract for explanations written by a template or a large language model (LLM).

## Contents

| Folder | What it holds |
|---|---|
| `paper/` | LaTeX source (`main.tex`, `supplementary.tex`, `references.bib`, figures) and the compiled PDFs |
| `study1_code/` | Study 1: one run of the complete framework on Adult, German Credit and Bank Marketing, with its results |
| `study2_3_code/` | Study 2 (component tests over 130 repeated splits) and Study 3 (LLM narrators), with all results, LLM texts and reading codes |
| `study2_3_code/colab/` | Google Colab notebook for the added datasets, the Bank Marketing rerun and the open-weight and Gemini narrators |

Each code folder has its own README with the exact commands.

## Quick start

```bash
cd study2_3_code
pip install -r requirements.txt
python tests.py            # checks against known answers
python summarize.py        # every Study 2 number in the paper, from the stored results
python llm_grade_new.py    # Study 3 tables (Table 8 and Table S13)
```

Study 1 needs scikit-learn 1.6.1 to reproduce the published random forests; see `study1_code/`.

## Data

All datasets come from the UCI Machine Learning Repository (CC BY 4.0) and are cited in the paper:
Adult, Statlog German Credit, Bank Marketing (two releases), Default of Credit Card Clients,
CDC Diabetes Health Indicators, and Predict Students' Dropout and Academic Success.
The first three are included under `study2_3_code/data/`; the Colab notebook downloads the others.

## LLM outputs

All prompts, records and generated texts of Study 3 are in `study2_3_code/results/llm_outputs/`.
LLM output varies between runs, so the texts cannot be reproduced word for word.
Some free-text properties were coded by reading, by an AI assistant; the codes are supplied so that they can be checked.
No API key is stored in this repository. `llm_test.py` reads one from the environment if you want to test another model.

## Citation

See `CITATION.cff`. Please cite the paper and the datasets.

## License

Choose a license for the code (for example MIT) and add it as `LICENSE`. The datasets keep their own CC BY 4.0 license.
