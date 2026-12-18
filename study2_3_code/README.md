# Code for Studies 2 and 3 (ATXAI)

Python 3.13 and the versions in `requirements.txt` were used.

    pip install -r requirements.txt
    python tests.py          # 18 checks against known answers, about 1 minute
    python summarize.py      # every Study 2 number in the paper, from the stored results
    python llm_grade.py      # every automatic Study 3 number for the Claude and SmolLM2 texts
    python llm_grade_new.py  # Table 8 and Table S13: all eight narrators, including the reading codes

`results/summary.txt` holds the output of `summarize.py`.

## Repeat Study 2 from scratch (about 15 minutes on two CPU cores)

Copy `results/` to `published/` first, because the scripts overwrite it.

    python causal.py
    python contract.py
    python splits.py GermanCredit:50
    python splits.py Adult:10
    python splits.py BankAdditional:10
    python splits.py BankNoDuration:10
    python verify.py results published      # should end with ALL MATCH

Two later additions:

    python sensitivity.py GermanCredit:50 Adult:10 BankNoDuration:10 BankAdditional:10   # about 15 minutes
    python study1_extra.py GermanCredit Adult BankNoDuration                             # needs scikit-learn 1.6.1, 15-20 minutes

`study1_extra.py` uses the models in `../study1_code`. It measures robustness to missing and noisy inputs, and compares
explanations of the random forest with those of the ensemble.

## Version 7 additions (Google Colab)

`colab/ATXAI_Remaining_Experiments_v2.ipynb` was run in Google Colab with a T4 GPU (Runtime > Run all). It
- downloads Bank Marketing (bank-full), Default of Credit Card Clients, CDC Diabetes Health Indicators and
  Predict Students' Dropout with `ucimlrepo`, and runs `splits.py` on them with the Study 2 versions
  (`splits_*`, `fair_*`, `weights_*`, `info_*` for BankFull, CreditDefault, Diabetes, StudentDropout; `variables_*` are the UCI descriptions);
- reruns Study 1 on Bank Marketing with scikit-learn 1.6.1 (`study1_bank_check.csv`, `Q2_validation_ensemble_weights_Bank.csv`);
- runs the Study 3 prompts with Qwen2.5-7B-Instruct, Mistral-7B-Instruct-v0.3 and Phi-4-mini-instruct (4-bit, three runs)
  and Gemini 3.8 Flash through Colab's built-in access (`llm_outputs/run*/{model}.json`).
Its logs are in `results/colab_log_*.txt`. The four added datasets are not stored here; the notebook downloads them.
`summarize.py` now also prints the eight-setting tables (function `extended`).

## Study 3 (LLM narrators)

- `results/llm_outputs/`: the two prompts (`brief_*`), the inputs (`records_*`) and all texts, by run. Files A and B use the contract prompt, C the free prompt.
- `results/llm_records.json`: the records, with the altered ones marked. `llm_records.py` rebuilds them.
- `results/llm_free_coding.csv`: the false "outweighs" claims in the Claude texts found by reading.
- `results/llm_free_coding_new.csv`, `llm_free_largest_item_run1.csv`, `llm_free_opening_new.csv`: reading codes for the four
  narrators added in version 7 (claims about which side prevails, direction of the largest item in run 1, German Credit openings).
  All reading was done by an AI assistant (Claude Opus 5.5); an author should repeat it.
- `run_smollm.py`: reruns the open model locally, with no API key. Delete its output files first.
- `llm_test.py`: optional; applies the checks to any other LLM through an API key.

The Claude texts cannot be reproduced word for word, because LLM output varies between runs.

## Data

UCI Adult, Statlog German Credit and Bank Marketing (bank-additional-full), taken from public GitHub mirrors. The four datasets added in version 7 are downloaded by the Colab notebook.
Row and class counts are checked in `tests.py`. Compare the files with the UCI originals before publishing.
