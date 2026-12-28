# Dataset Notes — SGCC Electricity Theft Detection

- **Benchmark:** State Grid Corporation of China (SGCC) smart-meter dataset, introduced by
  Zheng et al. (*IEEE Transactions on Industrial Informatics*, 2018).
- **Download Source:** Kaggle (`bensalem14/sgcc-dataset`, `data set.csv`).
- **Scope:** ~42,372 consumers across 1,035 daily kWh readings (2014-01-01 to 2016-10-31).
- **Columns:** `CONS_NO` (anonymised meter ID), `FLAG` (`0` = normal, `1` = labelled theft, ~8.5%),
  and daily consumption headers (sorted chronologically by `src/preprocess.py`).

## Key Limitations & Responsible Use
1. **Severe Class Imbalance (~8.5% positive):** Models are evaluated on PR-AUC, ROC-AUC,
   Precision, Recall, F1-score, and Top-K inspection lift rather than raw accuracy.
2. **Missing Readings:** Smart-meter dropouts appear as `NaN` and are retained as explicit
   features (`missing_reading_ratio`, `longest_missing_streak_ratio`) rather than replaced with 0.
3. **Screening Signal Only:** High risk scores prioritise human/field inspection and are **not**
   legal proof of electricity theft (vacant homes, seasonal changes, or faulty meters can look similar).
