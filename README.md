# Replication package: "Counts over Coverage: Deadline Effects of a Rural Insurance Mandate in India"

This package reproduces all numbers and figures of the paper.

## Contents

| Path | What it is |
|---|---|
| `data/rural_quota_dataset.csv` | Dataset: one row per life insurer and quarter, financial years 2011 onward |
| `data/insurer_year.csv` | One row per insurer and year: annual rural and total new policies, the required rural share, whether the annual total is confirmed by an outside figure, and IRDAI's micro-insurance counts |
| `data/data_dictionary.csv` | Meaning, unit and source of every column of the dataset |
| `code/analysis.py` | All estimates, tables and in-text numbers |
| `code/figures.py` | All figures |
| `code/estimation.py` | Fixed-effects least squares, insurer-pairs bootstrap, wild cluster bootstrap |

## How to run

Python 3.10 or later with `numpy`, `pandas` and `matplotlib`.

```
python3 code/analysis.py
python3 code/figures.py
```

Output is written to `output/`: `results/` (one CSV per table, `estimates.csv` with every regression, `numbers.csv` with every number quoted in the text), `tables/` (LaTeX), `figures/` (PDF and PNG) and `numbers.tex`. Random seeds are fixed so output is consistent.

| Paper item | Output |
|---|---|
| Summary statistics | `tables/tab_summary.tex`, `results/summary_statistics.csv` |
| Insurer-quarters by quota position | `tables/tab_means_by_position.tex` |
| Catch-up by quarter | `tables/tab_catchup.tex`, `results/catchup.csv` |
| Composition, depth, robustness | `tables/tab_composition.tex`, `tab_depth.tex`, `tab_robustness.tex` |
| Persistency | `tables/tab_persistency.tex` |
| Required share | `tables/tab_steps.tex` |
| Micro-insurance and compliance | `tables/tab_micro.tex`, `results/micro_dependence.csv` |
| Counted versus covered | `results/counted_vs_covered.csv` |
| The 2024 change | `tables/tab_change2024.tex` |
| Coverage by insurer | `tables/tab_coverage.tex` |
| Fourth-quarter seasonality | `tables/tab_seasonality.tex`, `results/seasonality_q4_shares.csv` |
| Figures | `figures/fig_*.pdf`, `results/figure_values.csv` |

## Notes

- A financial year is named by the calendar year in which it ends: 2017 is April 2016 to March 2017. Quarter 4 is January to March.
- Individual business only. Money is in rupees. A blank cell means the figure is not available.
- One insurer, Sahara India Life, is not in the data.

## Data Source

The dataset is built from the quarterly public disclosures ("L-forms") that Indian life insurers post on their websites under IRDAI's disclosure rules: form L-25 (rural and urban new business), L-36 (new business by premium band), L-22 (persistency) and L-38 (new business by channel). Each form is read by a program with one explicit layout specification per insurer and period. We use figures from these if the arithmetic printed on its own page holds (for example rural plus urban equals total, and year-to-date figures equal the sum of quarters); filings that contradict themselves are left out and not repaired. The required rural share is assigned from the regulations and each insurer's year of operation. Micro-insurance counts and the annual figures used for confirmation are from IRDAI's Handbook on Indian Insurance Statistics 2024-25 and annual reports.