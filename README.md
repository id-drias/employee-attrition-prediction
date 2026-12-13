# Employee Attrition Prediction – Kaggle Playground S6E12

Predicting the probability that an employee leaves the company ([Kaggle Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12)). Synthetic tabular data: 699,689 training rows, 299,867 test rows, 27 features. Metric: ROC AUC (higher is better).

**Best Kaggle score: 0.83849** (public leaderboard) with v2: synthetic-data features, target encoding, GLM-start LightGBM and XGBoost, stacked.

## Results

| Version | Approach | 5-fold CV AUC | Public leaderboard |
|---|---|---|---|
| v1 | LightGBM + XGBoost, rank average | 0.83605 | 0.83719 |
| **v2** | **Synthetic-data features + target encoding + GLM-start LightGBM + XGBoost, stacked** | **0.83692** | **0.83849** |

**v2 models**

| Model | CV AUC |
|---|---|
| GLM (logistic regression on target encodings) | 0.83374 |
| XGBoost (depth 3) | 0.83655 |
| GLM-start LightGBM | 0.83685 |
| Rank average (LightGBM + XGBoost) | 0.83691 |
| **Stacking (all three models)** | **0.83692** |

**v1 models**

| Model | CV AUC |
|---|---|
| Logistic regression | 0.83105 |
| LightGBM | 0.83598 |
| LightGBM + ratio features | 0.83583 |
| XGBoost + ratio features | 0.83591 |
| Blend (LightGBM + XGBoost) | 0.83605 |

## What drives attrition

17.8% of employees in the training data leave. Biggest differences between leavers and stayers (difference in averages, in standard deviations):

| Feature | Leavers vs stayers |
|---|---|
| Engagement score | −0.99 |
| Burnout score | +0.99 |
| Manager support score | −0.76 |
| Work-life balance score | −0.65 |
| Overtime hours per week | +0.63 |
| Performance rating | −0.50 |
| Salary hike % | −0.44 |
| Years since promotion | +0.32 |

Leavers are more burnt out and less engaged, work more overtime, feel less supported by their manager, and get smaller raises. These are correlations in synthetic data, not proven causes.

## How v2 works

1. **Synthetic-data features.** Most numeric columns have fewer than 350 distinct values across a million rows, so each exact value can be treated as a category. New features: how often each exact value appears (train + test), the integer part and first decimal of the 11 decimal columns, and the hundreds and last two digits of the monthly income.
2. **Out-of-fold target encoding** of 49 columns (every numeric column, every digit feature, and 4 column pairs): each value is replaced by the smoothed attrition rate observed for it. Inside every CV fold, the training rows are encoded with a nested 5-fold split, so no row ever sees its own label.
3. **GLM:** logistic regression on the target encodings.
4. **GLM-start LightGBM:** LightGBM starts from the GLM's prediction (`init_score`, out-of-fold for the training rows) and only learns what the linear model missed, with very shallow, strongly regularised trees (6 leaves, 1,500–2,200 trees per fold).
5. **XGBoost** with depth-3 trees (1,000–1,800 trees per fold).
6. **Stacking:** a logistic regression combines the three models' out-of-fold predictions. The submission is the option with the best CV AUC.

Runtime: about 36 minutes on a Kaggle CPU notebook.

## What I learned

- **Understanding the data beat bigger models.** Features built around the synthetic data's exact values, plus target encoding, took CV from 0.83605 to 0.83692 and the leaderboard from 0.83719 to 0.83849.
- **A linear model makes a strong starting point.** On its own it reaches 0.83374; letting LightGBM learn only what it missed gave the best single model (0.83685).
- **Shallow trees work best here** (6 leaves, depth 3): the signal is mostly additive, plus a few interactions.
- **Target encoding must be done out-of-fold**, otherwise a row's own label leaks into its features and validation scores become misleading.
- **Not every idea helps:** the ratio features in v1 slightly lowered CV, so v2 dropped them.
- **Cross-validation tracked the leaderboard:** both improved together from v1 to v2.

## Repository

- `employee-attrition-prediction.ipynb`: the v2 notebook with all outputs and charts, committed automatically from Kaggle. v1 is in the commit history.

## Credits

The synthetic-data features, the column pairs used for target encoding and the GLM-start boosting idea were shared in public notebooks and discussions of this competition. The implementation is my own.

## Tools

Python · pandas · NumPy · scikit-learn · LightGBM · XGBoost · SciPy · Matplotlib · Kaggle Notebooks
