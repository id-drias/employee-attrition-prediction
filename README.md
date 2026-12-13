# Employee Attrition Prediction – Kaggle Playground S6E12

Predicting the probability that an employee leaves the company ([Kaggle Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12)). Synthetic tabular data: 699,689 training rows, 299,867 test rows, 27 features. Metric: ROC AUC (higher is better).

**Kaggle score: 0.83719** (public leaderboard), with a rank-average blend of LightGBM and XGBoost.

## Results

| Model | 5-fold CV AUC |
|---|---|
| Logistic regression (baseline) | 0.83105 |
| LightGBM | 0.83598 |
| LightGBM + engineered features | 0.83583 |
| XGBoost + engineered features | 0.83591 |
| **Blend (LightGBM + XGBoost)** | **0.83605** |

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

## Approach

1. **Exploration:** attrition rate by group for each categorical column, and leaver-vs-stayer differences for each numeric column
2. **Baseline:** logistic regression (standardised numeric columns, one-hot categories)
3. **LightGBM** with early stopping on validation AUC (about 500–1,100 trees per fold)
4. **Feature engineering, tested with CV:** burnout − engagement, burnout × overtime, income per working year, share of career at the company, promotion wait ratio
5. **XGBoost** as a second model
6. **Blend:** rank average of LightGBM and XGBoost. The submission is picked automatically as the option with the best CV AUC.

## What I learned

- **Gradient boosting beats the linear baseline** by about 0.005 AUC (0.8311 → 0.8360), thanks to non-linear effects and interactions that trees capture.
- **Not every feature idea helps.** The engineered features slightly lowered LightGBM's CV AUC (0.83598 → 0.83583): the trees already find these combinations in the raw columns. Testing each idea with CV is what showed it.
- **Blending gives a small but real gain** (0.83605 vs 0.83598). On a leaderboard where top scores are a few thousandths apart, that matters.
- **The validation is stable:** with 700k rows, the 5 folds stay within 0.0016 of each other (0.83510–0.83663).

## Next steps

- Drop the features that didn't help, and tune tree size and learning rate
- Add CatBoost, which handles categorical features in its own way
- Explore patterns specific to synthetic data (such as how numeric values are rounded), which top public notebooks use

## Repository

- `employee-attrition-prediction.ipynb`: the full notebook with outputs and charts (runs in about 16 minutes on a Kaggle CPU), committed automatically from Kaggle.

## Tools

Python · pandas · scikit-learn · LightGBM · XGBoost · Matplotlib · Kaggle Notebooks
