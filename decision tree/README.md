## Model Overview: Predicting Employee Burnout with a Decision Tree

This project uses a decision tree regressor to predict an employee's burn rate (a continuous score from 0 to 1) from workplace and personal attributes. The model is built in `FinalDecisionTree.ipynb` using the employee burnout dataset (`employee_burnout_cleaned.csv`, 21,626 records).

### Approach

**Preprocessing**
- Dropped `employee_id`, which is an identifier with no predictive value.
- Extracted `joining_year` from `date_of_joining`, then dropped the raw date.
- One-hot encoded `gender`, `company_type`, and `wfh_setup_available` (`drop_first=True`).
- No scaling or imputation was applied. Decision trees are scale-invariant and handle missing values natively.
- Split the data 80/20 into training and test sets (`random_state=42`).

**Modeling**
1. Trained a baseline `DecisionTreeRegressor` with `max_depth=4`.
2. Tuned the tree with `GridSearchCV` (5-fold cross-validation, scored on R²) over 96 combinations of `max_depth`, `min_samples_split`, and `min_samples_leaf`. Tuning used the training set only, so the test set stayed untouched until final evaluation.

### Final Model Parameters

| Parameter | Baseline | Tuned |
|---|---|---|
| `max_depth` | 4 | 8 |
| `min_samples_leaf` | 1 (default) | 10 |
| `min_samples_split` | 2 (default) | 2 |

### Results

| Metric | Baseline (depth 4) | Tuned (depth 8) |
|---|---|---|
| Train R² | 0.8562 | 0.9089 |
| Test R² | 0.8552 | 0.9035 |
| Test MAE | 0.0568 | 0.0477 |
| Test RMSE | n/a | 0.0606 |

The tuned model explains about 90% of the variance in burn rate on unseen data and predicts to within roughly 0.05 on average on the 0–1 scale.

### Key Findings

- **Strongest predictor:** In the baseline tree, `mental_fatigue_score` drove nearly all splits, with `resource_allocation` adding a secondary effect at moderate-to-high fatigue levels. Burn rate rises steadily with fatigue, from near 0 at very low scores to about 0.88 at the highest.
- **Underfitting resolved:** The depth-4 baseline was too simple and produced coarse, step-like predictions. Allowing more depth improved both train and test scores.
- **No meaningful overfitting:** Train and test scores are nearly identical (R² 0.9089 vs. 0.9035; RMSE 0.0601 vs. 0.0606). The minimum leaf size of 10 regularizes the deeper tree.

### Strengths and Limitations

**Strengths:** strong accuracy, good generalization, minimal preprocessing, and a more transparent structure than ensemble methods.

**Limitations:**
- The tuned tree (up to 256 leaves) is much harder to read than the 16-leaf baseline.
- Single decision trees can be unstable, so small data changes may shift split points.
- Performance is measured on a single train/test split.
- Mental fatigue is likely a closely related measure of burnout rather than an independent cause, so results show association, not causation.
- The reported feature rules come from the baseline tree. Feature importances for the tuned tree are a natural next step.

### Possible Next Steps

- Report `feature_importances_` and key rules for the tuned tree.
- Evaluate with repeated cross-validation to quantify variability.
- Compare against a random forest or gradient boosting model.
