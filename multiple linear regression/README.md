# Multiple Linear Regression

## Objective

Multiple Linear Regression was implemented as an interpretable baseline model for predicting employee Burn Rate using employee characteristics and workplace-related factors.

## Methodology

- Approximately 80/20 training and testing split
- 17,300 training observations
- 4,326 holdout observations
- Median imputation for numerical variables
- Most frequent imputation for categorical variables
- One-hot encoding
- Numerical feature standardization
- Employment date feature engineering
- Five-fold cross-validation
- Regression coefficient analysis
- Permutation feature importance

## Model Performance

| Metric | Result |
|---|---:|
| R² | 0.8678 |
| MAE | 0.0535 |
| RMSE | 0.0710 |
| Cross-Validation R² | 0.8710 |
| Cross-Validation R² Standard Deviation | 0.0028 |

## Key Findings

- The model explained approximately 86.78% of the variation in employee Burn Rate.
- Mental Fatigue Score had the largest positive coefficient among standardized numerical predictors.
- Resource Allocation had the second-largest positive numerical coefficient.
- Work-from-home availability was negatively associated with predicted burnout.
- Cross-validation and holdout results demonstrated consistent predictive performance.

## Limitations

- Assumes linear relationships between predictors and the target variable.
- Prediction error varies across burnout levels.
- Some predictions fall outside the valid 0–1 range.
- Regression coefficients represent associations rather than causation.

## Conclusion

Multiple Linear Regression established a strong and interpretable baseline for comparison with Decision Tree, Random Forest, and XGBoost regression models.

## Contributor

Sofia Martinez
