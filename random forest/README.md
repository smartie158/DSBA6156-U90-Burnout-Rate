Objective

Evaluate Random Forest as a machine learning approach for predicting employee burnout and assessing predictive performance across three mental health datasets. The primary objective is to predict continuous employee Burn Rate using workplace and individual characteristics, while comparing model performance with other regression methods. The supplementary datasets are modeled separately, not merged with the burnout data.

Methodology
Datasets
Dataset	File	Target	Task
Employee Burnout:	employee_burnout_cleaned.csv	burn_rate	Regression
Global Mental Health:	global_mental_health_cleaned.csv	has_mental_health_issue	Classification
Anxiety & Depression:	anxiety_depression_cleaned.csv	depression_score	Regression


The primary burnout dataset contains 21,626 observations. Its target ranges from 0 to 1. Predictors include mental fatigue, resource allocation, designation, gender, company type, and work-from-home availability.

Model development
1. Load the cleaned CSV datasets and convert applicable columns to numeric data types.
2. Separate the target from the predictors. Exclude employee_id and date_of_joining for Employee Burnout.
3. One-hot encode categorical predictors using drop_first=True.
4. Split each dataset into 80% training and 20% testing using random_state=42. Stratify the classification split by the target.
5. Train a RandomForestRegressor for continuous targets and a RandomForestClassifier for the categorical target.
6. Generate predictions on held-out test observations, evaluate performance, and export results and visualizations.

Model configuration
Parameter	Setting
Number of trees (n_estimators)	100
Random seed (random_state)	42
Parallel processing (n_jobs)	-1
Class weights	balanced (classification only)
Other hyperparameters	scikit-learn defaults


No formal hyperparameter tuning or cross-validation was conducted for the Random Forest models.
Model Performance
Dataset	Test observations	R²	RMSE	MAE	Accuracy	Balanced accuracy
Employee Burnout	4,326	0.8989	0.0621	0.0484	—	—
Global Mental Health	2,000	—	—	—	92.15%	50.00%
Anxiety & Depression	240	0.0244	5.2851	4.5201	—	—


Evaluation metrics
- R²: Proportion of target variance explained relative to a mean-prediction baseline; higher is better.
- RMSE: Root mean squared prediction error; penalizes larger errors more heavily.
- MAE: Average absolute difference between actual and predicted values in the target's original units.
- Accuracy: Proportion of correct class predictions.
- Balanced accuracy: Average recall across classes, useful when class frequencies are unequal.

Key Findings
- Employee Burnout: The model explains 89.89% of the variation in burnout rates. Its average absolute prediction error is 0.0484 on the 0–1 scale, demonstrating strong holdout predictive performance.
- Global Mental Health: Despite 92.15% accuracy, balanced accuracy is only 50%. The classifier predicts the majority class for every test observation, limiting its usefulness.
- Anxiety & Depression: The model explains only 2.44% of the variation in depression scores. The available predictors provide limited predictive value under this configuration.
- Mental Fatigue Score is the initial splitting variable in the individual burnout tree visualized for the project. This is not a forest-wide feature importance ranking or evidence of causation.
- Compared with Multiple Linear Regression, Random Forest increased R² from 0.8678 to 0.8989 and reduced MAE from 0.0535 to 0.0484.
Actual vs. predicted burnout rates

The diagonal line represents perfect predictions; points closer to the line indicate smaller prediction errors.
Limitations
- Evaluation is based on a single holdout split; repeated validation would provide additional evidence of generalization.
- Class imbalance limits Global Mental Health classification performance. Future work could examine resampling and alternative classification metrics.
- Hyperparameter tuning and forest-wide feature importance or permutation importance could improve model assessment.
- Categorical encoding currently occurs before the split; a training-fitted preprocessing pipeline would strengthen validation hygiene.
- Additional predictors and independent validation datasets may improve predictive performance and assess applicability beyond the original datasets.
- Findings represent statistical associations, not causal relationships. Burnout predictions should not be used as clinical diagnoses or punitive employee performance measures.

Conclusion
Random Forest demonstrated strong predictive performance on the Employee Burnout dataset, explaining 89.89% of the variation in burnout rates with an MAE of 0.0484 and RMSE of 0.0621. It outperformed Multiple Linear Regression on the reported metrics, although Gradient Boosting and the tuned Decision Tree achieved slightly stronger results. The supplementary datasets highlighted the effects of class imbalance and limited predictive signal. Further validation, hyperparameter tuning, and feature importance analysis could strengthen the reliability and interpretability of the model. The findings support exploratory employee well-being analysis, not causal conclusions or individual employment decisions.
