LightGBM — Breast Cancer Classification

A complete LightGBM pipeline applied to the Breast Cancer Wisconsin dataset.
Covers baseline modelling, hyperparameter tuning using GridSearchCV and RandomizedSearchCV, and full model evaluation including accuracy, AUC-ROC, confusion matrix, ROC curve, and feature importance.

Results: 96.49% accuracy | 98.84% AUC-ROC
Overview

This notebook applies the LightGBM gradient boosting algorithm to the Breast Cancer Wisconsin (Diagnostic) dataset to classify tumours as malignant or benign. It walks through a complete supervised learning workflow:

Baseline model with default parameters
Hyperparameter tuning via GridSearchCV
Hyperparameter tuning via RandomizedSearchCV
Final model retrained on the best parameters
Evaluation using accuracy, AUC-ROC, precision/recall, confusion matrix, and feature importance

Headline result: the final tuned model achieves 96.49% test accuracy and a 98.84% AUC-ROC, with 97% precision on malignant predictions.

Dataset
Source: sklearn.datasets.load_breast_cancer (Breast Cancer Wisconsin Diagnostic dataset)
Size: 569 samples, 30 numeric features (cell nuclei measurements from digitized biopsy images)
Target: binary — malignant (0) vs benign (1)
Class balance: 357 benign / 212 malignant — checked upfront since accuracy is only a trustworthy metric when classes aren't heavily imbalanced
Split: 80/20 train-test, stratified to preserve class balance in both sets
Methodology
1. Baseline Model

A default LGBMClassifier (no tuning) was trained as a reference point.

Baseline accuracy: 96.49% (110/114 test patients correctly classified)
2. Hyperparameter Tuning — GridSearchCV

Exhaustive search over a fixed grid:

num_leaves: [20, 31]
learning_rate: [0.05, 0.1]
n_estimators: [100, 200]
min_child_samples: [10, 20]
Best CV score: 97.58%
Best params: learning_rate=0.05, min_child_samples=20, n_estimators=200, num_leaves=20
3. Hyperparameter Tuning — RandomizedSearchCV

20 random samples drawn from continuous distributions (learning_rate, reg_alpha, reg_lambda, etc.) rather than a fixed grid — allowing the search to find values (e.g. learning_rate ≈ 0.227, n_estimators = 87) that GridSearch's discrete grid could never reach.

Best CV score: 97.36%
4. Final Model

The final model was retrained on the full training set using GridSearchCV's best parameters — standard best practice before deployment, since it maximises use of the available training data.

Results
Model	Test Accuracy	AUC-ROC
Baseline (default params)	96.49%	—
GridSearchCV best CV score	97.58%	—
RandomizedSearchCV best CV score	97.36%	—
Final tuned model (test set)	96.49%	98.84%
Classification Report (Final Model)
Class	Precision	Recall	F1-score	Support
Malignant	0.97	0.93	0.95	42
Benign	0.96	0.99	0.97	72
Confusion Matrix
71 True Negatives — benign correctly identified
39 True Positives — malignant correctly identified
3 False Negatives — malignant misclassified as benign (most critical error in a clinical context)
1 False Positive — benign misclassified as malignant
Feature Importance

worst_texture ranked as the single strongest predictor — the variation in grey-scale intensity of the worst (most abnormal) cell in the sample was most informative for distinguishing malignant from benign tumours.

Key Takeaways
Tuning produced no material improvement over the baseline on the test set (96.49% accuracy across baseline, tuned, and final models). This is expected behaviour on a dataset this small (569 rows) and clean — the value of tuning becomes more evident on larger, noisier, real-world datasets.
Both search strategies converged on similar performance, confirming the model is near its practical ceiling for this dataset rather than under-tuned.
In a medical screening context, recall on the malignant class is the metric to watch — the 3 false negatives (missed cancer diagnoses) matter more than the 1 false positive (a false alarm, which triggers further testing rather than a missed diagnosis).
