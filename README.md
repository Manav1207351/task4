# Logistic Regression Classification

## Objective
Build a binary classifier using Logistic Regression on the Breast Cancer Wisconsin dataset.

## Steps
1. Load dataset (Breast Cancer Wisconsin from sklearn).
2. Perform train-test split and standardize features.
3. Fit a Logistic Regression model.
4. Evaluate using:
   - Confusion Matrix
   - Precision, Recall, F1-score
   - ROC-AUC curve
5. Tune threshold and explain sigmoid function.

## Dataset
The dataset is loaded from sklearn (`load_breast_cancer`).

## Tools Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Results
- Achieved high accuracy with logistic regression.
- Visualized ROC-AUC and confusion matrix.
- Demonstrated threshold tuning.

---
To run:
```bash
pip install -r requirements.txt
jupyter notebook logistic_regression_classification.ipynb
```
