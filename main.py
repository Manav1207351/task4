import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc

# Load dataset
data = pd.read_csv(r'C:\Users\manav\Downloads\task4_logistic_regression\data.csv')

# Check for missing values
print("Missing values in dataset:")
print(data.isnull().sum())

# Drop columns that are completely empty (like 'Unnamed: 32')
data = data.dropna(axis=1, how='all')
print(f"Dataset shape after removing empty columns: {data.shape}")

# Check the columns to understand the data structure
print("Columns in dataset:")
print(data.columns.tolist())

# Assuming 'diagnosis' is the target variable and we skip 'id' column
# You may need to adjust these column names based on your actual data
if 'diagnosis' in data.columns:
    # Use 'diagnosis' as target and all other columns except 'id' as features
    feature_columns = [col for col in data.columns if col not in ['id', 'diagnosis']]
    X = np.array(data[feature_columns])
    y = np.array(data['diagnosis'])
else:
    # Fallback: use first column as ID, last column as target
    X = np.array(data.iloc[:, 1:-1])
    y = np.array(data.iloc[:, -1])

print(f"Feature shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"Unique target values: {np.unique(y)}")

# Encode target variable if it contains strings
from sklearn.preprocessing import LabelEncoder
if y.dtype == 'object' or any(isinstance(val, str) for val in y):
    label_encoder = LabelEncoder()
    original_classes = label_encoder.fit(y).classes_
    y = label_encoder.transform(y)
    print(f"Target values after encoding: {np.unique(y)}")
    print(f"Original labels: {original_classes}")
    print("Label mapping: B=0, M=1" if 'B' in original_classes else "Check label mapping above")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Standardize
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Logistic Regression
model = LogisticRegression(max_iter=500)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:,1]

# Evaluation
print('Confusion Matrix:\n', confusion_matrix(y_test, y_pred))
print('\nClassification Report:\n', classification_report(y_test, y_pred))

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)
plt.figure()
plt.plot(fpr, tpr, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0,1],[0,1],'--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc='lower right')
# Create results directory if it doesn't exist
import os
os.makedirs('results', exist_ok=True)
plt.savefig('results/roc_curve.png')
plt.show()