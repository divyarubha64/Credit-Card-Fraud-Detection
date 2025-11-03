import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression

# Load dataset
data = pd.read_csv(r"C:\Users\hp\Downloads\archive (1).zip", compression='zip')

print("Data shape:", data.shape)
print(data.isnull().sum())  # Check missing values
print(data['Class'].value_counts())  # Class distribution

# Plot class distribution
sns.countplot(x='Class', data=data)
plt.title("Normal vs Fraud Transactions")
plt.show()

# Feature scaling
scaler = StandardScaler()
data['Amount_Scaled'] = scaler.fit_transform(data['Amount'].values.reshape(-1, 1))
data = data.drop(['Time', 'Amount'], axis=1)

# Split data
X = data.drop('Class', axis=1)
y = data['Class']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Logistic Regression Model
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

# Metrics
acc_lr = accuracy_score(y_test, y_pred_lr)
prec_lr = precision_score(y_test, y_pred_lr)
rec_lr = recall_score(y_test, y_pred_lr)
f1_lr = f1_score(y_test, y_pred_lr)

print("\n--- Logistic Regression ---")
print("Accuracy:", acc_lr)
print(confusion_matrix(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))

# Isolation Forest Model
iso = IsolationForest(contamination=0.001, random_state=42)
y_pred_iso = iso.fit_predict(X)

# Convert prediction: -1 → Fraud (1), 1 → Normal (0)
y_pred_iso = np.where(y_pred_iso == -1, 1, 0)

acc_iso = accuracy_score(y, y_pred_iso)
prec_iso = precision_score(y, y_pred_iso)
rec_iso = recall_score(y, y_pred_iso)
f1_iso = f1_score(y, y_pred_iso)

print("\n--- Isolation Forest ---")
print("Accuracy:", acc_iso)
print(confusion_matrix(y, y_pred_iso))
print(classification_report(y, y_pred_iso))

# Save comparison results for Power BI
results_summary = pd.DataFrame({
    'Model': ['Logistic_Regression', 'Isolation_Forest'],
    'Accuracy': [acc_lr, acc_iso],
    'Precision': [prec_lr, prec_iso],
    'Recall': [rec_lr, rec_iso],
    'F1_Score': [f1_lr, f1_iso]
})

results_summary.to_csv('fraud_results_summary.csv', index=False)

# Also save predictions for Confusion Matrix visualization
results_predictions = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_pred_lr
})
results_summary.to_csv('fraud_results_summary.csv', index=False)
results_predictions.to_csv('fraud_results.csv', index=False)
