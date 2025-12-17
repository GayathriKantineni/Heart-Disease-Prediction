# Heart Disease Prediction using Machine Learning
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier


#1. Load Dataset
data = pd.read_csv("heart.csv")
print(data.head())

# 2. Dataset Information
print("\nDataset Info:")
print(data.info())

print("\nMissing Values:")
print(data.isnull().sum())

# 3. Split Features & Target
X = data.drop("target", axis=1)
y = data["target"]

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 5. Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 6. Train Model
model = LogisticRegression()
model.fit(X_train, y_train)

# 7. Predictions
y_pred = model.predict(X_test)

# 8. Model Evaluation
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 9. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)

print("\nRandom Forest Accuracy:", rf_accuracy)

print("\nModel Comparison")
print("Logistic Regression Accuracy:", accuracy)
print("Random Forest Accuracy      :", rf_accuracy)

# 10. Predict for New Patient
# Sample Input:
# [age, sex, cp, trestbps, chol, fbs, restecg,
#  thalach, exang, oldpeak, slope, ca, thal]

sample_data = np.array([[52, 1, 0, 125, 212, 0, 1, 168, 0, 1.0, 2, 0, 2]])
sample_data = scaler.transform(sample_data)

prediction = model.predict(sample_data)

if prediction[0] == 1:
    print("\n⚠️ Heart Disease Detected")
else:
    print("\n✅ No Heart Disease Detected")