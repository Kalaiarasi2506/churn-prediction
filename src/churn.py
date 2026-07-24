# Telecom Churn Prediction (Final Clean Code)

import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# -----------------------------
# Step 1: Load Dataset
# -----------------------------
data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'telecom_churn.csv')
df = pd.read_csv(data_path)

print("Dataset Loaded Successfully!\n")

# -----------------------------
# Step 2: Data Preprocessing
# -----------------------------

# Ensure churn is integer (0/1)
df['churn'] = df['churn'].astype(int)

# Fix negative data values (if any)
df['data_used'] = df['data_used'].apply(lambda x: max(x, 0))

# Drop missing values
df = df.dropna()

# -----------------------------
# Step 3: Feature Selection
# -----------------------------
X = df[['age', 'estimated_salary', 'calls_made', 'sms_sent', 'data_used']]
y = df['churn']

# -----------------------------
# Step 4: Train/Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# -----------------------------
# Step 5: Train Model (Better Model)
# -----------------------------
model = RandomForestClassifier()
model.fit(X_train, y_train)

# -----------------------------
# Step 6: Evaluate Model
# -----------------------------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

# -----------------------------
# Step 7: Save Model
# -----------------------------
model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'churn_model.pkl')
joblib.dump(model, model_path)

print("Model saved successfully!")

# -----------------------------
# Step 8: User Input Prediction
# -----------------------------
print("\n--- Predict New Customer ---")

age = int(input("Enter Age: "))
salary = float(input("Enter Estimated Salary: "))
calls = int(input("Enter Calls Made: "))
sms = int(input("Enter SMS Sent: "))
data = float(input("Enter Data Used: "))

# Create DataFrame (to avoid warning)
new_data = pd.DataFrame([[age, salary, calls, sms, data]],
                        columns=['age', 'estimated_salary', 'calls_made', 'sms_sent', 'data_used'])

result = model.predict(new_data)

# Output
if result[0] == 1:
    print("Result: Customer will CHURN ❌")
else:
    print("Result: Customer will NOT churn ✅")