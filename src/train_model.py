# Train Telecom Churn Model

import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'telecom_churn.csv')
df = pd.read_csv(data_path)

# Preprocessing
df['churn'] = df['churn'].astype(int)
df['data_used'] = df['data_used'].apply(lambda x: max(x, 0))
df = df.dropna()

# Features
X = df[['age', 'estimated_salary', 'calls_made', 'sms_sent', 'data_used']]
y = df['churn']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Better Model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Save model
model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'churn_model.pkl')
joblib.dump(model, model_path)

print("Model saved!")