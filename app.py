from flask import Flask, render_template, request
import pandas as pd
import joblib
import os
import sqlite3

app = Flask(__name__)

# -----------------------------
# Database Setup
# -----------------------------
os.makedirs('database', exist_ok=True)
DB_PATH = os.path.join('database', 'churn_data.db')

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            age INTEGER,
            estimated_salary REAL,
            calls_made INTEGER,
            sms_sent INTEGER,
            data_used REAL,
            prediction INTEGER,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load(os.path.join('models', 'churn_model.pkl'))

# -----------------------------
# Home
# -----------------------------
@app.route('/')
def home():
    return render_template('index.html')

# -----------------------------
# Predict
# -----------------------------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get inputs
        age = int(request.form['age'])
        salary = float(request.form['salary'])
        calls = int(request.form['calls'])
        sms = int(request.form['sms'])
        data = float(request.form['data'])

        # Create DataFrame (IMPORTANT for ML)
        input_df = pd.DataFrame({
            'age': [age],
            'estimated_salary': [salary],
            'calls_made': [calls],
            'sms_sent': [sms],
            'data_used': [data]
        })

        # Prediction
        prediction = int(model.predict(input_df)[0])

        # Save to Database
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO predictions (age, estimated_salary, calls_made, sms_sent, data_used, prediction)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (age, salary, calls, sms, data, prediction))
        conn.commit()
        conn.close()

        return render_template('index.html', prediction=prediction)

    except Exception as e:
        return render_template('index.html', prediction=f"Error: {str(e)}")

# -----------------------------
# Run App
# -----------------------------
if __name__ == '__main__':
    app.run(debug=True)