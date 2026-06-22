from flask import Flask, render_template, request, jsonify, session, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import joblib
import os
import json
from datetime import datetime

app = Flask(__name__)

# ✅ FIX 1: Secure secret key from environment variable
app.secret_key = os.environ.get('SECRET_KEY', 'fallback-secret-key-change-me')

CORS(app, resources={
    r"/*": {
        "origins": ["*"],
        "methods": ["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        "allow_headers": ["Content-Type", "Authorization"]
    }
})

# ✅ FIX 2: Use absolute paths so it works anywhere
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'loan_data.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'loan_model.pkl')

model = None
label_encoders = {}
feature_columns = []
df_original = None
applications_db = []

def load_and_preprocess_data():
    global model, label_encoders, feature_columns, df_original

    df_original = pd.read_csv(DATA_PATH)
    df = df_original.copy()

    df['Gender'].fillna(df['Gender'].mode()[0], inplace=True)
    df['Married'].fillna(df['Married'].mode()[0], inplace=True)
    df['Dependents'].fillna(df['Dependents'].mode()[0], inplace=True)
    df['Self_Employed'].fillna(df['Self_Employed'].mode()[0], inplace=True)
    df['LoanAmount'].fillna(df['LoanAmount'].median(), inplace=True)
    df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode()[0], inplace=True)

    def smart_credit_imputation(row):
        if pd.isna(row['Credit_History']):
            score = 0
            if row['ApplicantIncome'] >= 5000: score += 2
            elif row['ApplicantIncome'] >= 3000: score += 1
            if row['Education'] == 'Graduate': score += 1
            if row['Married'] == 'Yes': score += 1
            if row['Property_Area'] == 'Urban': score += 1
            if row['Self_Employed'] == 'No': score += 1
            return 1.0 if score >= 3 else 0.0
        else:
            return row['Credit_History']

    df['Credit_History'] = df.apply(smart_credit_imputation, axis=1)

    categorical_columns = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']
    for col in categorical_columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    feature_columns = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
                      'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term',
                      'Credit_History', 'Property_Area']

    X = df[feature_columns]
    y = df['Loan_Status']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy:.2f}")

    joblib.dump(model, MODEL_PATH)
    return model, label_encoders

def predict_loan_approval(data):
    global model, label_encoders, feature_columns
    if model is None:
        return None
    df_input = pd.DataFrame([data])
    for col in ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']:
        if col in df_input.columns:
            df_input[col] = label_encoders[col].transform(df_input[col])
    for col in feature_columns:
        if col not in df_input.columns:
            df_input[col] = 0
    df_input = df_input[feature_columns]
    prediction = model.predict(df_input)[0]
    probability = model.predict_proba(df_input)[0]
    return {
        'prediction': prediction,
        'probability': {
            'approved': float(probability[1]) if len(probability) > 1 else 0.0,
            'rejected': float(probability[0]) if len(probability) > 0 else 0.0
        }
    }

@app.route('/')
def home():
    return send_from_directory(BASE_DIR, 'index.html')

@app.route('/dashboard-data', methods=['GET', 'OPTIONS'])
def dashboard_data():
    if request.method == 'OPTIONS':
        response = jsonify({'status': 'ok'})
        response.headers.add('Access-Control-Allow-Origin', '*')
        return response
    global df_original
    if df_original is None:
        return jsonify({'error': 'Data not loaded'}), 500
    total_applications = len(df_original)
    approved_count = len(df_original[df_original['Loan_Status'] == 'Y'])
    rejected_count = len(df_original[df_original['Loan_Status'] == 'N'])
    approval_rate = (approved_count / total_applications) * 100
    income_ranges = ['0-5K', '5K-10K', '10K-15K', '15K-20K', '20K+']
    income_approval_rates = []
    for i, range_label in enumerate(income_ranges):
        if i == 0: mask = df_original['ApplicantIncome'] <= 5000
        elif i == len(income_ranges) - 1: mask = df_original['ApplicantIncome'] > 20000
        else:
            lower = 5000 * i
            upper = 5000 * (i + 1)
            mask = (df_original['ApplicantIncome'] > lower) & (df_original['ApplicantIncome'] <= upper)
        range_data = df_original[mask]
        if len(range_data) > 0:
            approval_rate_range = (len(range_data[range_data['Loan_Status'] == 'Y']) / len(range_data)) * 100
        else:
            approval_rate_range = 0
        income_approval_rates.append(approval_rate_range)
    property_counts = df_original['Property_Area'].value_counts().to_dict()
    credit_good = df_original[df_original['Credit_History'] == 1]
    credit_poor = df_original[df_original['Credit_History'] == 0]
    credit_good_rate = (len(credit_good[credit_good['Loan_Status'] == 'Y']) / len(credit_good)) * 100 if len(credit_good) > 0 else 0
    credit_poor_rate = (len(credit_poor[credit_poor['Loan_Status'] == 'Y']) / len(credit_poor)) * 100 if len(credit_poor) > 0 else 0
    graduate = df_original[df_original['Education'] == 'Graduate']
    not_graduate = df_original[df_original['Education'] == 'Not Graduate']
    graduate_rate = (len(graduate[graduate['Loan_Status'] == 'Y']) / len(graduate)) * 100 if len(graduate) > 0 else 0
    not_graduate_rate = (len(not_graduate[not_graduate['Loan_Status'] == 'Y']) / len(not_graduate)) * 100 if len(not_graduate) > 0 else 0
    married = df_original[df_original['Married'] == 'Yes']
    single = df_original[df_original['Married'] == 'No']
    married_rate = (len(married[married['Loan_Status'] == 'Y']) / len(married)) * 100 if len(married) > 0 else 0
    single_rate = (len(single[single['Loan_Status'] == 'Y']) / len(single)) * 100 if len(single) > 0 else 0
    return jsonify({
        'statistics': {
            'total_applications': total_applications,
            'approved_count': approved_count,
            'rejected_count': rejected_count,
            'approval_rate': round(approval_rate, 1)
        },
        'income_analysis': {
            'ranges': income_ranges,
            'approval_rates': [round(rate, 1) for rate in income_approval_rates]
        },
        'property_distribution': property_counts,
        'credit_impact': {
            'good_credit_rate': round(credit_good_rate, 1),
            'poor_credit_rate': round(credit_poor_rate, 1)
        },
        'education_impact': {
            'graduate_rate': round(graduate_rate, 1),
            'not_graduate_rate': round(not_graduate_rate, 1)
        },
        'marital_impact': {
            'married_rate': round(married_rate, 1),
            'single_rate': round(single_rate, 1)
        }
    })

@app.route('/predict', methods=['POST', 'OPTIONS'])
def predict():
    if request.method == 'OPTIONS':
        response = jsonify({'status': 'ok'})
        response.headers.add('Access-Control-Allow-Origin', '*')
        return response
    try:
        data = request.get_json()
        required_fields = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
                          'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount',
                          'Loan_Amount_Term', 'Credit_History', 'Property_Area']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing field: {field}'}), 400
        result = predict_loan_approval(data)
        if result is None:
            return jsonify({'error': 'Model not loaded'}), 500
        application_record = {
            'id': len(applications_db) + 1,
            'timestamp': datetime.now().isoformat(),
            'application_data': data,
            'prediction': result['prediction'],
            'probability': result['probability']
        }
        applications_db.append(application_record)
        return jsonify({
            'prediction': result['prediction'],
            'probability': result['probability'],
            'message': 'Loan Approved' if result['prediction'] == 'Y' else 'Loan Rejected',
            'application_id': application_record['id']
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

@app.route('/business-intelligence')
def business_intelligence():
    global df_original
    if df_original is None:
        return jsonify({'error': 'Data not loaded'}), 500
    total_applications = len(df_original)
    approved_count = len(df_original[df_original['Loan_Status'] == 'Y'])
    approval_rate = (approved_count / total_applications) * 100
    risk_factors = {
        'credit_history': len(df_original[df_original['Credit_History'] == 0]) / total_applications,
        'low_income': len(df_original[df_original['ApplicantIncome'] < 5000]) / total_applications,
    }
    risk_score = 100 - (sum(risk_factors.values()) * 25)
    avg_loan_amount = df_original['LoanAmount'].mean()
    monthly_revenue = (approved_count * avg_loan_amount * 0.05) / 12
    return jsonify({
        'risk_score': round(risk_score, 1),
        'growth_rate': 12.5,
        'monthly_revenue': round(monthly_revenue / 100000, 1),
        'total_applications': total_applications,
        'approval_rate': round(approval_rate, 1)
    })

@app.route('/integration-status')
def integration_status():
    integrations = {
        'bank_api': {'name': 'Bank API Integration', 'status': 'online', 'last_sync': datetime.now().isoformat()},
        'credit_bureau': {'name': 'Credit Bureau', 'status': 'online', 'last_sync': datetime.now().isoformat()},
    }
    return jsonify(integrations)

# ✅ FIX 3: Load model at startup (before requests come in)
print("Loading and training model...")
load_and_preprocess_data()
print("Model loaded successfully!")

if __name__ == '__main__':
    # ✅ FIX 4: debug=False in production
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=False, host='0.0.0.0', port=port)
