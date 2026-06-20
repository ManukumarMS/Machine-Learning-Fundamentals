"""
Flask API for Telco Customer Churn Prediction
Provides REST endpoints for single and batch predictions
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime
import traceback
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Load model and preprocessor
try:
    model_path = BASE_DIR / "best_churn_model.pkl"
    preprocessor_path = BASE_DIR / "preprocessor.pkl"
    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    print("Model and preprocessor loaded successfully")
except Exception as e:
    print(f"Error loading model artifacts: {e}")
    model = None
    preprocessor = None

# Load feature info
try:
    with open(BASE_DIR / 'feature_info.json', 'r') as f:
        feature_info = json.load(f)
    print("Feature info loaded successfully")
except Exception as e:
    print(f"Error loading feature info: {e}")
    feature_info = None


def engineer_features(df):
    """Apply feature engineering to input data"""
    df_fe = df.copy()
    
    # Convert TotalCharges to numeric
    df_fe['TotalCharges'] = pd.to_numeric(df_fe['TotalCharges'], errors='coerce')
    df_fe['TotalCharges'] = df_fe['TotalCharges'].fillna(df_fe['MonthlyCharges'] * df_fe['tenure'])
    
    # Feature engineering
    df_fe['AvgMonthlyCharges'] = df_fe['TotalCharges'] / (df_fe['tenure'] + 1)
    df_fe['TotalChargesRatio'] = df_fe['TotalCharges'] / (df_fe['MonthlyCharges'] + 1)
    df_fe['TenureGroup'] = pd.cut(df_fe['tenure'], 
                                 bins=[0, 12, 24, 48, 60, 72],
                                 labels=['0-1yr', '1-2yr', '2-4yr', '4-5yr', '5+yr'])
    df_fe['HasInternet'] = (df_fe['InternetService'] != 'No').astype(int)
    df_fe['HasPhone'] = (df_fe['PhoneService'] == 'Yes').astype(int)
    
    streaming_cols = ['StreamingTV', 'StreamingMovies']
    df_fe['StreamingCount'] = (df_fe[streaming_cols] == 'Yes').sum(axis=1)
    
    security_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport']
    df_fe['SecurityCount'] = (df_fe[security_cols] == 'Yes').sum(axis=1)
    
    df_fe['SeniorWithDependents'] = ((df_fe['SeniorCitizen'] == 1) & 
                                      (df_fe['Dependents'] == 'Yes')).astype(int)
    
    # Fix PaymentMethod string operation - ensure it's a string first
    payment_method_str = df_fe['PaymentMethod'].astype(str)
    df_fe['PaperlessElectronic'] = ((df_fe['PaperlessBilling'] == 'Yes') & 
                                     payment_method_str.str.contains('electronic', case=False)).astype(int)
    
    # Calculate service count
    service_cols = ['PhoneService', 'MultipleLines', 'InternetService', 
                   'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                   'TechSupport', 'StreamingTV', 'StreamingMovies']
    df_fe['ServiceCount'] = 0
    for col in service_cols:
        if col in df_fe.columns:
            if col in ['InternetService']:
                df_fe['ServiceCount'] += (df_fe[col] != 'No').astype(int)
            else:
                df_fe['ServiceCount'] += (df_fe[col] == 'Yes').astype(int)
    
    df_fe['ChargesPerService'] = df_fe['MonthlyCharges'] / (df_fe['ServiceCount'] + 1)
    
    return df_fe


def validate_input(data, is_batch=False):
    """Validate input data"""
    required_fields = [
        'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
        'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
        'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
        'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
        'MonthlyCharges', 'TotalCharges'
    ]
    
    if is_batch:
        if 'customers' not in data:
            return False, "Missing 'customers' field in batch request"
        
        if not isinstance(data['customers'], list):
            return False, "'customers' must be a list"
        
        if len(data['customers']) == 0:
            return False, "'customers' list cannot be empty"
        
        for idx, customer in enumerate(data['customers']):
            for field in required_fields:
                if field not in customer:
                    return False, f"Customer {idx} missing required field: {field}"
    else:
        for field in required_fields:
            if field not in data:
                return False, f"Missing required field: {field}"
    
    return True, None


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'preprocessor_loaded': preprocessor is not None,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/predict', methods=['POST'])
def predict():
    """Single prediction endpoint"""
    try:
        if model is None or preprocessor is None:
            return jsonify({'error': 'Model or preprocessor not loaded'}), 500
        
        data = request.json
        
        # Validate input
        is_valid, error_msg = validate_input(data, is_batch=False)
        if not is_valid:
            return jsonify({'error': error_msg}), 400
        
        # Convert to DataFrame
        df = pd.DataFrame([data])
        
        # Drop customerID if present
        if 'customerID' in df.columns:
            df = df.drop('customerID', axis=1)
        
        # Apply feature engineering
        df_fe = engineer_features(df)
        
        # Preprocess
        X_preprocessed = preprocessor.transform(df_fe)
        
        # Predict
        prediction = model.predict(X_preprocessed)[0]
        probability = model.predict_proba(X_preprocessed)[0, 1]
        
        # Determine risk level
        if probability > 0.7:
            risk_level = 'High'
        elif probability > 0.4:
            risk_level = 'Medium'
        else:
            risk_level = 'Low'
        
        return jsonify({
            'prediction': int(prediction),
            'probability': float(probability),
            'risk_level': risk_level,
            'churn_prediction': 'Yes' if prediction == 1 else 'No',
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 400


@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Batch prediction endpoint"""
    try:
        if model is None or preprocessor is None:
            return jsonify({'error': 'Model or preprocessor not loaded'}), 500
        
        data = request.json
        
        # Validate input
        is_valid, error_msg = validate_input(data, is_batch=True)
        if not is_valid:
            return jsonify({'error': error_msg}), 400
        
        customers = data.get('customers', [])
        
        # Convert to DataFrame
        df = pd.DataFrame(customers)
        
        # Drop customerID if present
        if 'customerID' in df.columns:
            customer_ids = df['customerID'].tolist()
            df = df.drop('customerID', axis=1)
        else:
            customer_ids = [f"customer_{i}" for i in range(len(customers))]
        
        # Apply feature engineering
        df_fe = engineer_features(df)
        
        # Preprocess
        X_preprocessed = preprocessor.transform(df_fe)
        
        # Predict
        predictions = model.predict(X_preprocessed)
        probabilities = model.predict_proba(X_preprocessed)[:, 1]
        
        results = []
        for idx, (pred, prob, cust_id) in enumerate(zip(predictions, probabilities, customer_ids)):
            if prob > 0.7:
                risk_level = 'High'
            elif prob > 0.4:
                risk_level = 'Medium'
            else:
                risk_level = 'Low'
            
            results.append({
                'customer_id': cust_id,
                'prediction': int(pred),
                'probability': float(prob),
                'risk_level': risk_level,
                'churn_prediction': 'Yes' if pred == 1 else 'No'
            })
        
        # Summary statistics
        churn_count = sum(1 for r in results if r['prediction'] == 1)
        high_risk_count = sum(1 for r in results if r['risk_level'] == 'High')
        
        return jsonify({
            'results': results,
            'summary': {
                'total_customers': len(results),
                'predicted_churn': churn_count,
                'high_risk_customers': high_risk_count,
                'churn_rate': churn_count / len(results) if len(results) > 0 else 0
            },
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({'error': str(e), 'traceback': traceback.format_exc()}), 400


@app.route('/model_info', methods=['GET'])
def model_info():
    """Model information endpoint"""
    try:
        with open(BASE_DIR / 'model_metrics.json', 'r') as f:
            metrics = json.load(f)
        
        return jsonify({
            'model_metrics': metrics,
            'feature_info': feature_info,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/features', methods=['GET'])
def get_features():
    """Get required features for prediction"""
    if feature_info:
        return jsonify({
            'numerical_features': feature_info.get('numerical_features', []),
            'categorical_features': feature_info.get('categorical_features', []),
            'required_fields': [
                'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
                'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
                'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
                'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
                'MonthlyCharges', 'TotalCharges'
            ],
            'optional_fields': ['customerID']
        })
    else:
        return jsonify({'error': 'Feature info not available'}), 404


@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    print("="*60)
    print("TELCO CUSTOMER CHURN PREDICTION API")
    print("="*60)
    print("\nAvailable endpoints:")
    print("- GET  /health - Health check")
    print("- POST /predict - Single prediction")
    print("- POST /batch_predict - Batch predictions")
    print("- GET  /model_info - Model information")
    print("- GET  /features - Required features")
    print("\nStarting server on http://0.0.0.0:5000")
    print("="*60)
    
    app.run(host='0.0.0.0', port=5000, debug=True)
