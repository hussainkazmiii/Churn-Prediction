from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend

# Load the model directly
with open('churn_prediction.pkl', 'rb') as f:
    model = pickle.load(f)

# Define ALL features in EXACT order the model expects (based on your model's features)
FEATURES = [
    'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure', 
    'PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
    'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
    'PaperlessBilling', 'MonthlyCharges', 'TotalCharges',
    'InternetService_DSL', 'InternetService_Fiber optic',
    'Contract_Month-to-month', 'Contract_One year', 'Contract_Two year',
    'PaymentMethod_Bank transfer (automatic)',
    'PaymentMethod_Credit card (automatic)',
    'PaymentMethod_Electronic check',
    'PaymentMethod_Mailed check'
]

# Mapping dictionaries for binary and categorical features
BINARY_MAPPINGS = {
    'gender': {'Male': 1, 'Female': 0},
    'Partner': {'Yes': 1, 'No': 0},
    'Dependents': {'Yes': 1, 'No': 0},
    'PhoneService': {'Yes': 1, 'No': 0},
    'MultipleLines': {'Yes': 1, 'No': 0},
    'OnlineSecurity': {'Yes': 1, 'No': 0},
    'OnlineBackup': {'Yes': 1, 'No': 0},
    'DeviceProtection': {'Yes': 1, 'No': 0},
    'TechSupport': {'Yes': 1, 'No': 0},
    'StreamingTV': {'Yes': 1, 'No': 0},
    'StreamingMovies': {'Yes': 1, 'No': 0},
    'PaperlessBilling': {'Yes': 1, 'No': 0},
    'SeniorCitizen': {'Yes': 1, 'No': 0}  # Note: In notebook, SeniorCitizen is already 0/1
}



def get_risk_factors(data):
    """Analyze input data to identify key risk factors"""
    risk_factors = []
    
    # Convert input data to numeric values where needed
    monthly_charges = float(data.get('MonthlyCharges', 0))
    tenure = int(data.get('tenure', 0))
    
    # High monthly charges
    if monthly_charges > 70:  # Adjusted based on notebook analysis
        risk_factors.append(f"High monthly charges (${monthly_charges:.2f})")
    
    # Short tenure
    if tenure < 12:
        risk_factors.append(f"Short tenure ({tenure} months)")
    
    # Contract type
    contract = data.get('Contract', 'Month-to-month')
    if contract in ['Month-to-month', '0']:
        risk_factors.append("Month-to-month contract")
    
    # Online services
    if data.get('OnlineSecurity') in ['0', 'No']:
        risk_factors.append("No online security")
    if data.get('TechSupport') in ['0', 'No']:
        risk_factors.append("No tech support")
    
    # Payment method
    if data.get('PaymentMethod') in ['Electronic check', '0']:
        risk_factors.append("Electronic check payment")
    
    # Paperless billing
    if data.get('PaperlessBilling') in ['1', 'Yes']:
        risk_factors.append("Paperless billing")
    
    # Senior citizen
    if data.get('SeniorCitizen') in ['1', 'Yes']:
        risk_factors.append("Senior citizen")
    
    # No partner
    if data.get('Partner') in ['0', 'No']:
        risk_factors.append("No partner")
    
    # Fiber optic internet
    if data.get('InternetService') == 'Fiber optic':
        risk_factors.append("Fiber optic internet service")
    
    return risk_factors

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.form.to_dict()
        print(f"Received data: {data}")

        # Initialize with default 0 values for all features
        input_values = {feature: 0 for feature in FEATURES}
        
        # Process numeric features
        numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']
        for feature in numeric_features:
            if feature in data:
                try:
                    input_values[feature] = float(data[feature])
                except (ValueError, TypeError):
                    input_values[feature] = 0
        
        # Process binary features
        for feature, mapping in BINARY_MAPPINGS.items():
            if feature in data and feature not in numeric_features:
                value = data[feature]
                input_values[feature] = mapping.get(value, 0)
        
        # InternetService one-hot encoding
        internet = data.get('InternetService', 'No')
        input_values['InternetService_DSL'] = 1 if internet == 'DSL' else 0
        input_values['InternetService_Fiber optic'] = 1 if internet == 'Fiber optic' else 0
        input_values['InternetService_No'] = 1 if internet == 'No' else 0
        
        # Contract one-hot encoding
        contract = data.get('Contract', 'Month-to-month')
        input_values['Contract_Month-to-month'] = 1 if contract == 'Month-to-month' else 0
        input_values['Contract_One year'] = 1 if contract == 'One year' else 0
        input_values['Contract_Two year'] = 1 if contract == 'Two year' else 0
        
        # PaymentMethod one-hot encoding
        payment = data.get('PaymentMethod', 'Electronic check')
        input_values['PaymentMethod_Bank transfer (automatic)'] = 1 if payment == 'Bank transfer (automatic)' else 0
        input_values['PaymentMethod_Credit card (automatic)'] = 1 if payment == 'Credit card (automatic)' else 0
        input_values['PaymentMethod_Electronic check'] = 1 if payment == 'Electronic check' else 0
        input_values['PaymentMethod_Mailed check'] = 1 if payment == 'Mailed check' else 0
        
        # Create DataFrame with exact feature order
        input_df = pd.DataFrame([input_values])[FEATURES]
        
        # Predict
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]
        
        # Get risk factors
        risk_factors = get_risk_factors(data)
        
        result = {
            'prediction': 'Churn' if prediction == 1 else 'No Churn',
            'probability': f"{probability[1]:.1%}",
            'confidence': f"{max(probability) * 100:.1f}%",
            'risk_factors': risk_factors,
            'status': 'success'
        }
        
        return jsonify(result)
        
    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        return jsonify({
            'status': 'error', 
            'message': f'Prediction failed: {str(e)}'
        }), 500

        # Get risk factors
        risk_factors = get_risk_factors(data)
        
        result = {
            'prediction': 'Churn' if prediction == 1 else 'No Churn',
            'probability': f"{probability[1]:.1%}",
            'confidence': f"{max(probability) * 100:.1f}%",
            'risk_factors': risk_factors,
            'status': 'success'
        }
        
        print(f"Prediction result: {result}")  # Debug logging
        return jsonify(result)
        
    except Exception as e:
        print(f"Error in prediction: {str(e)}")  # Debug logging with stack trace
        return jsonify({
            'status': 'error', 
            'message': f'Prediction failed: {str(e)}'
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'features_count': len(FEATURES),
        'expected_features': FEATURES
    })

if __name__ == '__main__':
    print("Starting Flask server...")
    print(f"Model loaded: {model is not None}")
    print(f"Expected features ({len(FEATURES)}): {FEATURES}")
    app.run(debug=True, host='0.0.0.0', port=5000)