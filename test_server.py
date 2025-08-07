#!/usr/bin/env python3
"""
Test script for the Customer Churn Prediction Flask server
"""

import requests
import json

def test_health_endpoint():
    """Test the health check endpoint"""
    try:
        response = requests.get('http://localhost:5000/health')
        if response.status_code == 200:
            data = response.json()
            print("✅ Health check passed")
            print(f"   Model loaded: {data.get('model_loaded')}")
            print(f"   Features count: {data.get('features_count')}")
            print(f"   Expected features: {data.get('expected_features')}")
            return True
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to server. Make sure Flask server is running on http://localhost:5000")
        return False

def test_prediction_endpoint():
    """Test the prediction endpoint with sample data"""
    sample_data = {
        # Binary/Numeric Features
        'gender': 'Male',
        'SeniorCitizen': 'Yes',
        'Partner': 'No',
        'Dependents': 'No',
        'tenure': '2',
        'PhoneService': 'Yes',
        'MultipleLines': 'Yes',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'No',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'Yes',
        'StreamingMovies': 'Yes',
        'PaperlessBilling': 'Yes',
        'MonthlyCharges': '150.00',
        'TotalCharges': '150.00',
        
        # Categorical Features (will be one-hot encoded)
        'InternetService': 'Fiber optic',
        'Contract': 'Month-to-month',
        'PaymentMethod': 'Electronic check'
    }
    
    try:
        response = requests.post('http://localhost:5000/predict', data=sample_data)
        if response.status_code == 200:
            data = response.json()
            print("✅ Prediction test passed")
            print(f"   Prediction: {data.get('prediction')}")
            print(f"   Probability: {data.get('probability')}")
            print(f"   Risk factors: {data.get('risk_factors')}")
            return True
        else:
            print(f"❌ Prediction test failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to server for prediction test")
        return False

def main():
    print("🧪 Testing Customer Churn Prediction Server")
    print("=" * 50)
    
    # Test health endpoint
    if not test_health_endpoint():
        return
    
    print()
    
    # Test prediction endpoint
    if not test_prediction_endpoint():
        return
    
    print("\n🎉 All tests passed! Your server is working correctly.")

if __name__ == "__main__":
    main()