#!/usr/bin/env python3
"""
Setup script for the Customer Churn Prediction Flask server
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
        return False
    return True

def check_model_file():
    """Check if the model file exists"""
    if os.path.exists('churn_prediction.pkl'):
        print("✅ Model file found: churn_prediction.pkl")
        return True
    else:
        print("❌ Model file not found: churn_prediction.pkl")
        print("Please make sure your trained model file is in the same directory as app.py")
        return False

def main():
    print("🚀 Setting up Customer Churn Prediction Server")
    print("=" * 50)
    
    # Check Python version
    if sys.version_info < (3, 7):
        print("❌ Python 3.7 or higher is required")
        return
    
    print(f"✅ Python version: {sys.version}")
    
    # Install requirements
    if not install_requirements():
        return
    
    # Check model file
    if not check_model_file():
        return
    
    print("\n🎉 Setup complete!")
    print("\nTo start the server, run:")
    print("python app.py")
    print("\nThe server will be available at: http://localhost:5000")
    print("Make sure to start your React frontend as well!")

if __name__ == "__main__":
    main()
