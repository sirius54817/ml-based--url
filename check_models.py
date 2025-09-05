#!/usr/bin/env python3
"""
Model Status Checker
===================

This script checks if all required models are trained and provides
information about their status.
"""

import os
import joblib
from pathlib import Path

def check_models():
    """Check if all required models are trained"""
    
    models_dir = Path('models')
    required_models = {
        'url_model.pkl': 'URL Phishing Detection',
        'email_model.pkl': 'Email Spam Detection', 
        'sms_model.pkl': 'SMS Spam Detection'
    }
    
    print("="*50)
    print("MODEL STATUS CHECK")
    print("="*50)
    
    if not models_dir.exists():
        print("❌ Models directory does not exist!")
        return False
    
    all_models_exist = True
    
    for model_file, model_name in required_models.items():
        model_path = models_dir / model_file
        info_path = models_dir / model_file.replace('.pkl', '_info.pkl')
        
        if model_path.exists():
            try:
                # Try to load the model to verify it's valid
                model = joblib.load(model_path)
                
                # Try to load model info
                if info_path.exists():
                    info = joblib.load(info_path)
                    accuracy = info.get('accuracy', 'Unknown')
                    if isinstance(accuracy, float):
                        accuracy = f"{accuracy:.1%}"
                    print(f"✅ {model_name}: TRAINED (Accuracy: {accuracy})")
                else:
                    print(f"✅ {model_name}: TRAINED (No info available)")
                    
            except Exception as e:
                print(f"⚠️  {model_name}: FILE EXISTS BUT CORRUPTED ({str(e)})")
                all_models_exist = False
        else:
            print(f"❌ {model_name}: NOT TRAINED")
            all_models_exist = False
    
    print("="*50)
    
    if all_models_exist:
        print("🎉 ALL MODELS ARE READY!")
        print("You can now run the Flask application with: python app.py")
    else:
        print("⚠️  SOME MODELS ARE MISSING!")
        print("\nTo train missing models, run:")
        for model_file, model_name in required_models.items():
            model_path = models_dir / model_file
            if not model_path.exists():
                script_name = model_file.replace('_model.pkl', '').replace('url', 'train_url').replace('email', 'train_email').replace('sms', 'train_sms')
                if 'url' in model_file:
                    print(f"  python train_url.py")
                elif 'email' in model_file:
                    print(f"  python train_email.py")
                elif 'sms' in model_file:
                    print(f"  python train_sms.py")
    
    return all_models_exist

def get_model_sizes():
    """Get file sizes of trained models"""
    models_dir = Path('models')
    
    if not models_dir.exists():
        return
    
    print("\nMODEL FILE SIZES:")
    print("-" * 30)
    
    for model_file in models_dir.glob('*.pkl'):
        size_bytes = model_file.stat().st_size
        size_mb = size_bytes / (1024 * 1024)
        print(f"{model_file.name}: {size_mb:.2f} MB")

if __name__ == "__main__":
    models_ready = check_models()
    get_model_sizes()
    
    if not models_ready:
        print(f"\n{'='*50}")
        print("QUICK SETUP COMMANDS:")
        print("="*50)
        print("1. Train all models:")
        print("   python train_url.py")
        print("   python train_email.py") 
        print("   python train_sms.py")
        print("\n2. Start the web application:")
        print("   python app.py")
        print("\n3. Open browser to:")
        print("   http://127.0.0.1:5000")
