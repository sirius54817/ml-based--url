#!/usr/bin/env python3
"""
Flask Web Application for Phishing/Spam Detection
=================================================

A comprehensive web application that uses machine learning models to detect:
1. URL Phishing Detection
2. Email Spam Detection  
3. SMS Spam Detection

The application provides a clean web interface for users to test different
types of content and get real-time predictions with confidence scores.
"""

from flask import Flask, render_template, request, jsonify, flash, redirect, url_for
import joblib
import os
import re
import datetime
import json
import logging
from urllib.parse import urlparse
import pandas as pd
import numpy as np
from bs4 import BeautifulSoup

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/app.log'),
        logging.StreamHandler()
    ]
)

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'your-secret-key-change-in-production'

# Global variables to store models
url_model = None
email_model = None
sms_model = None
model_info = {}

def load_models():
    """
    Load all trained models at startup
    """
    global url_model, email_model, sms_model, model_info
    
    models_dir = 'models'
    
    try:
        # Load URL model
        if os.path.exists(os.path.join(models_dir, 'url_model.pkl')):
            url_model = joblib.load(os.path.join(models_dir, 'url_model.pkl'))
            model_info['url'] = joblib.load(os.path.join(models_dir, 'url_model_info.pkl'))
            logging.info("URL model loaded successfully")
        else:
            logging.warning("URL model not found")
        
        # Load Email model
        if os.path.exists(os.path.join(models_dir, 'email_model.pkl')):
            email_model = joblib.load(os.path.join(models_dir, 'email_model.pkl'))
            model_info['email'] = joblib.load(os.path.join(models_dir, 'email_model_info.pkl'))
            logging.info("Email model loaded successfully")
        else:
            logging.warning("Email model not found")
        
        # Load SMS model
        if os.path.exists(os.path.join(models_dir, 'sms_model.pkl')):
            sms_model = joblib.load(os.path.join(models_dir, 'sms_model.pkl'))
            model_info['sms'] = joblib.load(os.path.join(models_dir, 'sms_model_info.pkl'))
            logging.info("SMS model loaded successfully")
        else:
            logging.warning("SMS model not found")
            
    except Exception as e:
        logging.error(f"Error loading models: {str(e)}")

def preprocess_url(url):
    """Preprocess URL for prediction"""
    url = url.lower()
    url = re.sub(r'https?://', '', url)
    url = re.sub(r'[^\w\s]', ' ', url)
    url = ' '.join(url.split())
    return url

def preprocess_email_text(text):
    """Preprocess email text for prediction"""
    if pd.isna(text) or text == '':
        return ''
    
    text = str(text).lower()
    text = BeautifulSoup(text, 'html.parser').get_text()
    text = re.sub(r'^(subject|from|to|date|reply-to):\s*', '', text, flags=re.MULTILINE)
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', ' EMAIL ', text)
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', ' URL ', text)
    text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', ' PHONE ', text)
    text = re.sub(r'\b\d+\b', ' NUMBER ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()

def preprocess_sms_text(text):
    """Preprocess SMS text for prediction"""
    if pd.isna(text) or text == '':
        return ''
    
    text = str(text).lower()
    
    # Replace common SMS abbreviations
    sms_replacements = {
        r'\bu\b': 'you', r'\bur\b': 'your', r'\br\b': 'are',
        r'\bn\b': 'and', r'\btxt\b': 'text', r'\bmsg\b': 'message',
        r'\bplz\b': 'please', r'\bthx\b': 'thanks', r'\bk\b': 'ok'
    }
    
    for pattern, replacement in sms_replacements.items():
        text = re.sub(pattern, replacement, text)
    
    text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', ' PHONE ', text)
    text = re.sub(r'[£$€¥₹]\d+', ' MONEY ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()

def log_prediction(prediction_type, input_text, prediction, confidence, ip_address):
    """Log prediction for analytics"""
    log_entry = {
        'timestamp': datetime.datetime.now().isoformat(),
        'type': prediction_type,
        'input': input_text[:100],  # Truncate for privacy
        'prediction': prediction,
        'confidence': confidence,
        'ip_address': ip_address
    }
    
    os.makedirs('logs', exist_ok=True)
    with open('logs/predictions.log', 'a') as f:
        f.write(json.dumps(log_entry) + '\n')

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html', model_info=model_info)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        # Get form data
        prediction_type = request.form.get('type')
        input_text = request.form.get('text', '').strip()
        
        if not input_text:
            flash('Please enter some text to analyze.', 'error')
            return redirect(url_for('index'))
        
        if not prediction_type:
            flash('Please select a prediction type.', 'error')
            return redirect(url_for('index'))
        
        # Initialize result
        result = {
            'type': prediction_type,
            'input': input_text,
            'prediction': None,
            'confidence': None,
            'probabilities': None,
            'error': None
        }
        
        # Make prediction based on type
        if prediction_type == 'url':
            if url_model is None:
                result['error'] = 'URL model not available'
            else:
                processed_text = preprocess_url(input_text)
                prediction = url_model.predict([processed_text])[0]
                probabilities = url_model.predict_proba([processed_text])[0]
                
                result['prediction'] = prediction
                result['probabilities'] = dict(zip(url_model.classes_, probabilities))
                result['confidence'] = max(probabilities) * 100
                
        elif prediction_type == 'email':
            if email_model is None:
                result['error'] = 'Email model not available'
            else:
                processed_text = preprocess_email_text(input_text)
                prediction = email_model.predict([processed_text])[0]
                probabilities = email_model.predict_proba([processed_text])[0]
                
                result['prediction'] = prediction
                result['probabilities'] = dict(zip(email_model.classes_, probabilities))
                result['confidence'] = max(probabilities) * 100
                
        elif prediction_type == 'sms':
            if sms_model is None:
                result['error'] = 'SMS model not available'
            else:
                processed_text = preprocess_sms_text(input_text)
                prediction = sms_model.predict([processed_text])[0]
                probabilities = sms_model.predict_proba([processed_text])[0]
                
                result['prediction'] = prediction
                result['probabilities'] = dict(zip(sms_model.classes_, probabilities))
                result['confidence'] = max(probabilities) * 100
        
        else:
            result['error'] = 'Invalid prediction type'
        
        # Log the prediction
        if result['prediction'] is not None:
            log_prediction(
                prediction_type, 
                input_text, 
                result['prediction'], 
                result['confidence'],
                request.remote_addr
            )
        
        return render_template('result.html', result=result)
        
    except Exception as e:
        logging.error(f"Prediction error: {str(e)}")
        flash(f'Error making prediction: {str(e)}', 'error')
        return redirect(url_for('index'))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
        
        prediction_type = data.get('type')
        input_text = data.get('text', '').strip()
        
        if not input_text:
            return jsonify({'error': 'No text provided'}), 400
        
        if not prediction_type:
            return jsonify({'error': 'No prediction type provided'}), 400
        
        # Make prediction
        result = {'type': prediction_type, 'input': input_text}
        
        if prediction_type == 'url' and url_model:
            processed_text = preprocess_url(input_text)
            prediction = url_model.predict([processed_text])[0]
            probabilities = url_model.predict_proba([processed_text])[0]
            
            result.update({
                'prediction': prediction,
                'probabilities': dict(zip(url_model.classes_, probabilities.tolist())),
                'confidence': float(max(probabilities)) * 100
            })
            
        elif prediction_type == 'email' and email_model:
            processed_text = preprocess_email_text(input_text)
            prediction = email_model.predict([processed_text])[0]
            probabilities = email_model.predict_proba([processed_text])[0]
            
            result.update({
                'prediction': prediction,
                'probabilities': dict(zip(email_model.classes_, probabilities.tolist())),
                'confidence': float(max(probabilities)) * 100
            })
            
        elif prediction_type == 'sms' and sms_model:
            processed_text = preprocess_sms_text(input_text)
            prediction = sms_model.predict([processed_text])[0]
            probabilities = sms_model.predict_proba([processed_text])[0]
            
            result.update({
                'prediction': prediction,
                'probabilities': dict(zip(sms_model.classes_, probabilities.tolist())),
                'confidence': float(max(probabilities)) * 100
            })
        else:
            return jsonify({'error': f'Model for {prediction_type} not available'}), 400
        
        # Log the prediction
        log_prediction(
            prediction_type, 
            input_text, 
            result['prediction'], 
            result['confidence'],
            request.remote_addr
        )
        
        return jsonify(result)
        
    except Exception as e:
        logging.error(f"API prediction error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    status = {
        'status': 'healthy',
        'models': {
            'url': url_model is not None,
            'email': email_model is not None,
            'sms': sms_model is not None
        },
        'timestamp': datetime.datetime.now().isoformat()
    }
    return jsonify(status)

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return render_template('error.html', error='Page not found'), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return render_template('error.html', error='Internal server error'), 500

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs('logs', exist_ok=True)
    
    # Load models
    load_models()
    
    # Check if at least one model is loaded
    if not any([url_model, email_model, sms_model]):
        print("⚠️  WARNING: No models found!")
        print("Please train the models first by running:")
        print("  python train_url.py")
        print("  python train_email.py")
        print("  python train_sms.py")
    
    # Run the Flask app
    print("🚀 Starting Flask application...")
    print("💻 Open your browser and go to: http://127.0.0.1:5000")
    
    app.run(
        host='127.0.0.1',
        port=5000,
        debug=True,
        use_reloader=False  # Prevent double loading of models
    )
