#!/usr/bin/env python3
"""
URL Phishing Detection Model Training Script
============================================

This script trains a machine learning model to detect phishing URLs.
It processes the phishing_urls.csv dataset and creates a trained model
for classification of URLs as phishing, benign, or defacement.
"""

import pandas as pd
import numpy as np
import re
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline
from urllib.parse import urlparse
import warnings
warnings.filterwarnings('ignore')

def extract_url_features(url):
    """
    Extract features from URL for better classification
    """
    features = []
    
    # Basic URL components
    parsed = urlparse(url)
    domain = parsed.netloc
    path = parsed.path
    query = parsed.query
    
    # Length features
    features.append(len(url))
    features.append(len(domain))
    features.append(len(path))
    features.append(len(query))
    
    # Character count features
    features.append(url.count('.'))
    features.append(url.count('-'))
    features.append(url.count('_'))
    features.append(url.count('/'))
    features.append(url.count('?'))
    features.append(url.count('='))
    features.append(url.count('&'))
    
    # Suspicious patterns
    features.append(1 if 'http://' in url else 0)  # Non-HTTPS
    features.append(1 if any(char.isdigit() for char in domain) else 0)  # Digits in domain
    features.append(1 if any(char in url for char in ['@', '~']) else 0)  # Suspicious chars
    
    return features

def preprocess_url(url):
    """
    Preprocess URL for text analysis
    """
    # Convert to lowercase
    url = url.lower()
    
    # Remove protocol
    url = re.sub(r'https?://', '', url)
    
    # Replace special characters with spaces
    url = re.sub(r'[^\w\s]', ' ', url)
    
    # Remove extra whitespaces
    url = ' '.join(url.split())
    
    return url

def load_and_prepare_data():
    """
    Load and prepare the URL dataset
    """
    print("Loading URL dataset...")
    
    # Load the dataset
    df = pd.read_csv('datasets/phishing_urls.csv.csv')
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Label distribution:\n{df['type'].value_counts()}")
    
    # Prepare features and labels
    urls = df['url'].astype(str)
    labels = df['type']
    
    # Preprocess URLs for text analysis
    processed_urls = [preprocess_url(url) for url in urls]
    
    print("\nData preprocessing completed!")
    return processed_urls, labels

def train_model():
    """
    Train the URL phishing detection model
    """
    print("Starting URL phishing detection model training...")
    
    # Load and prepare data
    processed_urls, labels = load_and_prepare_data()
    
    # Split the data (use smaller sample for faster training)
    sample_size = min(50000, len(processed_urls))
    processed_urls_sample = processed_urls[:sample_size]
    labels_sample = labels.iloc[:sample_size]
    
    X_train, X_test, y_train, y_test = train_test_split(
        processed_urls_sample, labels_sample, test_size=0.2, random_state=42, stratify=labels_sample
    )
    
    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    # Create the model pipeline
    print("\nCreating model pipeline...")
    
    model_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=5,
            max_df=0.95
        )),
        ('classifier', RandomForestClassifier(
            n_estimators=50,
            random_state=42,
            n_jobs=2,
            class_weight='balanced',
            max_depth=10
        ))
    ])
    
    # Train the model
    print("Training the model...")
    model_pipeline.fit(X_train, y_train)
    
    # Make predictions
    print("Making predictions...")
    y_pred = model_pipeline.predict(X_test)
    
    # Evaluate the model
    print("\n" + "="*50)
    print("MODEL EVALUATION RESULTS")
    print("="*50)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Save the model
    print("\nSaving the model...")
    os.makedirs('models', exist_ok=True)
    joblib.dump(model_pipeline, 'models/url_model.pkl')
    
    # Save model metadata
    model_info = {
        'model_type': 'URL Phishing Detection',
        'algorithm': 'Random Forest + TF-IDF',
        'accuracy': accuracy,
        'features': 'TF-IDF Vectorized URLs',
        'classes': list(model_pipeline.classes_),
        'training_samples': len(X_train),
        'test_samples': len(X_test)
    }
    
    joblib.dump(model_info, 'models/url_model_info.pkl')
    
    print("URL phishing detection model saved successfully!")
    print(f"Model file: models/url_model.pkl")
    print(f"Model info: models/url_model_info.pkl")
    
    return model_pipeline, accuracy

def test_model_predictions():
    """
    Test the trained model with sample URLs
    """
    print("\n" + "="*50)
    print("TESTING MODEL WITH SAMPLE URLs")
    print("="*50)
    
    # Load the trained model
    model = joblib.load('models/url_model.pkl')
    
    # Test URLs
    test_urls = [
        "google.com",
        "phishing-site-fake-bank.com",
        "facebook.com",
        "amazon-security-update.net",
        "github.com",
        "paypal-verification-urgent.org"
    ]
    
    for url in test_urls:
        processed_url = preprocess_url(url)
        prediction = model.predict([processed_url])[0]
        probabilities = model.predict_proba([processed_url])[0]
        
        print(f"URL: {url}")
        print(f"Prediction: {prediction}")
        print(f"Probabilities: {dict(zip(model.classes_, probabilities))}")
        print("-" * 40)

if __name__ == "__main__":
    try:
        # Train the model
        model, accuracy = train_model()
        
        # Test with sample predictions
        test_model_predictions()
        
        print(f"\n✅ URL phishing detection model training completed successfully!")
        print(f"Final accuracy: {accuracy:.4f}")
        
    except Exception as e:
        print(f"❌ Error during model training: {str(e)}")
        import traceback
        traceback.print_exc()
