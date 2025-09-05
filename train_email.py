#!/usr/bin/env python3
"""
Email Spam Detection Model Training Script
==========================================

This script trains a machine learning model to detect spam emails.
It processes the email_spam.csv dataset and creates a trained model
for classification of emails as spam or ham (legitimate).
"""

import pandas as pd
import numpy as np
import re
import joblib
import os
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline
from bs4 import BeautifulSoup
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print("Downloading NLTK punkt tokenizer...")
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    print("Downloading NLTK stopwords...")
    nltk.download('stopwords')

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

def preprocess_email_text(text):
    """
    Preprocess email text for analysis
    """
    if pd.isna(text) or text == '':
        return ''
    
    # Convert to string and lowercase
    text = str(text).lower()
    
    # Remove HTML tags if present
    text = BeautifulSoup(text, 'html.parser').get_text()
    
    # Remove email headers (Subject:, From:, etc.)
    text = re.sub(r'^(subject|from|to|date|reply-to):\s*', '', text, flags=re.MULTILINE)
    
    # Remove email addresses
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', ' EMAIL ', text)
    
    # Remove URLs
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', ' URL ', text)
    
    # Remove phone numbers
    text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', ' PHONE ', text)
    
    # Remove numbers
    text = re.sub(r'\b\d+\b', ' NUMBER ', text)
    
    # Remove special characters and extra spaces
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    
    # Remove stopwords
    try:
        stop_words = set(stopwords.words('english'))
        words = word_tokenize(text)
        text = ' '.join([word for word in words if word not in stop_words and len(word) > 2])
    except:
        # Fallback if NLTK fails
        text = ' '.join([word for word in text.split() if len(word) > 2])
    
    return text.strip()

def load_and_prepare_data():
    """
    Load and prepare the email dataset
    """
    print("Loading email dataset...")
    
    # Load the dataset
    df = pd.read_csv('datasets/email_spam.csv.csv')
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Check the structure and prepare data
    if 'label' in df.columns and 'text' in df.columns:
        emails = df['text'].astype(str)
        labels = df['label']
    elif 'label_num' in df.columns and 'text' in df.columns:
        emails = df['text'].astype(str)
        # Convert numeric labels to text
        labels = df['label_num'].map({0: 'ham', 1: 'spam'})
    else:
        # Try to infer from available columns
        text_col = [col for col in df.columns if 'text' in col.lower() or 'message' in col.lower() or 'email' in col.lower()]
        label_col = [col for col in df.columns if 'label' in col.lower() or 'class' in col.lower()]
        
        if text_col and label_col:
            emails = df[text_col[0]].astype(str)
            labels = df[label_col[0]]
        else:
            raise ValueError("Could not identify text and label columns in the dataset")
    
    print(f"Label distribution:\n{labels.value_counts()}")
    
    # Preprocess emails
    print("Preprocessing email texts...")
    processed_emails = [preprocess_email_text(email) for email in emails]
    
    # Remove empty emails
    valid_indices = [i for i, email in enumerate(processed_emails) if email.strip() != '']
    processed_emails = [processed_emails[i] for i in valid_indices]
    labels = labels.iloc[valid_indices]
    
    print(f"After preprocessing: {len(processed_emails)} emails")
    print("\nData preprocessing completed!")
    
    return processed_emails, labels

def train_model():
    """
    Train the email spam detection model
    """
    print("Starting email spam detection model training...")
    
    # Load and prepare data
    processed_emails, labels = load_and_prepare_data()
    
    # Split the data (use smaller sample for faster training)
    sample_size = min(20000, len(processed_emails))
    processed_emails_sample = processed_emails[:sample_size]
    labels_sample = labels.iloc[:sample_size]
    
    X_train, X_test, y_train, y_test = train_test_split(
        processed_emails_sample, labels_sample, test_size=0.2, random_state=42, stratify=labels_sample
    )
    
    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    # Create the model pipeline
    print("\nCreating model pipeline...")
    
    model_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=8000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=5,
            max_df=0.95,
            lowercase=True
        )),
        ('classifier', LogisticRegression(
            random_state=42,
            max_iter=500,
            class_weight='balanced',
            C=1.0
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
    joblib.dump(model_pipeline, 'models/email_model.pkl')
    
    # Save model metadata
    model_info = {
        'model_type': 'Email Spam Detection',
        'algorithm': 'Logistic Regression + TF-IDF',
        'accuracy': accuracy,
        'features': 'TF-IDF Vectorized Email Text',
        'classes': list(model_pipeline.classes_),
        'training_samples': len(X_train),
        'test_samples': len(X_test)
    }
    
    joblib.dump(model_info, 'models/email_model_info.pkl')
    
    print("Email spam detection model saved successfully!")
    print(f"Model file: models/email_model.pkl")
    print(f"Model info: models/email_model_info.pkl")
    
    return model_pipeline, accuracy

def test_model_predictions():
    """
    Test the trained model with sample emails
    """
    print("\n" + "="*50)
    print("TESTING MODEL WITH SAMPLE EMAILS")
    print("="*50)
    
    # Load the trained model
    model = joblib.load('models/email_model.pkl')
    
    # Test emails
    test_emails = [
        "Hi, how are you doing today? Let's meet for lunch tomorrow.",
        "URGENT! You have won $1,000,000! Click here to claim your prize NOW!",
        "Your meeting is scheduled for 3 PM today. Please confirm your attendance.",
        "LIMITED TIME OFFER! Get 90% off on all products. ACT NOW before it's too late!",
        "Can you please send me the project report by end of day?",
        "CONGRATULATIONS! You are the lucky winner of our lottery. Send your bank details to claim."
    ]
    
    for email in test_emails:
        processed_email = preprocess_email_text(email)
        prediction = model.predict([processed_email])[0]
        probabilities = model.predict_proba([processed_email])[0]
        
        print(f"Email: {email[:60]}...")
        print(f"Prediction: {prediction}")
        print(f"Probabilities: {dict(zip(model.classes_, probabilities))}")
        print("-" * 60)

if __name__ == "__main__":
    try:
        # Train the model
        model, accuracy = train_model()
        
        # Test with sample predictions
        test_model_predictions()
        
        print(f"\n✅ Email spam detection model training completed successfully!")
        print(f"Final accuracy: {accuracy:.4f}")
        
    except Exception as e:
        print(f"❌ Error during model training: {str(e)}")
        import traceback
        traceback.print_exc()
