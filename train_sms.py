#!/usr/bin/env python3
"""
SMS Spam Detection Model Training Script
========================================

This script trains a machine learning model to detect spam SMS messages.
It processes the sms_spam.csv dataset and creates a trained model
for classification of SMS messages as spam or ham (legitimate).
"""

import pandas as pd
import numpy as np
import re
import joblib
import os
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline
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

def preprocess_sms_text(text):
    """
    Preprocess SMS text for analysis
    """
    if pd.isna(text) or text == '':
        return ''
    
    # Convert to string and lowercase
    text = str(text).lower()
    
    # Remove phone numbers
    text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', ' PHONE ', text)
    text = re.sub(r'\b\d{5,}\b', ' NUMBER ', text)
    
    # Replace common SMS abbreviations and normalize
    sms_replacements = {
        r'\bu\b': 'you',
        r'\bur\b': 'your',
        r'\br\b': 'are',
        r'\bn\b': 'and',
        r'\bda\b': 'the',
        r'\btxt\b': 'text',
        r'\bmsg\b': 'message',
        r'\bplz\b': 'please',
        r'\bthx\b': 'thanks',
        r'\bk\b': 'ok',
        r'\bwat\b': 'what',
        r'\bwith\b': 'with',
        r'\bcall\b': 'call',
        r'\bfree\b': 'free',
        r'\bwin\b': 'win',
        r'\bprize\b': 'prize',
        r'\bclick\b': 'click',
        r'\bwww\b': 'website',
        r'\bhttp\b': 'website'
    }
    
    for pattern, replacement in sms_replacements.items():
        text = re.sub(pattern, replacement, text)
    
    # Remove URLs
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', ' WEBSITE ', text)
    
    # Remove currency symbols and amounts
    text = re.sub(r'[£$€¥₹]\d+', ' MONEY ', text)
    text = re.sub(r'\d+\s*[£$€¥₹]', ' MONEY ', text)
    
    # Remove special characters but keep spaces
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text)
    
    # Remove stopwords
    try:
        stop_words = set(stopwords.words('english'))
        # Add SMS-specific stopwords
        stop_words.update(['hi', 'hello', 'hey', 'ok', 'yeah', 'yes', 'no'])
        
        words = word_tokenize(text)
        text = ' '.join([word for word in words if word not in stop_words and len(word) > 1])
    except:
        # Fallback if NLTK fails
        text = ' '.join([word for word in text.split() if len(word) > 1])
    
    return text.strip()

def load_and_prepare_data():
    """
    Load and prepare the SMS dataset
    """
    print("Loading SMS dataset...")
    
    # Load the dataset with different encodings
    try:
        df = pd.read_csv('datasets/sms_spam.csv.csv', encoding='utf-8')
    except UnicodeDecodeError:
        try:
            df = pd.read_csv('datasets/sms_spam.csv.csv', encoding='latin-1')
        except UnicodeDecodeError:
            df = pd.read_csv('datasets/sms_spam.csv.csv', encoding='cp1252')
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # The SMS dataset typically has columns v1 (label) and v2 (text)
    if 'v1' in df.columns and 'v2' in df.columns:
        labels = df['v1']
        messages = df['v2'].astype(str)
    elif 'label' in df.columns and 'text' in df.columns:
        labels = df['label']
        messages = df['text'].astype(str)
    elif 'label' in df.columns and 'message' in df.columns:
        labels = df['label']
        messages = df['message'].astype(str)
    else:
        # Try to infer from available columns
        text_cols = [col for col in df.columns if any(keyword in col.lower() 
                    for keyword in ['text', 'message', 'sms', 'v2'])]
        label_cols = [col for col in df.columns if any(keyword in col.lower() 
                     for keyword in ['label', 'class', 'type', 'v1'])]
        
        if text_cols and label_cols:
            messages = df[text_cols[0]].astype(str)
            labels = df[label_cols[0]]
        else:
            raise ValueError("Could not identify text and label columns in the dataset")
    
    print(f"Label distribution:\n{labels.value_counts()}")
    
    # Preprocess messages
    print("Preprocessing SMS texts...")
    processed_messages = [preprocess_sms_text(msg) for msg in messages]
    
    # Remove empty messages
    valid_indices = [i for i, msg in enumerate(processed_messages) if msg.strip() != '']
    processed_messages = [processed_messages[i] for i in valid_indices]
    labels = labels.iloc[valid_indices]
    
    print(f"After preprocessing: {len(processed_messages)} messages")
    print("\nData preprocessing completed!")
    
    return processed_messages, labels

def train_model():
    """
    Train the SMS spam detection model
    """
    print("Starting SMS spam detection model training...")
    
    # Load and prepare data
    processed_messages, labels = load_and_prepare_data()
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        processed_messages, labels, test_size=0.2, random_state=42, stratify=labels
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
            min_df=2,
            max_df=0.95,
            lowercase=True,
            strip_accents='ascii'
        )),
        ('classifier', MultinomialNB(
            alpha=0.1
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
    joblib.dump(model_pipeline, 'models/sms_model.pkl')
    
    # Save model metadata
    model_info = {
        'model_type': 'SMS Spam Detection',
        'algorithm': 'Multinomial Naive Bayes + TF-IDF',
        'accuracy': accuracy,
        'features': 'TF-IDF Vectorized SMS Text',
        'classes': list(model_pipeline.classes_),
        'training_samples': len(X_train),
        'test_samples': len(X_test)
    }
    
    joblib.dump(model_info, 'models/sms_model_info.pkl')
    
    print("SMS spam detection model saved successfully!")
    print(f"Model file: models/sms_model.pkl")
    print(f"Model info: models/sms_model_info.pkl")
    
    return model_pipeline, accuracy

def test_model_predictions():
    """
    Test the trained model with sample SMS messages
    """
    print("\n" + "="*50)
    print("TESTING MODEL WITH SAMPLE SMS MESSAGES")
    print("="*50)
    
    # Load the trained model
    model = joblib.load('models/sms_model.pkl')
    
    # Test messages
    test_messages = [
        "Hey, are you free for dinner tonight?",
        "URGENT! You have won £1000 cash prize! Call 09061701461 to claim. Limited time offer!",
        "Meeting scheduled for 2 PM tomorrow. Please confirm.",
        "FREE entry in 2 a weekly comp to win FA Cup tickets. Text FA to 87121 to receive entry question",
        "Can you pick up some milk on your way home?",
        "CONGRATULATIONS! You are selected to receive a £900 prize reward! Call now!",
        "Thanks for the help today. Really appreciate it.",
        "Click here to claim your free gift card worth $100! Limited time only!"
    ]
    
    for message in test_messages:
        processed_message = preprocess_sms_text(message)
        prediction = model.predict([processed_message])[0]
        probabilities = model.predict_proba([processed_message])[0]
        
        print(f"Message: {message[:50]}...")
        print(f"Prediction: {prediction}")
        print(f"Probabilities: {dict(zip(model.classes_, probabilities))}")
        print("-" * 60)

if __name__ == "__main__":
    try:
        # Train the model
        model, accuracy = train_model()
        
        # Test with sample predictions
        test_model_predictions()
        
        print(f"\n✅ SMS spam detection model training completed successfully!")
        print(f"Final accuracy: {accuracy:.4f}")
        
    except Exception as e:
        print(f"❌ Error during model training: {str(e)}")
        import traceback
        traceback.print_exc()
