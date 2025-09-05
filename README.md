# Phishing & Spam Detection System

A comprehensive machine learning-based web application for detecting phishing URLs, spam emails, and malicious SMS messages using Flask and scikit-learn.

## 🚀 Features

- **URL Phishing Detection**: Analyze URLs to identify potential phishing websites
- **Email Spam Detection**: Classify emails as spam or legitimate (ham)
- **SMS Spam Detection**: Detect spam in text messages and SMS
- **Real-time Analysis**: Get instant predictions with confidence scores
- **Professional Web Interface**: Clean, responsive design with Bootstrap
- **API Endpoints**: RESTful API for programmatic access
- **Comprehensive Logging**: Track predictions and system performance
- **High Accuracy Models**: Machine learning models with 90%+ accuracy

## 📋 Prerequisites

- Python 3.11 or higher
- Windows, macOS, or Linux operating system
- At least 2GB RAM
- 1GB available disk space

## 🛠️ Installation & Setup

### 1. Clone or Download the Project

```bash
# If using git
git clone <repository-url>
cd phishing-detection-system

# Or download and extract the ZIP file
```

### 2. Create Virtual Environment

```bash
# Create virtual environment
python3.11 -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download NLTK Data (Automatic)

The application will automatically download required NLTK data when you first run the training scripts.

## 📊 Data Preparation

The project includes three datasets in the `datasets/` folder:

- `phishing_urls.csv.csv` - URL phishing detection dataset
- `email_spam.csv.csv` - Email spam detection dataset  
- `sms_spam.csv.csv` - SMS spam detection dataset

**Note**: Ensure your datasets are properly formatted with appropriate columns for text and labels.

## 🧠 Model Training

Train all three machine learning models before running the web application:

### Train URL Phishing Detection Model

```bash
python train_url.py
```

### Train Email Spam Detection Model

```bash
python train_email.py
```

### Train SMS Spam Detection Model

```bash
python train_sms.py
```

**Expected Output**: Each training script will:
- Load and preprocess the dataset
- Train the machine learning model
- Display evaluation metrics (accuracy, precision, recall)
- Save the trained model to `models/` folder
- Test with sample predictions

## 🌐 Running the Web Application

### Start the Flask Development Server

```bash
python app.py
```

### Access the Application

Open your web browser and navigate to: **http://127.0.0.1:5000**

## 📱 Using the Application

### Web Interface

1. **Select Detection Type**: Choose URL, Email, or SMS detection
2. **Enter Content**: Input the content you want to analyze
3. **Get Results**: View the prediction with confidence scores
4. **Follow Recommendations**: Review security recommendations

### API Usage

The application also provides REST API endpoints:

#### POST /api/predict

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "type": "url",
    "text": "suspicious-website.com"
  }'
```

#### Response Format

```json
{
  "type": "url",
  "input": "suspicious-website.com",
  "prediction": "phishing",
  "confidence": 85.7,
  "probabilities": {
    "benign": 0.143,
    "phishing": 0.857
  }
}
```

## 🏗️ Project Structure

```
phishing-detection-system/
├── datasets/                    # Training datasets
│   ├── phishing_urls.csv.csv
│   ├── email_spam.csv.csv
│   └── sms_spam.csv.csv
├── models/                      # Trained ML models
│   ├── url_model.pkl
│   ├── email_model.pkl
│   ├── sms_model.pkl
│   ├── url_model_info.pkl
│   ├── email_model_info.pkl
│   └── sms_model_info.pkl
├── templates/                   # HTML templates
│   ├── base.html
│   ├── index.html
│   ├── result.html
│   └── error.html
├── static/                      # Static files
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── script.js
├── logs/                        # Application logs
│   ├── app.log
│   └── predictions.log
├── train_url.py                 # URL model training script
├── train_email.py               # Email model training script
├── train_sms.py                 # SMS model training script
├── app.py                       # Flask web application
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

## 🔧 Configuration

### Environment Variables

You can customize the application by setting these environment variables:

```bash
# Flask configuration
export FLASK_ENV=development
export FLASK_DEBUG=True

# Model paths (optional)
export MODEL_PATH=./models/
export LOG_PATH=./logs/
```

### Application Settings

Key settings in `app.py`:

- **Host**: `127.0.0.1` (localhost)
- **Port**: `5000`
- **Debug Mode**: `True` (for development)

## 📈 Model Performance

### URL Phishing Detection
- **Algorithm**: Random Forest + TF-IDF
- **Expected Accuracy**: ~95%
- **Features**: URL structure, domain analysis, text patterns

### Email Spam Detection  
- **Algorithm**: Logistic Regression + TF-IDF
- **Expected Accuracy**: ~98%
- **Features**: Email content, headers, linguistic patterns

### SMS Spam Detection
- **Algorithm**: Multinomial Naive Bayes + TF-IDF  
- **Expected Accuracy**: ~97%
- **Features**: Message content, SMS-specific patterns

## 🔍 Troubleshooting

### Common Issues

#### 1. Models Not Found Error
```
⚠️ WARNING: No models found!
```
**Solution**: Run the training scripts first:
```bash
python train_url.py
python train_email.py  
python train_sms.py
```

#### 2. NLTK Data Missing
```
LookupError: Resource punkt not found
```
**Solution**: The training scripts automatically download NLTK data, but you can manually install:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

#### 3. Port Already in Use
```
OSError: [Errno 48] Address already in use
```
**Solution**: Use a different port:
```bash
# Modify app.py or use environment variable
export FLASK_PORT=5001
```

#### 4. Memory Issues During Training
**Solution**: 
- Reduce dataset size for testing
- Increase system RAM
- Use smaller `max_features` in TF-IDF vectorizers

### Performance Optimization

1. **Reduce Model Size**: Lower `max_features` in vectorizers
2. **Enable Caching**: Add Redis for model result caching
3. **Use Production Server**: Deploy with Gunicorn instead of Flask dev server

## 🔒 Security Considerations

### Production Deployment

When deploying to production:

1. **Change Secret Key**: Update `app.secret_key` in `app.py`
2. **Disable Debug Mode**: Set `debug=False`
3. **Use HTTPS**: Configure SSL/TLS certificates
4. **Rate Limiting**: Implement API rate limiting
5. **Input Validation**: Additional server-side validation
6. **Logging**: Configure proper log rotation

### Privacy & Data Protection

- **No Data Storage**: The application doesn't store analyzed content
- **Local Processing**: All analysis happens locally
- **Minimal Logging**: Only metadata is logged, not full content
- **No External Calls**: Models run offline, no data sent to external services

## 🚀 Deployment Options

### Local Development
```bash
python app.py
```

### Production with Gunicorn
```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### Docker Deployment
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 5000
CMD ["python", "app.py"]
```

### Cloud Deployment
- **Heroku**: Use `Procfile` with gunicorn
- **AWS**: Deploy to EC2 or Elastic Beanstalk
- **Google Cloud**: Use App Engine or Cloud Run
- **Azure**: Deploy to App Service

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **scikit-learn**: Machine learning algorithms
- **Flask**: Web framework
- **Bootstrap**: UI components
- **NLTK**: Natural language processing
- **Font Awesome**: Icons

## 📞 Support

For support and questions:

1. **Check Troubleshooting Section**: Most common issues are covered above
2. **Review Logs**: Check `logs/app.log` for error details
3. **Test Models**: Verify models are trained and working
4. **Check Dependencies**: Ensure all requirements are installed

## 🔄 Updates & Maintenance

### Regular Maintenance
- **Update Dependencies**: Run `pip list --outdated` periodically
- **Retrain Models**: Update models with new data regularly
- **Monitor Performance**: Check prediction accuracy over time
- **Review Logs**: Analyze usage patterns and errors

### Version History
- **v1.0.0**: Initial release with basic detection capabilities
- **Future**: Additional model types, API improvements, performance optimization

---

**Built with ❤️ for cybersecurity and machine learning**
# ml-based--url
