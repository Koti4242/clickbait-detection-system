# YouTube Clickbait Detection System

An AI-powered web application that analyzes YouTube videos to detect clickbait content using machine learning models, OCR text extraction from thumbnails, and transcript analysis.

## Features

- **Multi-language Support**: Supports English, Telugu, Hindi, Tamil, and Kannada languages
- **Thumbnail OCR**: Extracts text from video thumbnails using EasyOCR
- **Transcript Analysis**: Fetches and analyzes video transcripts when available
- **Generated Captions**: Creates AI-generated captions from video metadata when transcripts unavailable
- **Advanced Clickbait Detection**: Multi-factor analysis including:
  - **ML-based Detection**: Uses trained machine learning models for accurate clickbait detection
  - **Caption Mismatch Analysis**: Compares generated captions with actual transcripts
  - **Language Mismatch Detection**: Identifies content vs. metadata language mismatches
  - **Engagement Analysis**: Detects suspicious view/like ratios
  - **Fallback System**: Rule-based analysis when ML models are unavailable
- **YouTube API Integration**: Fetches video metadata, statistics, and thumbnails
- **Responsive Web Interface**: Modern, dark-themed UI with real-time analysis results
- **Comprehensive Debugging**: Detailed console output for analysis transparency

## Project Structure

```
Clickbait/
├── clickbait.py              # Main Flask application
├── requirements.txt           # Python dependencies
├── README.md                 # This file
├── models/                   # Trained ML models
│   ├── clickbait_model.pkl
│   ├── clickbait_svm_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── tfidf_bigram_vectorizer.pkl
├── templates/               # HTML templates
│   └── index.html
└── thumbnails/              # Downloaded video thumbnails
```

## Installation and Setup

### Prerequisites

- Python 3.8 or higher
- pip package manager
- YouTube Data API v3 key (see setup instructions below)

### Step 1: Clone or Download the Project

```bash
# If cloning from repository
git clone <repository-url>
cd Clickbait

# Or download and extract the project folder
```

### Step 2: Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### Step 3: Install Python Dependencies

```bash
pip install -r requirements.txt
```

**Note**: FFmpeg is **not required** for this application as we use metadata-based caption generation instead of audio processing.

### Step 5: Get YouTube API Key

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project or select existing one
3. Enable YouTube Data API v3
4. Create credentials (API Key)
5. Copy the API key

### Step 6: Configure API Key

Open `clickbait.py` and replace the placeholder API key:

```python
YOUTUBE_API_KEY = "YOUR_ACTUAL_API_KEY_HERE"  # Replace with your key
```

### Step 7: Run the Application

```bash
python clickbait.py
```

The application will start on `http://127.0.0.1:5000`

## Usage

1. **Open the Web Interface**: Navigate to `http://127.0.0.1:5000` in your browser
2. **Enter YouTube URL**: Paste a YouTube video URL in the input field
3. **Click Analyze**: Click the "Analyze" button to start the analysis
4. **View Results**: The system will display:
   - Video title and statistics
   - Thumbnail with extracted OCR text
   - Transcript availability and content
   - Clickbait detection result with confidence score
   - Analysis details and interpretation

## How It Works

### 1. Video Analysis Pipeline

1. **URL Processing**: Extracts video ID from YouTube URL
2. **Metadata Fetching**: Gets video title, description, views, likes using YouTube API
3. **Thumbnail Download**: Downloads video thumbnail to local storage
4. **OCR Text Extraction**: Uses EasyOCR to extract text from thumbnails in multiple languages
5. **Transcript Fetching**: Attempts to get video transcripts in multiple languages
6. **Caption Generation**: Creates AI-generated captions from video metadata when transcripts unavailable
7. **Multi-Factor Analysis**: Applies comprehensive clickbait detection algorithms
8. **Result Display**: Shows detailed analysis with confidence scores

### 2. Advanced Detection Features

#### **Caption Mismatch Analysis**
- Compares AI-generated captions (from metadata) with actual video transcripts
- Calculates word overlap ratio to detect content mismatches
- Flags videos where title/description doesn't match actual spoken content
- Example: English title but Hindi content triggers mismatch detection

#### **Language Mismatch Detection**
- Identifies when video content language differs from metadata language
- Uses Unicode character analysis for Telugu (క-ళ), Hindi (क-ह), English (A-Z)
- Supports mixed content detection and regional language identification
- Example: Telugu video with English metadata gets flagged

#### **Engagement Analysis**
- Detects suspicious view-to-like ratios indicating potential clickbait
- Handles YouTube API limitations (likes often not available since 2021)
- Estimates likes from comment count when direct data unavailable
- Flags high-view/zero-like videos as strong clickbait indicators

### 3. Detection Scoring System

#### **Point-Based Analysis**
- **Strong Clickbait Indicators**: +2 points each
  - "you won't believe", "secret revealed", "doctors hate", "one weird trick"
- **Moderate Clickbait Indicators**: +1 point each
  - "amazing", "incredible", "top 10", "shocking", "unbelievable"
- **Legitimate Content Indicators**: -1 point each
  - "tutorial", "review", "analysis", "documentary", "interview", "full movie"

#### **Adjustment Factors**
- **Caption Mismatch**: +0.5-1.5 points based on overlap ratio
- **Language Mismatch**: +0.5-1 point for content vs. metadata differences
- **Engagement Mismatch**: +0.5-2 points for suspicious view/like ratios

2. **Language Mismatch Detection**
   - Identifies when video content language differs from metadata language
   - Supports English, Telugu, Hindi, and mixed content detection
   - Uses Unicode character analysis for accurate language identification

3. **Engagement Analysis**
   - Detects suspicious view-to-like ratios
   - Handles YouTube API limitations (likes often not available)
   - Estimates likes from comments when direct data unavailable
   - Flags high-view/zero-like videos as potential clickbait

#### **Detection Scoring**
- **Strong Indicators**: "you won't believe", "secret revealed", "doctors hate" (+2 points)
- **Moderate Indicators**: "amazing", "incredible", "top 10", "shocking" (+1 point)
- **Legitimate Indicators**: "tutorial", "review", "documentary", "interview" (-1 point)
- **Caption Mismatch**: Low overlap <12% (+1 point), <20% (+0.5 points)
- **Language Mismatch**: Regional content + English metadata (+1 point)
- **Engagement Mismatch**: High views + no/low likes (+0.5-2 points)

#### **Decision Threshold**
- **Clickbait**: Total score >0.5 points
- **Confidence**: Calculated based on score strength and ML model probability

## Technical Details

### Machine Learning Models

- **Logistic Regression**: Binary classification model
- **Linear SVM**: Support Vector Machine for pattern detection
- **TF-IDF Vectorizers**: Text feature extraction (unigram and bigram)

### OCR Configuration

- **EasyOCR**: Multi-language text recognition
- **Language Readers**: Separate readers for optimal accuracy
- **Text Cleaning**: Intelligent filtering of OCR artifacts

### API Integrations

- **YouTube Data API v3**: Video metadata and statistics
- **YouTube Transcript API**: Transcript fetching
- **EasyOCR**: Text recognition from images

## Troubleshooting

### Common Issues

1. **API Key Errors**
   - Ensure YouTube Data API v3 is enabled
   - Check API key is correctly copied
   - Verify API quota isn't exceeded

2. **OCR Not Working**
   - Ensure EasyOCR models are downloaded (first run may take time)
   - Check thumbnail images are being downloaded properly
   - Verify image quality and text readability

3. **Transcript Not Available**
   - Not all videos have transcripts available
   - Try videos with auto-generated captions
   - System will work with thumbnail and title analysis

4. **ML Model Errors**
   - System includes fallback rule-based detection
   - Models may show version compatibility warnings (safe to ignore)
   - Analysis continues with alternative methods

### Performance Tips

- **First Run**: EasyOCR models download on first use (may take several minutes)
- **GPU Support**: System detects and uses GPU if available for faster processing
- **Memory Usage**: Large models may require sufficient RAM

## Dependencies

See `requirements.txt` for complete list of packages and versions:

### Core Dependencies
- **Flask**: Web framework for serving the application
- **EasyOCR**: Text recognition from video thumbnails
- **YouTube Transcript API**: Transcript fetching from YouTube videos
- **Google API Client**: YouTube Data API access
- **scikit-learn**: Machine learning model loading and predictions
- **NumPy**: Numerical computations and array operations
- **Requests**: HTTP requests for API calls
- **Pillow**: Image processing for thumbnails
- **Joblib**: Model serialization and loading

### Removed Dependencies
The following packages were previously included but are **no longer required**:
- ~~**SpeechRecognition**~~: Audio processing replaced by metadata-based caption generation
- ~~**pydub**~~: Audio conversion replaced by metadata-based caption generation  
- ~~**yt-dlp**~~: Video download replaced by metadata-based caption generation

### Why FFmpeg was removed
- **Simplified Architecture**: Uses YouTube metadata API instead of audio processing
- **Faster Performance**: No need to download and process large audio files
- **Better Reliability**: Doesn't depend on external FFmpeg installation
- **Cross-Platform**: Works on all systems without additional setup

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is for educational and research purposes. Please ensure compliance with YouTube's Terms of Service and API usage policies.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Verify all dependencies are installed
3. Ensure API keys are properly configured
4. Check console output for detailed error messages

---

**Note**: This system is designed for educational purposes and research. The detection accuracy may vary based on video content, language, and quality of available data.
