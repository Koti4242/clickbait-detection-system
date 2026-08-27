from flask import Flask, render_template, request, jsonify, redirect, url_for
import os
import pandas as pd
from config import Config
from database import init_db, save_analysis, get_history
from services.youtube_service import fetch_video_data, extract_video_id
from services.transcript_service import fetch_transcript
from services.ocr_service import extract_text_from_thumbnail
from services.nlp_patterns import analyze_text_patterns
from models.ml_pipeline import pipeline
from models.ensemble import calculate_ensemble_score
from models.explainability import generate_explanation

app = Flask(__name__)
app.config.from_object(Config)

# Initialize database
init_db()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    url = request.form.get('url')
    manual_title = request.form.get('manual_title')
    
    if url:
        return _analyze_youtube(url)
    elif manual_title:
        return _analyze_manual(request.form)
    
    return redirect(url_for('index'))

def _analyze_youtube(url):
    video_id = extract_video_id(url)
    if not video_id:
        return render_template('index.html', error="Invalid YouTube URL")
        
    # 1. Fetch Metadata
    metadata = fetch_video_data(url)
    if not metadata:
        return render_template('index.html', error="Failed to fetch video details")
        
    # 2. Fetch OCR
    ocr_text = extract_text_from_thumbnail(metadata.get('thumbnail_url'))
    
    # 3. Fetch Transcript
    transcript = fetch_transcript(video_id)
    
    # 4. Text/NLP Patterns
    full_text = f"{metadata.get('title', '')} {ocr_text}"
    patterns = analyze_text_patterns(full_text, metadata.get('description', ''))
    
    # 5. ML Models
    text_prob = pipeline.predict_text(metadata.get('title'), metadata.get('description'), ocr_text)
    similarity = pipeline.calculate_title_transcript_similarity(metadata.get('title'), transcript)
    
    # 6. Ensemble & Explainability
    ensemble_results = calculate_ensemble_score(text_prob, metadata, patterns, similarity)
    
    analysis_data = {
        **metadata,
        **ensemble_results,
        'ocr_text': ocr_text,
        'transcript_available': bool(transcript),
        'title_similarity': similarity,
        'patterns': patterns,
        'text_prob': text_prob,
        'transcript_preview': (transcript[:300] + '...') if transcript else None
    }
    
    analysis_data['explanations'] = generate_explanation(analysis_data)
    
    # Save to history
    save_analysis(analysis_data)
    
    return render_template('result.html', data=analysis_data)

def _analyze_manual(form_data):
    metadata = {
        'title': form_data.get('manual_title', ''),
        'description': form_data.get('manual_desc', ''),
        'views': int(form_data.get('manual_views', 0) or 0),
        'likes': int(form_data.get('manual_likes', 0) or 0),
        'thumbnail_url': ''
    }
    
    transcript = form_data.get('manual_transcript', '')
    patterns = analyze_text_patterns(metadata['title'], metadata['description'])
    text_prob = pipeline.predict_text(metadata['title'], metadata['description'], "")
    similarity = pipeline.calculate_title_transcript_similarity(metadata['title'], transcript) if transcript else None
    
    ensemble_results = calculate_ensemble_score(text_prob, metadata, patterns, similarity)
    
    analysis_data = {
        **metadata,
        **ensemble_results,
        'ocr_text': '',
        'transcript_available': bool(transcript),
        'title_similarity': similarity,
        'patterns': patterns,
        'text_prob': text_prob,
        'transcript_preview': (transcript[:300] + '...') if transcript else None
    }
    
    analysis_data['explanations'] = generate_explanation(analysis_data)
    save_analysis(analysis_data)
    
    return render_template('result.html', data=analysis_data)

@app.route('/dashboard')
def dashboard():
    history = get_history()
    total = len(history)
    clickbait_count = sum(1 for item in history if item['prediction'] == 'CLICKBAIT')
    
    stats = {
        'total': total,
        'clickbait_count': clickbait_count,
        'safe_count': total - clickbait_count,
        'clickbait_pct': round((clickbait_count / total * 100), 1) if total > 0 else 0,
        # Performance object from ml_pipeline contains actual metrics of baselines
        'models': pipeline.performance
    }
    
    return render_template('dashboard.html', stats=stats)

@app.route('/history')
def history():
    records = get_history()
    return render_template('history.html', history=records)

@app.route('/about')
def about():
    return render_template('about.html')

if __name__ == '__main__':
    app.run(debug=True, port=5000)
