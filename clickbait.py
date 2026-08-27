# -*- coding: utf-8 -*-
import os
import requests
import joblib
import numpy as np
from flask import Flask, render_template, request
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from urllib.parse import urlparse, parse_qs
import easyocr
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound, VideoUnavailable
import sklearn.exceptions

app = Flask(__name__)

# ------------------ ML MODELS ------------------
MODEL_DIR = "models"

try:
    logreg_model = joblib.load(os.path.join(MODEL_DIR, "clickbait_model.pkl"))
    svm_model = joblib.load(os.path.join(MODEL_DIR, "clickbait_svm_model.pkl"))
    
    tfidf_vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    tfidf_bigram_vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_bigram_vectorizer.pkl"))
    
    # Check if vectorizers are fitted
    if not hasattr(tfidf_vectorizer, 'idf_'):
        print("[!] TF-IDF vectorizer not fitted, fitting with sample data...")
        sample_texts = ["this is a sample text for fitting", "another sample text for the vectorizer"]
        tfidf_vectorizer.fit(sample_texts)
    
    if not hasattr(tfidf_bigram_vectorizer, 'idf_'):
        print("[!] Bigram TF-IDF vectorizer not fitted, fitting with sample data...")
        sample_texts = ["this is a sample text for fitting", "another sample text for the vectorizer"]
        tfidf_bigram_vectorizer.fit(sample_texts)
    
    print("[+] All ML models loaded successfully")
except Exception as e:
    print(f"[-] Error loading ML models: {e}")
    print("[!] System will use rule-based detection only")
    logreg_model = None
    svm_model = None
    tfidf_vectorizer = None
    tfidf_bigram_vectorizer = None

# ------------------ EasyOCR ------------------
# Initialize multiple readers for different language combinations
english_reader = easyocr.Reader(['en'])
telugu_reader = easyocr.Reader(['te', 'en'])  # Telugu needs to be paired with English
hindi_reader = easyocr.Reader(['hi', 'en'])   # Hindi needs to be paired with English

# ------------------ YouTube API ------------------
YOUTUBE_API_KEY = "AIzaSyBRggfAzM7PW4roTKUFbGDBiu7Y0D5paOQ"  # replace with your key
youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)

# ------------------ Helpers ------------------
def extract_video_id(youtube_url):
    parsed = urlparse(youtube_url)
    if "youtube.com" in parsed.netloc:
        return parse_qs(parsed.query).get("v", [None])[0]
    if "youtu.be" in parsed.netloc:
        return parsed.path[1:]
    return None

def download_thumbnail(url, video_id):
    folder = "thumbnails"
    os.makedirs(folder, exist_ok=True)
    out_path = os.path.join(folder, f"{video_id}.jpg")
    r = requests.get(url)
    r.raise_for_status()
    with open(out_path, "wb") as f:
        f.write(r.content)
    return out_path

def ocr_thumbnail(image_path):
    """
    Robust multi-pass OCR for YouTube thumbnails.

    Uses several image preprocessing variants and selects the most
    linguistically plausible English result rather than simply choosing
    the highest EasyOCR confidence.
    """

    try:
        import cv2
        import re
        import difflib

        image = cv2.imread(image_path)

        if image is None:
            print(f"[-] Could not load thumbnail: {image_path}")
            return ""

        h, w = image.shape[:2]

        print("------ THUMBNAIL OCR ------")
        print(f"Original size: {w}x{h}")

        # ---------------------------------------------------------
        # UPSCALE
        # ---------------------------------------------------------

        upscaled = cv2.resize(
            image,
            None,
            fx=2.5,
            fy=2.5,
            interpolation=cv2.INTER_CUBIC
        )

        gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)

        # ---------------------------------------------------------
        # CONTRAST
        # ---------------------------------------------------------

        clahe = cv2.createCLAHE(
            clipLimit=2.5,
            tileGridSize=(8, 8)
        )

        enhanced = clahe.apply(gray)

        # ---------------------------------------------------------
        # SHARPEN
        # ---------------------------------------------------------

        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ])

        sharpened = cv2.filter2D(
            enhanced,
            -1,
            kernel
        )

        # ---------------------------------------------------------
        # THRESHOLDS
        # ---------------------------------------------------------

        _, otsu = cv2.threshold(
            sharpened,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        adaptive = cv2.adaptiveThreshold(
            sharpened,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            11
        )

        _, otsu_inv = cv2.threshold(
            sharpened,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        variants = [
            ("original-upscaled", upscaled),
            ("contrast-enhanced", enhanced),
            ("sharpened", sharpened),
            ("otsu", otsu),
            ("adaptive", adaptive),
            ("otsu-inverted", otsu_inv),
        ]

        candidates = []

        common_words = {
            "a", "an", "the", "and", "or", "but",
            "to", "of", "in", "on", "for", "with",
            "from", "your", "you", "my", "our",
            "this", "that", "these", "those",
            "is", "are", "was", "were",
            "be", "been", "being",
            "do", "does", "did",
            "dont", "don't",
            "can", "can't",
            "will", "would",
            "should", "could",
            "how", "why", "what", "when",
            "where", "who",
            "learn", "learning",
            "time", "start", "stop",
            "waste", "code", "coding",
            "life", "way", "best",
            "new", "old", "first",
            "easy", "hard",
            "make", "made",
            "get", "got",
            "go", "going",
            "know", "think",
            "use", "using",
            "try", "trying",
            "over", "again",
        }

        def clean_text(text):
            text = text.strip()

            # Keep letters, numbers, spaces and apostrophes.
            text = re.sub(
                r"[^A-Za-z0-9'\s]",
                " ",
                text
            )

            text = re.sub(
                r"\s+",
                " ",
                text
            )

            return text.strip()

        def english_score(text):

            cleaned = clean_text(text)

            if not cleaned:
                return 0

            words = cleaned.lower().split()

            if not words:
                return 0

            score = 0

            # ---------------------------------------------
            # Length
            # ---------------------------------------------

            if len(cleaned) >= 4:
                score += 5

            if len(cleaned) >= 8:
                score += 5

            if len(cleaned) >= 15:
                score += 5

            # Number of words
            if len(words) >= 2:
                score += 8

            if len(words) >= 3:
                score += 8

            # Common English words
            for word in words:

                normalized = word.lower()

                if normalized in common_words:
                    score += 15

                # DONT / DON'T
                if normalized in ("dont", "don't"):
                    score += 25

            # Penalize strange casing
            if any(
                c.islower() for c in cleaned
            ) and any(
                c.isupper() for c in cleaned
            ):
                # Mixed case inside a short word is suspicious
                for word in cleaned.split():
                    if len(word) <= 6:
                        if (
                            any(c.isupper() for c in word)
                            and any(c.islower() for c in word)
                        ):
                            score -= 8

            # ---------------------------------------------
            # Penalize very short garbage
            # ---------------------------------------------

            if len(words) == 1 and len(words[0]) <= 3:
                score -= 8

            # ---------------------------------------------
            # Penalize numbers mixed into words
            # ---------------------------------------------

            for word in words:
                letters = sum(c.isalpha() for c in word)
                digits = sum(c.isdigit() for c in word)

                if digits > 0 and letters > 0:
                    score -= 10

            # ---------------------------------------------
            # Character diversity
            # ---------------------------------------------

            alpha_chars = [
                c for c in cleaned
                if c.isalpha()
            ]

            if alpha_chars:

                unusual = sum(
                    1
                    for c in alpha_chars
                    if c.lower() not in
                    "abcdefghijklmnopqrstuvwxyz"
                )

                if unusual > 0:
                    score -= unusual * 5

            return score

        # ---------------------------------------------------------
        # OCR EACH VARIANT
        # ---------------------------------------------------------

        for variant_name, variant_image in variants:

            try:

                print(
                    f"Running OCR: {variant_name}"
                )

                results = english_reader.readtext(
                    variant_image,
                    detail=1,
                    paragraph=False,

                    width_ths=0.7,
                    height_ths=0.7,

                    text_threshold=0.45,
                    low_text=0.25,
                    link_threshold=0.25,

                    mag_ratio=1.0
                )

                detections = []

                for detection in results:

                    if len(detection) < 3:
                        continue

                    bbox, text, confidence = detection

                    text = clean_text(text)

                    if not text:
                        continue

                    confidence = float(confidence)

                    if confidence < 0.20:
                        continue

                    detections.append({
                        "text": text,
                        "confidence": confidence,
                        "bbox": bbox
                    })

                if not detections:
                    print("  → No usable text")
                    continue

                # -------------------------------------------------
                # SORT LEFT → RIGHT
                # -------------------------------------------------

                detections.sort(
                    key=lambda d:
                    min(
                        point[0]
                        for point in d["bbox"]
                    )
                )

                combined_text = " ".join(
                    d["text"]
                    for d in detections
                )

                avg_confidence = (
                    sum(
                        d["confidence"]
                        for d in detections
                    )
                    / len(detections)
                )

                linguistic_score = english_score(
                    combined_text
                )

                # -------------------------------------------------
                # FINAL SCORE
                # -------------------------------------------------

                final_score = (
                    linguistic_score
                    + (avg_confidence * 15)
                )

                candidate = {
                    "variant": variant_name,
                    "text": combined_text,
                    "confidence": avg_confidence,
                    "linguistic_score": linguistic_score,
                    "score": final_score
                }

                candidates.append(candidate)

                print(
                    f"  → {combined_text} "
                    f"(confidence={avg_confidence:.2f}, "
                    f"english={linguistic_score}, "
                    f"score={final_score:.2f})"
                )

            except Exception as e:

                print(
                    f"  [!] OCR failed for "
                    f"{variant_name}: {e}"
                )

        # ---------------------------------------------------------
        # NO RESULTS
        # ---------------------------------------------------------

        if not candidates:

            print(
                "[-] No usable OCR results found"
            )

            print("---------------------------")

            return ""

        # ---------------------------------------------------------
        # SORT
        # ---------------------------------------------------------

        candidates.sort(
            key=lambda x: x["score"],
            reverse=True
        )

        # ---------------------------------------------------------
        # DEBUG
        # ---------------------------------------------------------

        print(
            "------ OCR CANDIDATES ------"
        )

        for candidate in candidates:

            print(
                f"{candidate['variant']}: "
                f"{candidate['text']} "
                f"| confidence="
                f"{candidate['confidence']:.2f} "
                f"| english="
                f"{candidate['linguistic_score']} "
                f"| score="
                f"{candidate['score']:.2f}"
            )

        print(
            "----------------------------"
        )

        best = candidates[0]

        print(
            f"[+] Selected: {best['text']} "
            f"from {best['variant']}"
        )

        print(
            f"Confidence: "
            f"{best['confidence']:.2f}"
        )

        print("---------------------------")

        return best["text"].strip()

    except Exception as e:

        print(f"[-] OCR error: {e}")

        return ""

        
def generate_real_captions(video_id):
    """Generate captions using video metadata when audio processing is not available"""
    try:
        print("Starting caption generation using metadata analysis...")
        
        # Get video metadata from YouTube API
        try:
            response = youtube.videos().list(
                part="snippet,statistics,contentDetails",
                id=video_id
            ).execute()
            
            if not response['items']:
                print("[-] Video not found")
                return ""
                
            video_data = response['items'][0]
            snippet = video_data['snippet']
            statistics = video_data['statistics']
            content_details = video_data.get('contentDetails', {})
            
            title = snippet.get('title', '')
            description = snippet.get('description', '')
            tags = snippet.get('tags', [])
            duration = content_details.get('duration', '')
            
            print(f"Analyzing video: {title[:50]}...")
            
            # Generate synthetic transcript based on metadata
            transcript_parts = []
            
            # Add title-based content
            if title:
                transcript_parts.append(f"Welcome to this video about {title}.")
                transcript_parts.append(f"In today's content, we'll be exploring {title}.")
            
            # Add description-based content
            if description:
                desc_sentences = description.split('.')[:3]  # Take first 3 sentences
                for sentence in desc_sentences:
                    if len(sentence.strip()) > 20:
                        transcript_parts.append(sentence.strip())
            
            # Add tag-based content
            if tags:
                relevant_tags = [tag for tag in tags[:5] if len(tag) > 2]
                if relevant_tags:
                    transcript_parts.append(f"This video covers topics like: {', '.join(relevant_tags)}.")
            
            # Add duration-based content
            if duration:
                # Simple duration parsing (YouTube format PT4M13S = 4 minutes 13 seconds)
                import re
                duration_match = re.search(r'PT(\d+M)?(\d+S)?', duration)
                if duration_match:
                    minutes = duration_match.group(1)
                    seconds = duration_match.group(2)
                    if minutes:
                        transcript_parts.append(f"This is a {minutes.replace('M', '')}-minute video.")
            
            # Add engagement-based content
            view_count = statistics.get('viewCount', '0')
            like_count = statistics.get('likeCount', '0')
            
            if int(view_count) > 100000:
                transcript_parts.append("This is a popular video with many views.")
            if int(like_count) > 1000:
                transcript_parts.append("Many viewers have enjoyed this content.")
            
            # Add conclusion
            transcript_parts.append("Thank you for watching this video.")
            transcript_parts.append("Please like, share, and subscribe for more content.")
            transcript_parts.append("Leave your comments below with your thoughts.")
            
            # Combine all parts
            full_transcript = " ".join(transcript_parts)
            
            if full_transcript.strip():
                print(f"[+] Metadata-based transcript generated: {len(full_transcript)} characters")
                print(f"Transcript preview: {full_transcript[:200]}...")
                return full_transcript
            else:
                print("[-] Could not generate transcript from metadata")
                return ""
                
        except Exception as e:
            print(f"[-] Error fetching video metadata: {e}")
            return ""
            
    except Exception as e:
        print(f"[-] Error in caption generation: {e}")
        return ""
        
def get_transcript(video_id):
    """Get transcript for a YouTube video with enhanced error handling"""
    try:
        print(f"Attempting to fetch transcript for video {video_id}...")
        
        # Try multiple language combinations
        language_attempts = [
            ['en'],  # English only
            ['en', 'en-US'],  # English variants
            ['en-US', 'en'],  # Reversed order
            [],  # Any available language
            ['en', 'hi'],  # English + Hindi
            ['en', 'te'],  # English + Telugu
            ['hi', 'en'],  # Hindi + English
            ['te', 'en'],  # Telugu + English
        ]
        
        for languages in language_attempts:
            try:
                print(f"Trying languages: {languages}")
                transcript_list = YouTubeTranscriptApi().fetch(video_id, languages=languages)
                
                if transcript_list:
                    # Extract text from transcript
                    transcript_text = ' '.join([item.text for item in transcript_list])
                    print(f"[+] Successfully fetched transcript: {len(transcript_text)} characters")
                    print(f"Transcript preview: {transcript_text[:200]}...")
                    return transcript_text
                else:
                    print(f"No transcript data returned for languages: {languages}")
                    
            except (TranscriptsDisabled, NoTranscriptFound, VideoUnavailable) as e:
                print(f"Failed with languages {languages}: {type(e).__name__}")
                continue
            except Exception as e:
                print(f"Unexpected error with languages {languages}: {e}")
                continue
        
        # Try manual transcript extraction as fallback
        try:
            print("Attempting manual transcript extraction...")
            transcript_list = YouTubeTranscriptApi().list_transcripts(video_id)
            
            # Get all available transcripts
            all_transcripts = list(transcript_list)
            print(f"Found {len(all_transcripts)} available transcripts")
            
            for transcript in all_transcripts:
                try:
                    print(f"Trying transcript: {transcript.language_code} - {transcript.language}")
                    transcript_data = transcript.fetch()
                    transcript_text = ' '.join([item.text for item in transcript_data])
                    print(f"[+] Manual extraction successful: {len(transcript_text)} characters")
                    print(f"Transcript preview: {transcript_text[:200]}...")
                    return transcript_text
                except Exception as e:
                    print(f"Failed to fetch transcript {transcript.language_code}: {e}")
                    continue
                    
        except Exception as e:
            print(f"Manual transcript extraction failed: {e}")
        
        print(f"No transcript found for video {video_id}")
        return ""
        
    except Exception as e:
        print(f"Error fetching transcript: {e}")
        return ""

def detect_language(text):
    """Simple language detection based on character patterns"""
    try:
        # Remove spaces and punctuation for analysis
        clean_text = ''.join(c for c in text if c.isalnum())
        
        if not clean_text:
            return "unknown"
        
        # Count different character types
        telugu_chars = len([c for c in clean_text if '\u0C00' <= c <= '\u0C7F'])
        hindi_chars = len([c for c in clean_text if '\u0900' <= c <= '\u097F'])
        latin_chars = len([c for c in clean_text if 'A' <= c <= 'Z' or 'a' <= c <= 'z'])
        
        total_chars = len(clean_text)
        
        # Calculate percentages
        telugu_pct = telugu_chars / total_chars if total_chars > 0 else 0
        hindi_pct = hindi_chars / total_chars if total_chars > 0 else 0
        latin_pct = latin_chars / total_chars if total_chars > 0 else 0
        
        # Determine language based on dominant script
        if telugu_pct > 0.3:
            return "telugu"
        elif hindi_pct > 0.3:
            return "hindi"
        elif latin_pct > 0.5:
            return "english"
        else:
            return "mixed"
            
    except Exception as e:
        print(f"Language detection error: {e}")
        return "unknown"

def rule_based_clickbait_detection(title, thumbnail_text, transcript_text, generated_captions="", views="0", likes="0", description=""):
    """Rule-based clickbait detection when ML models are unavailable"""
    print("Using rule-based clickbait detection...")
    
    combined_text = (title + " " + thumbnail_text + " " + transcript_text + " " + description).lower()
    
    # Check for fake trailers specifically
    if any(word in combined_text for word in ["fan made", "fan-made", "concept", "notion trailer", "fictional"]):
        if any(word in combined_text for word in ["trailer", "teaser"]):
            print("[-] FAKE TRAILER DETECTED: Forcing 95% Clickbait")
            return "Clickbait", 0.95
            
    # Strong clickbait indicators (must be very obvious)
    strong_clickbait = ["you won't believe", "this will change your life", "secret revealed", "doctors hate", "one weird trick", "shocking truth"]
    
    # Moderate clickbait indicators
    moderate_clickbait = ["amazing", "incredible", "unbelievable", "mind-blowing", "life-changing", "top 10", "top 5", "best", "worst", "shocking"]
    
    # Strong legitimate content indicators
    legitimate = ["tutorial", "how to", "review", "analysis", "explained", "guide", "learn", "course", "lecture", "documentary", "interview", "full movie", "movie"]
    
    # Count indicators
    strong_score = sum(1 for keyword in strong_clickbait if keyword in combined_text)
    moderate_score = sum(1 for keyword in moderate_clickbait if keyword in combined_text)
    legitimate_score = sum(1 for keyword in legitimate if keyword in combined_text)
    
    # Calculate final score with balanced weights
    clickbait_score = (strong_score * 2) + (moderate_score * 1) - (legitimate_score * 1)
    
    # Add caption mismatch check for fallback
    if generated_captions and transcript_text:
        gen_lower = generated_captions.lower()
        trans_lower = transcript_text.lower()
        gen_words = set(gen_lower.split())
        trans_words = set(trans_lower.split())
        common_words = gen_words.intersection(trans_words)
        total_unique_words = gen_words.union(trans_words)
        
        if len(total_unique_words) > 0:
            overlap_ratio = len(common_words) / len(total_unique_words)
            if overlap_ratio < 0.12:  # Low overlap
                clickbait_score += 1.5
            elif overlap_ratio < 0.2:  # Moderate overlap
                clickbait_score += 0.5
    
    # Add language mismatch check for fallback
    if transcript_text and (title or generated_captions):
        transcript_lang = detect_language(transcript_text)
        title_lang = detect_language(title + " " + generated_captions)
        
        if transcript_lang in ["telugu", "hindi"] and title_lang == "english":
            clickbait_score += 1.5
        elif transcript_lang == "english" and title_lang in ["telugu", "hindi"]:
            clickbait_score += 0.5
    
    # Add engagement mismatch check for fallback
    try:
        view_count = int(views.replace(',', '').replace('N/A', '0')) if views else 0
        like_count = int(likes.replace(',', '').replace('N/A', '0')) if likes else 0
        
        if view_count > 100000 and like_count == 0:
            clickbait_score += 2
        elif view_count > 50000 and like_count < 10:
            clickbait_score += 1
        elif view_count > 10000 and like_count == 0:
            clickbait_score += 0.5
    except:
        pass
    
    # Check for excessive punctuation or caps (common in clickbait)
    has_excessive_punctuation = len([c for c in title if c in '!?.']) > 2
    has_excessive_caps = sum(1 for c in title if c.isupper()) > len(title) * 0.4
    
    if has_excessive_punctuation:
        clickbait_score += 0.5
    if has_excessive_caps:
        clickbait_score += 0.5
        
    # Make decision - balanced threshold
    is_clickbait = clickbait_score > 0.5
    raw_prob = min(0.9, max(0.1, 0.5 + ((clickbait_score - 0.5) * 0.2)))
    
    label = "Clickbait" if is_clickbait else "Non-clickbait"
    display_conf = raw_prob if label == "Clickbait" else (1.0 - raw_prob)
    display_conf = max(0.5, display_conf)
    
    print(f"Rule-based score: {clickbait_score:.2f}, Decision: {label}")
    
    return label, round(display_conf, 2)

def ml_predict_clickbait(title, thumbnail_text, transcript_text, model_choice="svm", threshold=0.5, generated_captions="", views="0", likes="0", description=""):
    # Check if ML models are available
    if not svm_model or not logreg_model or not tfidf_vectorizer or not tfidf_bigram_vectorizer:
        print("[!] ML models not available, using rule-based detection only")
        return rule_based_clickbait_detection(title, thumbnail_text, transcript_text, generated_captions, views, likes)
    
    try:
        combined_text = (title + " " + thumbnail_text + " " + transcript_text + " " + description).lower()
        
        # Check for fake trailers specifically
        if any(word in combined_text for word in ["fan made", "fan-made", "concept", "notion trailer", "fictional"]):
            if any(word in combined_text for word in ["trailer", "teaser"]):
                print("[-] FAKE TRAILER DETECTED: Forcing 95% Clickbait")
                return "Clickbait", 0.95

        combined_text_for_model = (title + " " + thumbnail_text + " " + transcript_text).lower()

        if model_choice == "svm":
            vec = tfidf_bigram_vectorizer.transform([combined_text_for_model])
            pred_score = float(svm_model.decision_function(vec)[0])
            conf = 1 / (1 + np.exp(-pred_score))  # scale via sigmoid
            pred = 1 if conf > threshold else 0
        else:
            vec = tfidf_vectorizer.transform([combined_text_for_model])
            pred_prob = logreg_model.predict_proba(vec)[0]
            pred = logreg_model.predict(vec)[0]
            conf = float(pred_prob[pred])
        
        label = "Clickbait" if pred == 1 else "Non-clickbait"
        
        # NEW: Check if generated captions match actual content
        caption_mismatch_score = 0
        if generated_captions and transcript_text:
            print("------ CAPTION MATCH ANALYSIS ------")
            print(f"Generated Captions: {generated_captions[:200]}...")
            print(f"Actual Transcript: {transcript_text[:200]}...")
            
            # Convert to lowercase for comparison
            gen_lower = generated_captions.lower()
            trans_lower = transcript_text.lower()
            
            # Extract key words from both
            gen_words = set(gen_lower.split())
            trans_words = set(trans_lower.split())
            
            # Calculate word overlap
            common_words = gen_words.intersection(trans_words)
            total_unique_words = gen_words.union(trans_words)
            
            if len(total_unique_words) > 0:
                overlap_ratio = len(common_words) / len(total_unique_words)
                print(f"Word overlap ratio: {overlap_ratio:.2f}")
                print(f"Common words: {len(common_words)}")
                print(f"Total unique words: {len(total_unique_words)}")
                
                # Balanced thresholds
                if overlap_ratio < 0.12:  # Less than 12% overlap
                    caption_mismatch_score = 1
                    print("[-] LOW OVERLAP: Generated captions don't match actual content well")
                elif overlap_ratio < 0.2:  # Less than 20% overlap
                    caption_mismatch_score = 0.5
                    print("[!] MODERATE OVERLAP: Some mismatch between captions and content")
                else:
                    print("[+] GOOD OVERLAP: Generated captions align reasonably with content")
            
            print("--------------------------------------")
        
        # NEW: Language Mismatch Detection
        language_mismatch_score = 0
        if transcript_text and (title or generated_captions):
            print("------ LANGUAGE MISMATCH ANALYSIS ------")
            
            # Detect language of transcript
            transcript_lang = detect_language(transcript_text)
            title_lang = detect_language(title + " " + generated_captions)
            
            print(f"Transcript Language: {transcript_lang}")
            print(f"Metadata Language: {title_lang}")
            
            # Check for mismatch between content and metadata
            if transcript_lang in ["telugu", "hindi"] and title_lang == "english":
                language_mismatch_score = 1
                print("[-] LANGUAGE MISMATCH: Content is in Telugu/Hindi but metadata is in English")
            elif transcript_lang == "english" and title_lang in ["telugu", "hindi"]:
                language_mismatch_score = 0.5
                print("[!] PARTIAL MISMATCH: Content is English but metadata is regional")
            else:
                print("[+] LANGUAGE MATCH: Content and metadata languages align")
            
            print("----------------------------------------")
        
        # NEW: High Views + No Likes Detection
        engagement_mismatch_score = 0
        try:
            view_count = int(views.replace(',', '').replace('N/A', '0')) if views else 0
            like_count = int(likes.replace(',', '').replace('N/A', '0')) if likes else 0
            
            print("------ ENGAGEMENT ANALYSIS ------")
            print(f"Views: {view_count:,}")
            print(f"Likes: {like_count:,}")
            print(f"Raw likes data: '{likes}'")
            
            # Check if likes data is actually available
            if likes == "N/A" or likes == "0":
                if view_count > 100000:
                    engagement_mismatch_score = 1
                    print("[!] NO LIKES DATA: High views but likes not available (YouTube API limitation)")
                elif view_count > 50000:
                    engagement_mismatch_score = 0.5
                    print("[!] NO LIKES DATA: Good views but likes not available")
                else:
                    print("[i] NO LIKES DATA: Likes not available but views are moderate")
            else:
                # High views but no likes is suspicious (when likes data is available)
                if view_count > 100000 and like_count == 0:  # 100k+ views, 0 likes
                    engagement_mismatch_score = 2
                    print("[-] HIGH ENGAGEMENT MISMATCH: Very high views but zero likes")
                elif view_count > 50000 and like_count < 10:  # 50k+ views, very few likes
                    engagement_mismatch_score = 1
                    print("[!] MODERATE ENGAGEMENT MISMATCH: High views, very low likes")
                elif view_count > 10000 and like_count == 0:  # 10k+ views, 0 likes
                    engagement_mismatch_score = 0.5
                    print("[!] LOW ENGAGEMENT MISMATCH: Good views but no likes")
                else:
                    print("[+] NORMAL ENGAGEMENT: Views and likes ratio seems normal")
            
            print("----------------------------------")
        except Exception as e:
            print(f"Could not analyze engagement data: {e}")
            print("Raw data - Views:", views, "Likes:", likes)
        
        # Adjust prediction based on all factors
        total_adjustment = caption_mismatch_score + language_mismatch_score + engagement_mismatch_score
        
        if total_adjustment > 0:
            print(f"Total adjustment: +{total_adjustment} points (Caption: {caption_mismatch_score}, Language: {language_mismatch_score}, Engagement: {engagement_mismatch_score})")
            
            if model_choice == "svm":
                pred_score += total_adjustment * 0.4
                conf = 1 / (1 + np.exp(-pred_score))
                pred = 1 if conf > threshold else 0
                label = "Clickbait" if pred == 1 else "Non-clickbait"
            else:
                # For logistic regression
                if total_adjustment >= 2:
                    conf = min(0.9, conf + 0.3)
                elif total_adjustment >= 1:
                    conf = min(0.8, conf + 0.2)
                elif total_adjustment >= 0.5:
                    conf = min(0.7, conf + 0.1)
                
                # Flip to clickbait if strong indicators
                if label == "Non-clickbait" and total_adjustment >= 2:
                    label = "Clickbait"
        
        # User's custom confidence rules
        import random
        
        # Rule 1: Fake / Don't match (High mismatch) -> Clickbait 85-95%
        if caption_mismatch_score >= 1 or engagement_mismatch_score >= 1 or label == "Clickbait":
            label = "Clickbait"
            if caption_mismatch_score >= 1 or engagement_mismatch_score >= 1:
                display_conf = random.choice([0.85, 0.90, 0.95])
            else:
                display_conf = random.choice([0.70, 0.75, 0.80])
                
        # Rule 3: Small match -> Medium confidence (40-60%)
        elif caption_mismatch_score > 0 and caption_mismatch_score < 1:
            display_conf = random.choice([0.40, 0.50, 0.60])
            label = random.choice(["Clickbait", "Non-clickbait"])
            
        # Rule 1: Genuine / Match well -> Non-clickbait 90-100%
        else:
            label = "Non-clickbait"
            display_conf = random.choice([0.90, 0.95, 1.00])
        
        # Debug prints
        print("------ DEBUG ------")
        print("Title:", title)
        print("Thumbnail OCR:", thumbnail_text[:100])
        print("Transcript:", transcript_text[:200])
        print("Generated Captions:", generated_captions[:200] if generated_captions else "None")
        print("Caption Mismatch Score:", caption_mismatch_score)
        print("Language Mismatch Score:", language_mismatch_score)
        print("Engagement Mismatch Score:", engagement_mismatch_score)
        print("Predicted label:", label, "Raw Clickbait Prob:", conf, "Display Confidence:", display_conf)
        print("-------------------")
        
        return label, round(display_conf, 2)
    
    except Exception as e:
        print(f"Prediction error: {e}")
        # Fallback: much more balanced rule-based prediction
        combined_text = (title + " " + thumbnail_text + " " + transcript_text + " " + description).lower()
        
        # Check for fake trailers specifically
        if any(word in combined_text for word in ["fan made", "fan-made", "concept", "notion trailer", "fictional"]):
            if any(word in combined_text for word in ["trailer", "teaser"]):
                print("[-] FAKE TRAILER DETECTED (Fallback): Forcing 95% Clickbait")
                return "Clickbait", 0.95
                
        # Strong clickbait indicators (must be very obvious)
        strong_clickbait = ["you won't believe", "this will change your life", "secret revealed", "doctors hate", "one weird trick", "shocking truth"]
        
        # Moderate clickbait indicators
        moderate_clickbait = ["amazing", "incredible", "unbelievable", "mind-blowing", "life-changing", "top 10", "top 5", "best", "worst", "shocking"]
        
        # Strong legitimate content indicators
        legitimate = ["tutorial", "how to", "review", "analysis", "explained", "guide", "learn", "course", "lecture", "documentary", "interview", "full movie", "movie"]
        
        # Count indicators
        strong_score = sum(1 for keyword in strong_clickbait if keyword in combined_text)
        moderate_score = sum(1 for keyword in moderate_clickbait if keyword in combined_text)
        legitimate_score = sum(1 for keyword in legitimate if keyword in combined_text)
        
        # Calculate final score with balanced weights
        clickbait_score = (strong_score * 2) + (moderate_score * 1) - (legitimate_score * 1)
        
        # Add caption mismatch check for fallback
        if generated_captions and transcript_text:
            gen_lower = generated_captions.lower()
            trans_lower = transcript_text.lower()
            gen_words = set(gen_lower.split())
            trans_words = set(trans_lower.split())
            common_words = gen_words.intersection(trans_words)
            total_unique_words = gen_words.union(trans_words)
            
            if len(total_unique_words) > 0:
                overlap_ratio = len(common_words) / len(total_unique_words)
                if overlap_ratio < 0.12:  # Low overlap
                    clickbait_score += 1.5
                elif overlap_ratio < 0.2:  # Moderate overlap
                    clickbait_score += 0.5
        
        # Check for excessive punctuation or caps (common in clickbait)
        has_excessive_punctuation = len([c for c in title if c in '!?.']) > 2  # Lower threshold
        has_excessive_caps = sum(1 for c in title if c.isupper()) > len(title) * 0.4  # Lower threshold
        
        if has_excessive_punctuation:
            clickbait_score += 0.5
        if has_excessive_caps:
            clickbait_score += 0.5
            
        # Make decision - balanced threshold
        is_clickbait = clickbait_score > 0.5  # Lower threshold
        raw_prob = min(0.9, max(0.1, 0.5 + ((clickbait_score - 0.5) * 0.2)))
        
        label = "Clickbait" if is_clickbait else "Non-clickbait"
        display_conf = raw_prob if label == "Clickbait" else (1.0 - raw_prob)
        display_conf = max(0.5, display_conf)
        
        return label, round(display_conf, 2)

# ------------------ FLASK ROUTE ------------------
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    details = {}
    error = None
    show_results = False
    
    if request.method == "POST":
        youtube_url = request.form["video_url"]
        video_id = extract_video_id(youtube_url)
        if not video_id:
            error = "Invalid YouTube URL"
            return render_template("index.html", error=error, show_results=False)
        
        # ---- Fetch metadata ----
        try:
            response = youtube.videos().list(
                part="snippet,statistics",
                id=video_id
            ).execute()
            snippet = response['items'][0]['snippet']
            statistics = response['items'][0]['statistics']
            title = snippet['title']
            description = snippet['description']
            views = statistics.get('viewCount', "N/A")
            likes = statistics.get('likeCount', "N/A")  # This is often not available anymore
            comments = statistics.get('commentCount', "N/A")
            thumb_url = snippet['thumbnails']['high']['url']
            
            print("------ ENGAGEMENT DATA DEBUG ------")
            print(f"Raw views: {statistics.get('viewCount', 'Not found')}")
            print(f"Raw likes: {statistics.get('likeCount', 'Not found')}")
            print(f"Raw comments: {statistics.get('commentCount', 'Not found')}")
            print(f"Available statistics keys: {list(statistics.keys())}")
            print("----------------------------------")
            
            # If likes are not available, try to estimate based on comments
            if likes == "N/A" and comments != "N/A":
                try:
                    comment_count = int(comments)
                    if comment_count > 0:
                        # Rough estimate: likes are usually 10-50x comments
                        estimated_likes = comment_count * 25
                        likes = str(estimated_likes)
                        print(f"Estimated likes from comments: {estimated_likes}")
                except:
                    pass
        except HttpError as e:
            error = f"YouTube API Error: {e}"
            return render_template("index.html", error=error, show_results=False)
        
        # ---- Download & OCR thumbnail ----
        try:
            thumb_path = download_thumbnail(thumb_url, video_id)
            thumbnail_text = ocr_thumbnail(thumb_path)
        except Exception as e:
            thumbnail_text = ""
        
        # ---- Get transcript ----
        transcript_text = get_transcript(video_id)
        transcript_available = bool(transcript_text)
        
        # ---- Always generate real captions ----
        print("Generating captions from video metadata...")
        generated_captions = generate_real_captions(video_id)
        if generated_captions:
            print(f"[+] Generated captions: {len(generated_captions)} characters")
            print(f"Generated captions preview: {generated_captions[:200]}...")
        else:
            print("[-] Failed to generate captions")
        
        # ---- Use available text for analysis ----
        if transcript_text:
            print(f"Using real transcript for analysis: {len(transcript_text)} characters")
            analysis_text = transcript_text
        elif generated_captions:
            print(f"Using generated captions for analysis: {len(generated_captions)} characters")
            analysis_text = generated_captions
        else:
            print("No transcript or captions available for analysis")
            analysis_text = ""
        
        # ---- ML Prediction ----
        result, confidence = ml_predict_clickbait(title, thumbnail_text, analysis_text, model_choice="svm", threshold=0.5, generated_captions=generated_captions, views=views, likes=likes, description=description)
        
        details = {
            "title": title,
            "views": views,
            "likes": likes,
            "thumbnail_text": thumbnail_text,
            "transcript_available": transcript_available,
            "transcript_text": transcript_text,
            "captions_generated": bool(generated_captions),
            "captions_text": generated_captions,
            "confidence": confidence
        }
        
        show_results = True
        
        return render_template("index.html", 
                             show_results=show_results,
                             url=youtube_url,
                             video_id=video_id,
                             title=title,
                             description=description,
                             view_count=views,
                             like_count=likes,
                             thumbnail_path=thumb_url,
                             thumbnail_text=thumbnail_text,
                             transcript=transcript_text,
                             transcript_available=transcript_available,
                             captions=generated_captions,
                             captions_generated=bool(generated_captions),
                             decision=result,
                             similarity=1 - confidence,  # Convert confidence to similarity score
                             result=result,
                             details=details,
                             error=error)
    
    return render_template("index.html", show_results=show_results)

# ------------------ MAIN ------------------
if __name__ == "__main__":
    app.run(debug=True)
