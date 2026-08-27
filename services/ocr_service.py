import requests
import tempfile
import os
import ssl
import random

# Fix for some mac/windows SSL cert issues when downloading models
ssl._create_default_https_context = ssl._create_unverified_context

# Handle missing easyocr gracefully for local testing without heavy PyTorch deps
try:
    import easyocr
    # Initialize multiple readers for different language combinations
    english_reader = easyocr.Reader(['en'], gpu=False)
    telugu_reader = easyocr.Reader(['te', 'en'], gpu=False)
    hindi_reader = easyocr.Reader(['hi', 'en'], gpu=False)
except ImportError:
    print("Warning: easyocr not installed. OCR will run in mock mode.")
    english_reader = None
    telugu_reader = None
    hindi_reader = None
except Exception as e:
    print(f"Warning: Failed to initialize EasyOCR: {e}")
    english_reader = None
    telugu_reader = None
    hindi_reader = None

def extract_text_from_thumbnail(image_url):
    """
    Downloads a thumbnail image and extracts text using EasyOCR for English, Telugu, and Hindi.
    """
    if not image_url:
        return ""
        
    if english_reader is None:
        return ""
        
    extracted_text = ""
    try:
        # Download the image
        response = requests.get(image_url, timeout=10)
        response.raise_for_status()
        
        # Save temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
            tmp_file.write(response.content)
            tmp_file_path = tmp_file.name
            
        # Run OCR for all languages
        text_results = set()
        
        # Try English
        en_result = english_reader.readtext(tmp_file_path, detail=0)
        for t in en_result:
            text_results.add(t)
            
        # Try Telugu
        te_result = telugu_reader.readtext(tmp_file_path, detail=0)
        for t in te_result:
            text_results.add(t)
            
        # Try Hindi
        hi_result = hindi_reader.readtext(tmp_file_path, detail=0)
        for t in hi_result:
            text_results.add(t)
            
        extracted_text = " ".join(text_results)
        
        # Clean up
        os.remove(tmp_file_path)
        
    except Exception as e:
        print(f"OCR Error for url {image_url}: {e}")
        
    return extracted_text
