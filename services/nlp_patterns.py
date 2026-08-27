import re
import string

# Common clickbait keywords and phrases
CURIOSITY_PHRASES = [
    "you won't believe", "what happened next", "will blow your mind", 
    "the truth about", "why you should", "what they don't want you to know",
    "are doing it wrong", "this simple trick", "the secret to",
    "wait till the end", "nobody knew", "unbelievable"
]

SENSATIONAL_WORDS = [
    "shocking", "amazing", "secret", "revealed", "exposed", "insane", 
    "mind-blowing", "unreal", "banned", "illegal", "leaked", "warning",
    "genius", "terrifying", "miracle", "epic", "viral"
]

EMOTIONAL_WORDS = [
    "heartbreaking", "devastating", "hilarious", "scary", "sad",
    "destroy", "fail", "crying", "angry", "furious"
]

def analyze_text_patterns(text, description=""):
    """
    Analyzes text (title + OCR) and description for clickbait patterns.
    Returns a dictionary of boolean flags and counts.
    """
    if not text:
        return _empty_pattern_result()
        
    text_lower = text.lower()
    desc_lower = description.lower() if description else ""
    
    # 1. Capitalization (Percentage of uppercase letters)
    letters = [c for c in text if c.isalpha()]
    upper_letters = [c for c in letters if c.isupper()]
    cap_ratio = len(upper_letters) / len(letters) if letters else 0
    excessive_caps = cap_ratio > 0.4  # More than 40% uppercase is suspicious
    
    # 2. Punctuation
    exclamation_count = text.count('!')
    question_count = text.count('?')
    excessive_punctuation = (exclamation_count > 1) or (question_count > 1) or ("?!" in text)
    
    # 3. Curiosity Gap
    has_curiosity_gap = any(phrase in text_lower for phrase in CURIOSITY_PHRASES)
    
    # 4. Sensational wording
    sensational_count = sum(1 for word in SENSATIONAL_WORDS if word in text_lower.split())
    has_sensational_wording = sensational_count > 0
    
    # 5. Emotional Language
    emotional_count = sum(1 for word in EMOTIONAL_WORDS if word in text_lower.split())
    has_emotional_language = emotional_count > 0
    
    # 6. Starts with a number (Listicles)
    starts_with_number = bool(re.match(r'^\d+', text_lower.strip()))
    
    # 7. Fake Trailer / Concept Check
    is_trailer = "trailer" in text_lower or "teaser" in text_lower or "first look" in text_lower
    has_concept_keywords = "concept" in text_lower or "concept" in desc_lower or "fan made" in text_lower or "fan made" in desc_lower or "fan-made" in text_lower or "fan-made" in desc_lower
    
    fake_trailer_flag = is_trailer and has_concept_keywords
    
    # 8. Fake Movie Check (Claims to be a movie but has a future year)
    is_movie = "movie" in text_lower or "film" in text_lower
    import datetime
    current_year = datetime.datetime.now().year
    # Check for any year between current_year and current_year+10
    has_future_year = any(str(year) in text_lower for year in range(current_year, current_year + 10))
    
    is_fake_movie = is_movie and has_future_year
    
    pattern_score = sum([excessive_caps, excessive_punctuation, has_curiosity_gap, 
                         has_sensational_wording, has_emotional_language])
                         
    # Heavily penalize fake trailers in the pattern score
    if fake_trailer_flag:
        pattern_score += 5
        
    # If it claims to be an official trailer but has no concept keywords, it might still be fake if the channel is small.
    # We will pass a flag out so the ensemble can check metadata.
    claims_official_trailer = "official trailer" in text_lower
    
    return {
        'excessive_capitalization': excessive_caps,
        'cap_ratio': cap_ratio,
        'excessive_punctuation': excessive_punctuation,
        'exclamation_count': exclamation_count,
        'has_curiosity_gap': has_curiosity_gap,
        'has_sensational_wording': has_sensational_wording,
        'has_emotional_language': has_emotional_language,
        'starts_with_number': starts_with_number,
        'is_trailer': is_trailer,
        'is_fake_trailer': fake_trailer_flag,
        'is_movie': is_movie,
        'is_fake_movie': is_fake_movie,
        'claims_official_trailer': claims_official_trailer,
        'pattern_score': pattern_score
    }

def _empty_pattern_result():
    return {
        'excessive_capitalization': False,
        'cap_ratio': 0.0,
        'excessive_punctuation': False,
        'exclamation_count': 0,
        'has_curiosity_gap': False,
        'has_sensational_wording': False,
        'has_emotional_language': False,
        'starts_with_number': False,
        'is_trailer': False,
        'is_fake_trailer': False,
        'is_movie': False,
        'is_fake_movie': False,
        'claims_official_trailer': False,
        'pattern_score': 0
    }
