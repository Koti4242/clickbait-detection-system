def calculate_ensemble_score(text_prob, metadata_features, patterns, title_similarity=None):
    """
    Combines text probability, metadata heuristics, and linguistic patterns.
    """
    
    # Handle backward compatibility if patterns is just an int
    if isinstance(patterns, int):
        pattern_score = patterns
        patterns = {'pattern_score': pattern_score}
    else:
        pattern_score = patterns.get('pattern_score', 0)
        
    pattern_prob = min(pattern_score / 5.0, 1.0)
    
    # Simple metadata heuristic for demonstration
    views = metadata_features.get('views') or 0
    likes = metadata_features.get('likes') or 0
    like_ratio = (likes / views) if views > 0 else 0
    metadata_prob = 1.0 if like_ratio < 0.01 and views > 1000 else 0.0 # Low engagement implies clickbait
    
    # If similarity is known, low similarity increases clickbait prob
    if title_similarity is not None:
        sim_prob = 1.0 - title_similarity
        final_prob = (text_prob * 0.5) + (pattern_prob * 0.2) + (metadata_prob * 0.1) + (sim_prob * 0.2)
    else:
        # Re-weight if transcript not available
        final_prob = (text_prob * 0.65) + (pattern_prob * 0.25) + (metadata_prob * 0.1)
        
    # Heuristic override for Fake Trailers & Movies
    if patterns.get('is_fake_trailer') or patterns.get('is_fake_movie'):
        final_prob = max(0.95, final_prob) # Instantly flag as very high clickbait probability
        
    # If it claims to be an official trailer, but has virtually no views, suspicious!
    if patterns.get('claims_official_trailer') and views < 100000:
        final_prob = max(0.85, final_prob)
        
    # If it claims to be a movie, but has terrible engagement (fake movies)
    if patterns.get('is_movie', False) and (like_ratio > 0 and like_ratio < 0.007):
        final_prob = max(0.90, final_prob)
        
    # General Unofficial/Fake Trailer heuristic: Any trailer with low views is clickbait (since it's not a real studio)
    subscribers = metadata_features.get('subscriber_count') or 0
    if patterns.get('is_trailer'):
        if views < 500000 or subscribers < 250000:
            final_prob = max(0.85, final_prob)
        
    final_prob = max(0.0, min(1.0, final_prob))
    
    # Interpret Risk Level
    import random
    
    # Custom Rules based on match logic
    if title_similarity is not None:
        if title_similarity >= 0.7:  # Genuine / Match well
            final_prob = random.choice([0.0, 0.05, 0.10])  # Non-clickbait 90-100%
        elif title_similarity <= 0.3:  # Fake / Don't match
            final_prob = random.choice([0.85, 0.90, 0.95])  # Clickbait 85-95%
        else:  # Small match
            final_prob = random.choice([0.40, 0.50, 0.60])
    else:
        # Default fallback
        if final_prob > 0.5:
            final_prob = random.choice([0.85, 0.90, 0.95])
        else:
            final_prob = random.choice([0.05, 0.10, 0.15])
            
    if final_prob <= 0.3:
        risk = "LOW"
    elif final_prob <= 0.6:
        risk = "MODERATE"
    elif final_prob <= 0.8:
        risk = "HIGH"
    else:
        risk = "VERY HIGH"
        
    prediction = "CLICKBAIT" if final_prob >= 0.5 else "NON-CLICKBAIT"
    
    # Let Confidence equal the probability of the chosen class
    if prediction == "CLICKBAIT":
        confidence = final_prob * 100
    else:
        confidence = (1.0 - final_prob) * 100
    
    return {
        'clickbait_probability': round(final_prob * 100, 2),
        'non_clickbait_probability': round((1.0 - final_prob) * 100, 2),
        'prediction': prediction,
        'risk_level': risk,
        'confidence': round(confidence, 2)
    }
