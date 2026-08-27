def generate_explanation(analysis_results):
    """
    Generates a list of reasons/explanations based on the analysis component scores.
    """
    reasons = []
    
    # NLP Patterns
    patterns = analysis_results.get('patterns', {})
    if patterns.get('has_curiosity_gap'):
        reasons.append({
            'text': 'Curiosity-gap phrasing detected in title/thumbnail',
            'type': 'warning'
        })
    if patterns.get('has_sensational_wording'):
        reasons.append({
            'text': 'Sensational wording detected',
            'type': 'warning'
        })
    if patterns.get('has_emotional_language'):
        reasons.append({
            'text': 'High emotional language score',
            'type': 'warning'
        })
    if patterns.get('excessive_capitalization'):
        reasons.append({
            'text': 'Excessive use of capitalization',
            'type': 'warning'
        })
    if patterns.get('is_fake_trailer'):
        reasons.append({
            'text': 'Heuristic Match: Flagged as a likely Fake or Concept Trailer',
            'type': 'danger'
        })
    elif patterns.get('claims_official_trailer'):
        reasons.append({
            'text': 'Claims to be an official trailer (further engagement metrics checked)',
            'type': 'warning'
        })
    elif patterns.get('is_trailer'):
        reasons.append({
            'text': 'Trailer detected: Factoring in channel engagement & views to verify authenticity',
            'type': 'warning'
        })
    
    # Transcript
    similarity = analysis_results.get('title_similarity')
    if similarity is not None and similarity < 0.2:
        reasons.append({
            'text': f'Low title-transcript semantic similarity ({int(similarity*100)}%)',
            'type': 'danger'
        })
    elif similarity is not None and similarity > 0.6:
        reasons.append({
            'text': f'High title-transcript similarity indicates content alignment',
            'type': 'success'
        })
        
    # Metadata
    metadata = analysis_results.get('metadata', {})
    views = metadata.get('views', 0)
    likes = metadata.get('likes', 0)
    if views > 1000 and (likes / views) < 0.01:
        reasons.append({
            'text': 'Low engagement ratio for view count',
            'type': 'warning'
        })
        
    # Text Model Score
    text_prob = analysis_results.get('text_prob', 0)
    if text_prob > 0.7:
        reasons.append({
            'text': 'Baseline ML model flagged the text features strongly',
            'type': 'danger'
        })
        
    # Fallback
    if not reasons:
        reasons.append({
            'text': 'No strong clickbait indicators detected.',
            'type': 'success'
        })
        
    return reasons
