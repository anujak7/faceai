def estimate_severity(disease_class: str, confidence: float):
    # For production, we use a combination of confidence and heuristic
    # If confidence is > 0.9, we might consider it 'Severe' in terms of manifestation,
    # but strictly speaking, severity depends on area.
    # Here we simulate based on confidence and class.
    
    if confidence > 0.85:
        return "Severe"
    elif confidence > 0.60:
        return "Moderate"
    else:
        return "Mild"

def get_severity_score(logits):
    # Optional: logic to calculate based on softmax distribution
    pass
