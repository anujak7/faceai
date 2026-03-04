import torch
import time
from .preprocessing import preprocess_image
from .severity import estimate_severity
from .recommendation import get_recommendations
from ..utils.logger import logger

# Label mappings as per our prepare_metadata.py
DISEASE_MAP = {
    0: "Acne", 1: "Eczema/Dermatitis", 2: "Fungal Infection", 
    3: "Hyperpigmentation", 4: "Normal Skin", 5: "Rosacea",
    6: "Normal Skin", 7: "Other" # Adjust mapping based on final training classes
}

# Accurate classes from our training (8 classes)
# 0: Acne, 1: Eczema/Dermatitis, 2: Fungal Infection, 3: Hyperpigmentation, 
# 4: Normal Skin, 5: Rosacea, 6: Melasma(merged), 7: Dark Spots(merged)
FINAL_DISEASES = ["Acne", "Eczema", "Fungal", "Hyperpigmentation", "Normal", "Rosacea", "Melasma", "Spots"]

AGE_GROUPS = ["0-18", "19-25", "26-35", "36-45", "46-60", "60+"]

async def run_inference(image_bytes, model, device):
    start_time = time.time()
    
    # 1. Preprocess
    input_tensor = preprocess_image(image_bytes).to(device)
    
    # 2. Inference
    with torch.no_grad():
        with torch.amp.autocast('cuda' if device.type == 'cuda' else 'cpu'):
            outputs = model(input_tensor)
    
    # 3. Post-process outputs
    # Disease
    dis_probs = torch.softmax(outputs['disease'], dim=1)
    dis_idx = torch.argmax(dis_probs, dim=1).item()
    dis_name = FINAL_DISEASES[dis_idx] if dis_idx < len(FINAL_DISEASES) else "Unknown"
    confidence = dis_probs[0][dis_idx].item()
    
    # Age
    age_idx = torch.argmax(outputs['age'], dim=1).item()
    age_name = AGE_GROUPS[age_idx] if age_idx < len(AGE_GROUPS) else "Unknown"
    
    # Gender (Sigmoid was removed from model for BCEWithLogits, so apply it here)
    gender_prob = torch.sigmoid(outputs['gender']).item()
    gender_name = "Male" if gender_prob > 0.5 else "Female"
    
    # 4. Severity & Recommendations
    severity = estimate_severity(dis_name, confidence)
    recommendations = get_recommendations(dis_name, severity, age_name, gender_name)
    
    inference_time = time.time() - start_time
    
    return {
        "disease": dis_name,
        "confidence": round(confidence, 4),
        "age_group": age_name,
        "gender": gender_name,
        "severity": severity,
        "recommendations": recommendations,
        "inference_time": round(inference_time, 4)
    }
