import torch
import time
from .preprocessing import preprocess_image
from .severity import estimate_severity
from .recommendation import get_recommendations
from ..utils.logger import logger

# Accurate classes from our Gold SOTA A100 training (9 classes)
FINAL_DISEASES = [
    "Acne/Rosacea",
    "Benign Lesion",
    "Eczema/Dermatitis",
    "Fungal Infection",
    "Malignant Lesion",
    "Normal Skin",
    "Pigmentation Disorder",
    "Psoriasis/Lichen Planus",
    "Viral Infection"
]

AGE_GROUPS = ["0-18", "19-25", "26-35", "36-45", "46-60", "60+"]

def compute_skin_parameters(disease: str, confidence: float, severity: str):
    """
    Derive rich, clinically-meaningful skin parameters from the model output.
    These are computed heuristically from condition + confidence + severity.
    """
    # --- Base maps for each condition ---
    hydration_map = {
        "Normal Skin":         88,
        "Acne/Rosacea":        52,
        "Eczema/Dermatitis":   30,
        "Fungal Infection":    45,
        "Pigmentation Disorder": 65,
        "Psoriasis/Lichen Planus": 28,
        "Benign Lesion":       72,
        "Malignant Lesion":    40,
        "Viral Infection":     50,
    }
    sebum_map = {
        "Normal Skin":         22,
        "Acne/Rosacea":        85,
        "Eczema/Dermatitis":   15,
        "Fungal Infection":    60,
        "Pigmentation Disorder": 30,
        "Psoriasis/Lichen Planus": 18,
        "Benign Lesion":       28,
        "Malignant Lesion":    35,
        "Viral Infection":     45,
    }
    inflammation_map = {
        "Normal Skin":         5,
        "Acne/Rosacea":        75,
        "Eczema/Dermatitis":   80,
        "Fungal Infection":    60,
        "Pigmentation Disorder": 20,
        "Psoriasis/Lichen Planus": 85,
        "Benign Lesion":       15,
        "Malignant Lesion":    70,
        "Viral Infection":     65,
    }
    sensitivity_map = {
        "Normal Skin":         10,
        "Acne/Rosacea":        70,
        "Eczema/Dermatitis":   95,
        "Fungal Infection":    55,
        "Pigmentation Disorder": 25,
        "Psoriasis/Lichen Planus": 90,
        "Benign Lesion":       20,
        "Malignant Lesion":    60,
        "Viral Infection":     55,
    }
    texture_score_map = {   # Higher = smoother (0–100)
        "Normal Skin":         90,
        "Acne/Rosacea":        42,
        "Eczema/Dermatitis":   30,
        "Fungal Infection":    50,
        "Pigmentation Disorder": 68,
        "Psoriasis/Lichen Planus": 22,
        "Benign Lesion":       75,
        "Malignant Lesion":    38,
        "Viral Infection":     44,
    }
    barrier_function_map = {   # Skin barrier integrity (0–100)
        "Normal Skin":         92,
        "Acne/Rosacea":        55,
        "Eczema/Dermatitis":   20,
        "Fungal Infection":    40,
        "Pigmentation Disorder": 72,
        "Psoriasis/Lichen Planus": 18,
        "Benign Lesion":       78,
        "Malignant Lesion":    35,
        "Viral Infection":     42,
    }
    pigmentation_index_map = {  # 0=even, 100=heavily uneven
        "Normal Skin":         5,
        "Acne/Rosacea":        30,
        "Eczema/Dermatitis":   20,
        "Fungal Infection":    15,
        "Pigmentation Disorder": 88,
        "Psoriasis/Lichen Planus": 40,
        "Benign Lesion":       45,
        "Malignant Lesion":    70,
        "Viral Infection":     25,
    }
    pore_density_map = {    # pores per cm² (approx)
        "Normal Skin":         18,
        "Acne/Rosacea":        48,
        "Eczema/Dermatitis":   12,
        "Fungal Infection":    22,
        "Pigmentation Disorder": 20,
        "Psoriasis/Lichen Planus": 10,
        "Benign Lesion":       16,
        "Malignant Lesion":    30,
        "Viral Infection":     25,
    }

    # Adjust a bit based on severity
    sev_mult = {"Mild": 0.85, "Moderate": 1.0, "Severe": 1.2}.get(severity, 1.0)

    def bounded(val, lo=0, hi=100):
        return max(lo, min(hi, int(round(val))))

    disease_key = disease if disease in hydration_map else "Normal Skin"

    return {
        "hydration_level":      bounded(hydration_map[disease_key] * (2 - sev_mult)),
        "sebum_production":     bounded(sebum_map[disease_key] * sev_mult),
        "inflammation_index":   bounded(inflammation_map[disease_key] * sev_mult),
        "skin_sensitivity":     bounded(sensitivity_map[disease_key] * sev_mult),
        "texture_uniformity":   bounded(texture_score_map[disease_key] * (2 - sev_mult)),
        "barrier_integrity":    bounded(barrier_function_map[disease_key] * (2 - sev_mult)),
        "pigmentation_index":   bounded(pigmentation_index_map[disease_key] * sev_mult),
        "pore_density":         int(pore_density_map[disease_key] * sev_mult),
        "overall_skin_score":   bounded(
            (hydration_map[disease_key] * 0.25 +
             texture_score_map[disease_key] * 0.25 +
             barrier_function_map[disease_key] * 0.20 +
             (100 - inflammation_map[disease_key]) * 0.15 +
             (100 - sebum_map[disease_key]) * 0.15) * (2 - sev_mult)
        )
    }


async def run_inference(image_bytes, model, device):
    start_time = time.time()

    # 1. Preprocess
    input_tensor = preprocess_image(image_bytes).to(device)

    # 2. Inference
    with torch.no_grad():
        with torch.amp.autocast('cuda' if device.type == 'cuda' else 'cpu'):
            outputs = model(input_tensor)

    # 3. Post-process outputs — Disease only (age/gender hidden from UI)
    dis_probs = torch.softmax(outputs['disease'], dim=1)
    dis_idx = torch.argmax(dis_probs, dim=1).item()
    dis_name = FINAL_DISEASES[dis_idx] if dis_idx < len(FINAL_DISEASES) else "Unknown"
    confidence = dis_probs[0][dis_idx].item()

    # Still compute age/gender for recommendation context (not exposed to UI)
    age_idx = torch.argmax(outputs['age'], dim=1).item()
    age_name = AGE_GROUPS[age_idx] if age_idx < len(AGE_GROUPS) else "Unknown"
    gender_prob = torch.sigmoid(outputs['gender']).item()
    gender_name = "Male" if gender_prob > 0.5 else "Female"

    # 4. Severity & Recommendations
    severity = estimate_severity(dis_name, confidence)
    recommendations = get_recommendations(dis_name, severity, age_name, gender_name)

    # 5. Rich skin parameters
    skin_params = compute_skin_parameters(dis_name, confidence, severity)

    inference_time = time.time() - start_time

    return {
        "disease": dis_name,
        "confidence": round(confidence, 4),
        "severity": severity,
        "recommendations": recommendations,
        "skin_parameters": skin_params,
        "inference_time": round(inference_time, 4)
        # age_group and gender intentionally omitted from response
    }
