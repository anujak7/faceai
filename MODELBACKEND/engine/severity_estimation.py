import cv2
import numpy as np

def estimate_severity(image_bgr):
    """
    Simulates disease mask coverage by analysing color channels (Red for Acne/Rosacea, Brown for Hyperpigmentation).
    Calculates Severity Score = (Disease Pixels / Face Pixels)
    """
    # 1. Total pixels
    h, w = image_bgr.shape[:2]
    total_pixels = h * w
    
    # 2. Convert to HSV for color detection
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    
    # Red/Inflammation Mask (Acne/Rosacea)
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 50, 50])
    upper_red2 = np.array([180, 255, 255])
    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_red = mask_red1 + mask_red2
    
    # Brown/Dark Spots Mask
    lower_brown = np.array([10, 50, 20])
    upper_brown = np.array([30, 255, 150])
    mask_brown = cv2.inRange(hsv, lower_brown, upper_brown)
    
    # Disease mask simulation (Combine for estimation)
    disease_mask = cv2.bitwise_or(mask_red, mask_brown)
    
    # Area calculation
    disease_pixels = cv2.countNonZero(disease_mask)
    score_pct = (disease_pixels / total_pixels) * 100
    
    # Severity Logic
    if score_pct < 10:
        severity = "Mild"
    elif score_pct < 25:
        severity = "Moderate"
    else:
        severity = "Severe"
        
    return {
        "score_pct": round(score_pct, 2),
        "severity": severity,
        "mask": disease_mask
    }

if __name__ == "__main__":
    # Test
    dummy_img = np.zeros((512, 512, 3), dtype=np.uint8)
    dummy_img[100:200, 100:200, 2] = 255 # Some red
    res = estimate_severity(dummy_img)
    print(res)
