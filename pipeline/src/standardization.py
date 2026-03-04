import cv2
import numpy as np

def standardize_image(image, target_size=(512, 512), gamma=1.2):
    """
    Standardizes a segmented face image before saving.
    - Resizes to uniform size.
    - Applies gamma correction.
    - Histogram normalization for illumination equalization.
    """
    # 1. Resize
    resized = cv2.resize(image, target_size, interpolation=cv2.INTER_CUBIC)
    
    # 2. Histogram Equalization (applied on Y channel of YCrCb to preserve color)
    ycrcb = cv2.cvtColor(resized, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    equalized = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    
    # 3. Gamma Correction
    # Build a lookup table mapping the pixel values [0, 255] to their adjusted gamma values
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255
                      for i in np.arange(0, 256)]).astype("uint8")
    
    final_img = cv2.LUT(equalized, table)
    
    return final_img

def auto_enhance_lighting(image):
    """
    Advanced Contrast Enhancement (CLAHE + Gamma) for salvaging poorly lit medical images.
    Used for 'Poor Lighting' recovery phase.
    """
    # 1. Convert to LAB color space (L for Lightness)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # 2. Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    
    # 3. Merge back
    lab_enhanced = cv2.merge((l_enhanced, a, b))
    enhanced_bgr = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
    
    return enhanced_bgr
