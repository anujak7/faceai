import os
import cv2
import numpy as np
from PIL import Image
import hashlib

def calculate_file_hash(filepath):
    """Calculate MD5 hash of a file for duplicate detection."""
    hasher = hashlib.md5()
    try:
        with open(filepath, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
    except Exception:
        return None

def estimate_noise(image):
    """Estimate image noise using standard deviation of pixel values after a high-pass filter."""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    padded = np.pad(gray, 1, mode='edge')
    # A simple Laplacian kernel
    kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]])
    filtered = cv2.filter2D(padded, -1, kernel)[1:-1, 1:-1]
    return np.std(filtered)

def get_image_metrics(filepath):
    """
    Returns a dictionary of image metrics or error state.
    """
    metrics = {
        "file_path": filepath,
        "is_corrupt": False,
        "width": 0,
        "height": 0,
        "aspect_ratio": 0.0,
        "bit_depth": 0,
        "channels": 0,
        "mean_brightness": 0.0,
        "contrast": 0.0,
        "blur_score": 0.0,
        "noise_estimate": 0.0,
        "file_hash": "",
        "error_msg": ""
    }
    
    metrics["file_hash"] = calculate_file_hash(filepath)
    if metrics["file_hash"] is None:
        metrics["is_corrupt"] = True
        metrics["error_msg"] = "Could not read file for hashing."
        return metrics

    try:
        # First use PIL to verify it's a valid image (detects corruption better than cv2 sometimes)
        with Image.open(filepath) as img:
            img.verify()
            
        # Reopen to get basic metadata
        with Image.open(filepath) as img:
            metrics["width"], metrics["height"] = img.size
            if metrics["height"] > 0:
                metrics["aspect_ratio"] = round(metrics["width"] / metrics["height"], 3)
            
            # Identify bit depth and channels via mode
            mode = img.mode
            if mode == 'RGB':
                metrics["channels"] = 3
                metrics["bit_depth"] = 8
            elif mode == 'RGBA':
                metrics["channels"] = 4
                metrics["bit_depth"] = 8
            elif mode == 'L':
                metrics["channels"] = 1
                metrics["bit_depth"] = 8
            elif mode == 'I;16':
                metrics["channels"] = 1
                metrics["bit_depth"] = 16
            else:
                # Fallback for others
                metrics["channels"] = len(img.getbands())
                metrics["bit_depth"] = 8

        # Load with OpenCV for advanced metrics
        cv_img = cv2.imread(filepath)
        if cv_img is None:
            raise ValueError("OpenCV cannot read image.")
            
        # Brightness and contrast
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY) if len(cv_img.shape) == 3 else cv_img
        metrics["mean_brightness"] = round(np.mean(gray), 3)
        metrics["contrast"] = round(np.std(gray), 3)
        
        # Blur score (Laplacian variance)
        metrics["blur_score"] = round(cv2.Laplacian(gray, cv2.CV_64F).var(), 3)
        
        # Noise estimation
        metrics["noise_estimate"] = round(estimate_noise(gray), 3)

    except Exception as e:
        metrics["is_corrupt"] = True
        metrics["error_msg"] = str(e)

    return metrics
