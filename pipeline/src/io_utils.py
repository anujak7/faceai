import os
from pathlib import Path
import shutil

def setup_output_directories(base_dir):
    """
    Creates the required output directories inside the given base directory.
    If they don't exist, they are created.
    """
    base_path = Path(base_dir)
    roi_dir = base_path / "SEGMENTED_DATA_ROI"
    reports_dir = base_path / "REPORTS"

    roi_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    return roi_dir, reports_dir

def get_all_image_paths(input_dir):
    """
    Recursively scans and returns all image file paths (jpg, jpeg, png, bmp) in the given directory.
    """
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_paths = []
    
    input_path = Path(input_dir)
    for p in input_path.rglob("*"):
        if p.is_file() and p.suffix.lower() in valid_extensions:
            image_paths.append(str(p))
            
    return image_paths

def extract_class_name(image_path, input_dir):
    """
    Extracts the class name based on the folder containing the image.
    If it's right inside the input_dir, returns 'unknown'.
    """
    path = Path(image_path)
    parent_dir = path.parent
    input_path = Path(input_dir)
    
    if parent_dir == input_path:
        return "unknown"
    return parent_dir.name

def ensure_class_dir_exists(base_dir, class_name):
    class_dir = Path(base_dir) / class_name
    class_dir.mkdir(parents=True, exist_ok=True)
    return str(class_dir)
