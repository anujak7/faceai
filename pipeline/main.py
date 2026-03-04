import os
import cv2
import time
import numpy as np
import argparse
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# Local modules
from src.audit import get_image_metrics
from src.io_utils import setup_output_directories, get_all_image_paths, extract_class_name, ensure_class_dir_exists
from src.face_detection import FaceDetector
from src.reporting import generate_audit_report, generate_roi_report, update_processing_log
from src.standardization import auto_enhance_lighting

# Quality Thresholds (Adjustable based on dataset needs)
MIN_RESOLUTION = (100, 100)
TARGET_RESOLUTION = (512, 512)
MIN_BLUR_SCORE = 30.0 # Images with Laplacian variance below this are considered too blurry
MIN_BRIGHTNESS = 40.0 # Images with mean brightness below this are too dark
MAX_BRIGHTNESS = 240.0 # Images with mean brightness above this are overexposed

def validate_image_quality(metrics):
    """Checks if an image passes the strict quality criteria."""
    if metrics.get("is_corrupt", False):
        return False, "Corrupt file"
    
    # Check Resolution
    if metrics["width"] < MIN_RESOLUTION[0] or metrics["height"] < MIN_RESOLUTION[1]:
        return False, "Low resolution"
        
    # Check Blur
    if metrics["blur_score"] < MIN_BLUR_SCORE:
        return False, "Blur"
        
    # Check Lighting
    if metrics["mean_brightness"] < MIN_BRIGHTNESS or metrics["mean_brightness"] > MAX_BRIGHTNESS:
        return False, "Poor lighting"
        
    return True, "Valid"


def main():
    parser = argparse.ArgumentParser(description="Automated Face ROI Extraction Pipeline")
    parser.add_argument("--input_dir", type=str, required=True, help="Path to RAW_UNSEGMENT_DATA folder")
    parser.add_argument("--limit", type=int, default=None, help="Process only first N images (for testing)")
    args = parser.parse_args()

    # 1. Setup Folders
    base_dir = Path(args.input_dir).parent
    roi_dir, reports_dir = setup_output_directories(base_dir)

    print(f"Scanning {args.input_dir} for images...")
    all_image_paths = get_all_image_paths(args.input_dir)
    print(f"Found {len(all_image_paths)} image files.")

    if args.limit:
        all_image_paths = all_image_paths[:args.limit]
        print(f"Limiting processing to {args.limit} files.")

    if not all_image_paths:
        print("No images found. Exiting.")
        return

    # 2. Parallel Data Audit and First-pass Quality Validation
    print("Starting Data Audit Phase (Calculating Blur, Brightness, Resolution)...")
    audit_results = []
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as executor:
        future_to_path = {executor.submit(get_image_metrics, p): p for p in all_image_paths}
        for future in tqdm(as_completed(future_to_path), total=len(all_image_paths), desc="Auditing"):
            p = future_to_path[future]
            try:
                metrics = future.result()
                metrics["original_class"] = extract_class_name(p, args.input_dir)
                audit_results.append(metrics)
            except Exception as e:
                print(f"Internal Error auditing {p}: {e}")

    generate_audit_report(audit_results, reports_dir)
    
    # Optional: Dedup Logic (keeping just the first of a hash)
    seen_hashes = set()
    unique_audit_results = []
    for r in audit_results:
        h = r["file_hash"]
        if h and h not in seen_hashes:
            seen_hashes.add(h)
            unique_audit_results.append(r)
        elif not h: # Corrupt
             unique_audit_results.append(r)

    # 3. Process Validation & ROI Extraction
    print("Initializing AI Detector...")
    detector = FaceDetector(min_resolution=MIN_RESOLUTION)

    process_results = []
    start_time = time.time()

    print("Starting Face ROI Extraction Phase...")
    # Iterate through unique images
    for metrics in tqdm(unique_audit_results, desc="Extracting Faces"):
        file_path = metrics["file_path"]
        file_name = Path(file_path).stem
        class_name = metrics["original_class"]
        
        result = {
            "file_path": file_path,
            "original_class": class_name,
            "success": False,
            "reject_reason": "",
            "processing_time": 0.0
        }
        
        t0 = time.time()
        
        # Step A: Validate Image Quality (Blur, Brightness, Res)
        is_valid, reject_reason = validate_image_quality(metrics)
        
        is_enhanced = False
        img_to_process = None

        if not is_valid:
            # SALVAGE PHASE: If rejected for poor lighting, try to enhance
            if reject_reason == "Poor lighting":
                img = cv2.imread(file_path)
                if img is not None:
                    enhanced_img = auto_enhance_lighting(img)
                    # Re-verify brightness on enhanced image
                    new_brightness = np.mean(cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2GRAY))
                    if MIN_BRIGHTNESS <= new_brightness <= MAX_BRIGHTNESS:
                        is_valid = True
                        is_enhanced = True
                        img_to_process = enhanced_img
            
            if not is_valid:
                result["reject_reason"] = reject_reason
                result["processing_time"] = time.time() - t0
                process_results.append(result)
                continue
            
        result["is_enhanced"] = is_enhanced
            
        # Step B: Detection & ROI Cropping
        """
        Face detector rejects internally if:
        - 0 faces ("No face detected")
        - >1 faces ("Multiple faces detected")
        - cropped size too low ("Cropped Face ROI resolution too low")
        """
        if img_to_process is not None:
             success, face_crop, det_stats = detector.process_image(img_to_process)
        else:
             success, face_crop, det_stats = detector.process(file_path)
        if not success:
            # Map detector raw errors to report requirements
            reason = face_crop
            if "No face" in reason:
                result["reject_reason"] = "No face"
            elif "Multiple faces" in reason:
                 result["reject_reason"] = "Multiple faces"
            elif "resolution" in reason:
                 result["reject_reason"] = "Low resolution"
            else:
                 result["reject_reason"] = reason
                 
            result["processing_time"] = time.time() - t0
            process_results.append(result)
            continue
            
        try:
            # Step C: Resize to target resolution (Constant Aspect Ratio is handled by resize,
            # but standardizing purely to 512x512 might stretch. Let's use standard resize for now 
            # as medical segmentation pipelines commonly use fixed sizes like 512x512)
            face_crop_std = cv2.resize(face_crop, TARGET_RESOLUTION, interpolation=cv2.INTER_CUBIC)

            # Step D: Save output ROI
            out_roi_dir = ensure_class_dir_exists(roi_dir, class_name)
            out_img_path = Path(out_roi_dir) / f"{file_name}_roi.jpg"
            
            cv2.imwrite(str(out_img_path), face_crop_std)
            
            result["success"] = True
            result["saved_image"] = str(out_img_path)
            
        except Exception as e:
            result["reject_reason"] = f"Processing Exception: {str(e)}"
            
        result["processing_time"] = time.time() - t0
        process_results.append(result)
        
        # Update log incrementally
        if len(process_results) % 100 == 0:
            update_processing_log(result, reports_dir)

    print("Generating Final ROI Reports...")
    generate_roi_report(process_results, unique_audit_results, start_time, reports_dir)
    print("ROI Extraction Pipeline Execution Completed Successfully.")

if __name__ == "__main__":
    main()
