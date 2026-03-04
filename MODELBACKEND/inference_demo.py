import os
import cv2
import numpy as np
from inference_pipeline import InferencePipeline

def run_demo():
    # Setup path
    model_path = "saved_models/best_multitask_model.pth"
    if not os.path.exists(model_path):
        print("Model weight file not found. Ensuring one is created...")
        # (This is just for demonstration if training hasn't finished)
        return

    # Initialize System
    system = InferencePipeline(model_path)
    
    # Select a sample image from the dataset
    input_dir = r"c:\Users\USER\Desktop\DATAfoSEG\SEGMENTED_DATA_ROI"
    # Find the first image
    sample_img = None
    for root, dirs, files in os.walk(input_dir):
        for f in files:
            if f.endswith(".jpg"):
                sample_img = os.path.join(root, f)
                break
        if sample_img: break
        
    if sample_img:
        print(f"--- Running Inference on {os.path.basename(sample_img)} ---")
        results = system.analyze(sample_img)
        
        print("\n[AI DIAGNOSTIC RESULTS]")
        print(f"Predicted Disease: {results['disease']}")
        print(f"Severity Level:    {results['severity_level']} ({results['severity_score']}% coverage)")
        print(f"Demographics:      {results['gender']}, Age {results['age_range']}")
        
        print("\n[PERSONALIZED PRODUCT RECOMMENDATIONS]")
        for item in results['recommendations']:
            print(f"- {item}")
    else:
        print("No sample image found in SEGMENTED_DATA_ROI.")

if __name__ == "__main__":
    run_demo()
