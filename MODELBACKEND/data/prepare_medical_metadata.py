import os
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import sys

# Add parent dir to path to import class_config
sys.path.append(str(Path(__file__).parent.parent))
from data.class_config import CLASS_GROUPS, CLASS_TO_ID

BASE_DIR = Path(r"C:\Users\USER\Desktop\DATAfoSEG\FORALLDATA\SEGMENTED_DATA_ROI")

def prepare():
    records = []
    
    # 1. Collect all images recursively
    print("Indexing images...")
    all_folders = [f for f in os.listdir(BASE_DIR) if os.path.isdir(BASE_DIR / f)]
    
    for folder_name in tqdm(all_folders):
        # Determine which group this folder belongs to
        target_group = None
        for group, folders in CLASS_GROUPS.items():
            if folder_name in folders:
                target_group = group
                break
        
        if target_group is None:
            continue # Skip folders not in our medical schema for precision
            
        target_id = CLASS_TO_ID[target_group]
        folder_path = BASE_DIR / folder_name
        
        # Get all images in this folder (non-recursive for now as requested, 
        # but can be changed if needed)
        images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        for img_name in images:
            img_path = folder_path / img_name
            records.append({
                "file_path": str(img_path),
                "disease_class": target_group,
                "class_id": target_id,
                # Mock age/gender if not present in metadata (for multi-task training)
                "age_group": 0, 
                "gender": 0.5 
            })
            
    df = pd.DataFrame(records)
    
    if df.empty:
        print("Error: No images found. Check data directory.")
        return

    print("\n--- Raw Distribution ---")
    print(df['disease_class'].value_counts())
    
    # 2. Data Balancing (Undersampling NORMAL_SKIN)
    # Target: max 2000 images per class to keep it representative but not skewed
    balanced_dfs = []
    for cls in df['disease_class'].unique():
        cls_df = df[df['disease_class'] == cls]
        if len(cls_df) > 3000:
            cls_df = cls_df.sample(n=3000, random_state=42)
        balanced_dfs.append(cls_df)
    
    balanced_df = pd.concat(balanced_dfs).reset_index(drop=True)
    
    print("\n--- Balanced Distribution ---")
    print(balanced_df['disease_class'].value_counts())
    
    # 3. Save
    output_path = Path(__file__).parent / "metadata_medical_v2.csv"
    balanced_df.to_csv(output_path, index=False)
    print(f"\nMedical Metadata ready: {output_path}")

if __name__ == "__main__":
    prepare()
