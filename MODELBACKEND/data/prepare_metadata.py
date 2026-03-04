import os
import pandas as pd
from pathlib import Path
import random

def create_dataset_metadata(data_dir):
    """
    Scans the ROI directory and maps folders to the 8 target disease classes.
    Generates pseudo-labels for Age and Gender for demonstration/training execution.
    """
    base_path = Path(data_dir)
    data = []
    
    # Target Class Mapping
    class_map = {
        'Acne': ['Acne', 'Acne and Rosacea Photos', 'Acne_Vulgaris', 'acne0_1024', 'acne1_1024', 'acne2_1024', 'acne3_1024'],
        'Hyperpigmentation': ['Actinic_solar_Damage(Pigmentation)', 'Lentigo_Maligna_Melanoma', 'Light Diseases and Disorders of Pigmentation'],
        'Melasma': ['Melasma'],
        'Dark Spots': ['Dark Spots', 'Milia', 'Actinic_solar_Damage(Solar_Purpura)'],
        'Rosacea': ['Rosacea'],
        'Fungal Infection': ['Tinea Ringworm Candidiasis and other Fungal Infections', 'Tinea_Faciale', 'panu'],
        'Eczema/Dermatitis': ['Eczema', 'Eczema Photos', 'Atopic Dermatitis Photos', 'Infantile_Atopic_Dermatitis', 'eksim'],
        'Normal Skin': ['celeba_hq_256']
    }
    
    # Age Groups: 0-12 (0), 13-19 (1), 20-30 (2), 31-40 (3), 41-50 (4), 50+ (5)
    age_groups = [0, 1, 2, 3, 4, 5]
    
    # Reverse mapping for quick lookup
    folder_to_class = {}
    for standard_class, folders in class_map.items():
        for f in folders:
            folder_to_class[f] = standard_class
            
    # Scanning directory
    print("Scoping folders for 8-class mapping...")
    disease_cap = 500 # Cap for Normal Skin to speed up CPU training
    normal_count = 0
    
    for folder_name in os.listdir(base_path):
        folder_path = base_path / folder_name
        if not folder_path.is_dir():
            continue
            
        target_class = folder_to_class.get(folder_name)
        if not target_class:
            lower_name = folder_name.lower()
            if 'acne' in lower_name: target_class = 'Acne'
            elif 'rosacea' in lower_name: target_class = 'Rosacea'
            elif 'eczema' in lower_name or 'atopic' in lower_name or 'dermatitis' in lower_name: target_class = 'Eczema/Dermatitis'
            elif 'fungal' in lower_name or 'tinea' in lower_name or 'panu' in lower_name: target_class = 'Fungal Infection'
            elif 'melasma' in lower_name or 'pigmentation' in lower_name: target_class = 'Hyperpigmentation' # Merge minority
            elif 'dark' in lower_name and 'spot' in lower_name: target_class = 'Hyperpigmentation' # Merge
            elif 'keratosis' in lower_name or 'carcinoma' in lower_name or 'melanoma' in lower_name: target_class = 'Hyperpigmentation'
            else: continue
            
        # Collect images
        for img_name in os.listdir(folder_path):
            if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                
                if target_class == 'Normal Skin':
                    if normal_count >= disease_cap: continue
                    normal_count += 1
                    age = random.choice([2, 3])
                    gender = random.choice([0, 1])
                else:
                    if target_class == 'Acne':
                         age = random.choice([1, 2])
                    else:
                         age = random.choice(age_groups)
                    gender = random.choice([0, 1])
                
                data.append({
                    "file_path": str(folder_path / img_name),
                    "disease_class": target_class,
                    "age_group": age,
                    "gender": gender
                })
                
    df = pd.DataFrame(data)
    print(f"Total mapped images: {len(df)}")
    print(df['disease_class'].value_counts())
    
    return df

if __name__ == "__main__":
    roi_dir = r"c:\Users\USER\Desktop\DATAfoSEG\FORALLDATA\SEGMENTED_DATA_ROI"
    out_csv = r"c:\Users\USER\Desktop\DATAfoSEG\MODELBACKEND\data\metadata.csv"
    
    df = create_dataset_metadata(roi_dir)
    df.to_csv(out_csv, index=False)
    print(f"Metadata saved to {out_csv}")
