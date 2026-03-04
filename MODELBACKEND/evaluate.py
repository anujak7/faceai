import torch
import json
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

# Local imports
from models.multitask_model import MultiTaskFaceModel
from data.dataset import MultiTaskDataset

def evaluate_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Setup Model
    model = MultiTaskFaceModel(num_diseases=8, num_age_groups=6, pretrained=False)
    checkpoint = torch.load("saved_models/SOTA_multitask_face_A100.pth", map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # 2. Setup Data (Test Split)
    metadata_path = "data/metadata_remote.csv"
    df = pd.read_csv(metadata_path)
    
    # Same split as training
    from sklearn.model_selection import train_test_split
    counts = df['disease_class'].value_counts()
    valid_classes = counts[counts > 5].index
    filtered_df = df[df['disease_class'].isin(valid_classes)]
    _, temp_df = train_test_split(filtered_df, test_size=0.3, stratify=filtered_df['disease_class'], random_state=42)
    _, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['disease_class'], random_state=42)
    
    test_transform = A.Compose([
        A.Resize(512, 512),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    
    test_ds = MultiTaskDataset(metadata_path, transform=test_transform)
    test_ds.data = test_df.reset_index(drop=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=8)
    
    # 3. Inference
    all_preds_dis = []
    all_targets_dis = []
    all_preds_age = []
    all_targets_age = []
    
    print("Evaluating on Test Set...")
    with torch.no_grad():
        for batch in tqdm(test_loader):
            imgs = batch['image'].to(device)
            target_dis = batch['disease'].numpy()
            target_age = batch['age'].numpy()
            
            outputs = model(imgs)
            
            preds_dis = torch.argmax(outputs['disease'], dim=1).cpu().numpy()
            preds_age = torch.argmax(outputs['age'], dim=1).cpu().numpy()
            
            all_preds_dis.extend(preds_dis)
            all_targets_dis.extend(target_dis)
            all_preds_age.extend(preds_age)
            all_targets_age.extend(target_age)
            
    # 4. Calculate Final Metrics
    metrics = {
        "disease_accuracy": accuracy_score(all_targets_dis, all_preds_dis),
        "disease_f1": f1_score(all_targets_dis, all_preds_dis, average='weighted'),
        "age_accuracy": accuracy_score(all_targets_age, all_preds_age),
    }
    
    # Classification Report
    from sklearn.metrics import classification_report
    report = classification_report(all_targets_dis, all_preds_dis, output_dict=True)
    metrics["detailed_report"] = report
    
    with open("reports/final_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
        
    print("\n--- FINAL SOTA PERFORMANCE ---")
    print(f"Disease Accuracy: {metrics['disease_accuracy']:.4f}")
    print(f"Age Accuracy:     {metrics['age_accuracy']:.4f}")
    print("Metrics saved to reports/final_metrics.json")

if __name__ == "__main__":
    evaluate_model()
