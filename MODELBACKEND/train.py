import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from tqdm import tqdm
import json
from pathlib import Path
from torch.cuda.amp import GradScaler, autocast

# Local imports
from models.multitask_model import MultiTaskFaceModel
from data.dataset import MultiTaskDataset

def train_model():
    # 1. Setup Device & Seeds
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)
    # Important for A100 performance
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    
    # 2. Load Metadata
    # Priority paths for master 50k dataset
    metadata_path = r"data/metadata_master_53k.csv"
    if not os.path.exists(metadata_path):
        metadata_path = r"C:\Users\USER\Desktop\DATAfoSEG\MODELBACKEND\data\metadata_master_53k.csv"
        
    df = pd.read_csv(metadata_path)
    
    # 3. Stratified Split (70-15-15) - Corrected for master dataset
    num_classes = df['disease_class'].nunique()
    print(f"Total Unique Classes in Metadata: {num_classes}")
    
    counts = df['disease_class'].value_counts()
    valid_classes = counts[counts >= 2].index
    filtered_df = df[df['disease_class'].isin(valid_classes)]
    
    train_df, temp_df = train_test_split(filtered_df, test_size=0.3, stratify=filtered_df['disease_class'], random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df['disease_class'], random_state=42)
    
    # 4. Data Augmentation (Heavy for Medical Data)
    train_transform = A.Compose([
        A.Resize(512, 512),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=30, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
        A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05, p=0.2),
        A.GaussNoise(p=0.2),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    
    val_transform = A.Compose([
        A.Resize(512, 512),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    
    # 5. Datasets & Loaders
    # Using the master path for stable label-id mapping across instances
    train_ds = MultiTaskDataset(metadata_path, transform=train_transform)
    train_ds.data = train_df.reset_index(drop=True)
    val_ds = MultiTaskDataset(metadata_path, transform=val_transform)
    val_ds.data = val_df.reset_index(drop=True)
    
    # Weighted Sampling for Imbalance
    class_counts = train_df['disease_class'].value_counts().to_dict()
    weights = [1.0 / class_counts[c] for c in train_df['disease_class']]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_df), replacement=True)
    
    # Optimized for A100: High batch size and multi-process loading
    train_loader = DataLoader(train_ds, batch_size=64, sampler=sampler, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=8, pin_memory=True)
    
    # 6. Initialize Model
    model = MultiTaskFaceModel(num_diseases=num_classes, num_age_groups=6, pretrained=True).to(device)
    
    # Scaler for AMP (Mixed Precision)
    scaler = GradScaler()
    
    # Phase 1: Warming up top heads
    for param in model.backbone.parameters():
        param.requires_grad = False
        
    criterion_disease = nn.CrossEntropyLoss()
    criterion_age = nn.CrossEntropyLoss()
    criterion_gender = nn.BCEWithLogitsLoss()
    
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)
    
    # 7. Training Execution
    epochs = 50
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        if epoch == 5:
            print("Unfreezing Backbone - Fine-Tuning Engaged...")
            for param in model.parameters():
                param.requires_grad = True
            optimizer.param_groups[0]['lr'] = 1e-5
            
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        
        for batch in pbar:
            imgs = batch['image'].to(device, non_blocking=True)
            target_disease = batch['disease'].to(device, non_blocking=True)
            target_age = batch['age'].to(device, non_blocking=True)
            target_gender = batch['gender'].to(device, non_blocking=True).unsqueeze(1)
            
            optimizer.zero_grad(set_to_none=True)
            
            # Using Mixed Precision for Massive Speedup
            with torch.amp.autocast('cuda'):
                # Note: model should return logits for gender now
                outputs = model(imgs)
                loss_dis = criterion_disease(outputs['disease'], target_disease)
                loss_age = criterion_age(outputs['age'], target_age)
                # Ensure the model's gender head doesn't have a Sigmoid at the end
                loss_gen = criterion_gender(outputs['gender'], target_gender)
                total_loss = (0.5 * loss_dis) + (0.3 * loss_age) + (0.2 * loss_gen)
            
            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += total_loss.item()
            pbar.set_postfix({"Loss": f"{total_loss.item():.4f}"})
            
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                imgs = batch['image'].to(device)
                target_disease = batch['disease'].to(device)
                target_age = batch['age'].to(device)
                target_gender = batch['gender'].to(device).unsqueeze(1)
                
                with torch.amp.autocast('cuda'):
                    outputs = model(imgs)
                    l_dis = criterion_disease(outputs['disease'], target_disease)
                    l_age = criterion_age(outputs['age'], target_age)
                    l_gen = criterion_gender(outputs['gender'], target_gender)
                    val_loss += (0.5 * l_dis + 0.3 * l_age + 0.2 * l_gen).item()
                
        avg_val_loss = val_loss / len(val_loader)
        print(f"Epoch {epoch+1} Complete. Val Loss: {avg_val_loss:.4f}")
        scheduler.step(avg_val_loss)
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            os.makedirs("saved_models", exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_val_loss,
            }, "saved_models/SOTA_multitask_face_A100.pth")
            print("Model Checkpoint Saved! (SOTA)")

if __name__ == "__main__":
    train_model()


if __name__ == "__main__":
    train_model()
