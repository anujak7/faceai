import torch
from torch.utils.data import Dataset
import cv2
import pandas as pd
from pathlib import Path

class MultiTaskDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform
        
        # Label mappings
        self.disease_name_to_id = {name: i for i, name in enumerate(sorted(self.data['disease_class'].unique()))}
        self.id_to_disease_name = {i: name for name, i in self.disease_name_to_id.items()}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        try:
            img_path = self.data.iloc[idx]['file_path']
            disease_class = self.data.iloc[idx]['disease_class']
            age_group = self.data.iloc[idx]['age_group']
            gender = self.data.iloc[idx]['gender']
            
            # 1. Load Image
            image = cv2.imread(img_path)
            if image is None:
                # Fallback zero image if corrupted
                image = np.zeros((512, 512, 3), dtype=np.uint8)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # 2. Apply Transforms (Albumentations)
            if self.transform:
                augmented = self.transform(image=image)
                image = augmented['image']
                
            # 3. Process Labels
            disease_label = self.disease_name_to_id.get(disease_class, 0)
            
            return {
                "image": image,
                "disease": torch.tensor(disease_label, dtype=torch.long),
                "age": torch.tensor(age_group, dtype=torch.long),
                "gender": torch.tensor(gender, dtype=torch.float)
            }
        except Exception as e:
            # Absolute fallback
            return {
                "image": torch.zeros((3, 512, 512)),
                "disease": torch.tensor(0, dtype=torch.long),
                "age": torch.tensor(0, dtype=torch.long),
                "gender": torch.tensor(0.5, dtype=torch.float)
            }
