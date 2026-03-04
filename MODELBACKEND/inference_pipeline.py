import torch
import cv2
import numpy as np
from PIL import Image
from models.multitask_model import MultiTaskFaceModel
from engine.severity_estimation import estimate_severity
from engine.recommendation_engine import get_recommendations
import albumentations as A
from albumentations.pytorch import ToTensorV2

class InferencePipeline:
    def __init__(self, model_path, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        # Initialize Architecture
        self.model = MultiTaskFaceModel(num_diseases=8, num_age_groups=6, pretrained=False)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        # Mappings
        self.disease_id_to_name = {
            0: "Acne", 1: "Dark Spots", 2: "Eczema/Dermatitis", 3: "Fungal Infection",
            4: "Hyperpigmentation", 5: "Melasma", 6: "Normal Skin", 7: "Rosacea"
        }
        self.age_id_to_range = {
            0: "0-12", 1: "13-19", 2: "20-30", 3: "31-40", 4: "41-50", 5: "50+"
        }
        
    def preprocess(self, image_bgr):
        # Image Enhancement (same as training)
        transform = A.Compose([
            A.Resize(512, 512),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        augmented = transform(image=image_rgb)
        return augmented['image'].unsqueeze(0).to(self.device)

    def analyze(self, image_path):
        # 1. Load image
        img = cv2.imread(image_path)
        if img is None:
            return {"error": "Failed to load image"}
            
        # 2. Multi-task Inference
        input_tensor = self.preprocess(img)
        with torch.no_grad():
            outputs = self.model(input_tensor)
            
        # 3. Decision Logic
        # Disease
        disease_idx = torch.argmax(outputs['disease'], dim=1).item()
        disease_name = self.disease_id_to_name[disease_idx]
        
        # Age
        age_idx = torch.argmax(outputs['age'], dim=1).item()
        age_range = self.age_id_to_range[age_idx]
        
        # Gender
        gender_prob = outputs['gender'].item()
        gender = "Male" if gender_prob > 0.5 else "Female"
        
        # 4. Severity Estimation (Skin Coverage)
        severity_res = estimate_severity(img)
        severity = severity_res['severity']
        
        # 5. Recommendation Logic
        recom_res = get_recommendations(disease_name, severity, age_range, gender)
        
        return {
            "disease": disease_name,
            "severity_score": severity_res['score_pct'],
            "severity_level": severity,
            "age_range": age_range,
            "gender": gender,
            "recommendations": recom_res['recommended_products']
        }

if __name__ == "__main__":
    # Test (Placeholder for a valid image path)
    # pipe = InferencePipeline("saved_models/best_multitask_model.pth")
    # results = pipe.analyze("path_to_face.jpg")
    # print(results)
    pass
