import torch
import os
from .multitask_model import MultiTaskFaceModel
from ..utils.logger import logger

class ModelLoader:
    def __init__(self, model_path: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        self.model = None
        self.load_model()

    def load_model(self):
        try:
            logger.info(f"Loading model from {self.model_path} on {self.device}")
            # num_diseases=9 for the latest A100 Master Dataset training
            self.model = MultiTaskFaceModel(num_diseases=9, num_age_groups=6, pretrained=False)
            
            checkpoint = torch.load(self.model_path, map_location=self.device)
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
                
            self.model.to(self.device)
            self.model.eval()
            logger.info("Model loaded successfully.")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise e

    def get_model(self):
        return self.model, self.device
