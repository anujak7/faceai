import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

# Try importing segmentation models. If it's not installed in this session, fallback gracefully.
try:
    import segmentation_models_pytorch as smp
    SMP_AVAILABLE = True
except ImportError:
    SMP_AVAILABLE = False
    print("WARNING: segmentation_models_pytorch not installed. Using fallback color thresholding method.")

class DiseaseSegmenter:
    def __init__(self, model_path="models/unet_resnet50.pth", architecture="U-Net"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = Path(model_path)
        self.use_ai = False
        
        if SMP_AVAILABLE and self.model_path.exists():
            try:
                if architecture == "U-Net":
                    self.model = smp.Unet(
                        encoder_name="resnet50",
                        encoder_weights=None,      # Usually 'imagenet'
                        in_channels=3,
                        classes=1,                 # Binary mask for disease
                    )
                else: 
                    # Defaulting to DeepLabV3+
                    self.model = smp.DeepLabV3Plus(
                        encoder_name="resnet50",
                        encoder_weights=None,
                        in_channels=3,
                        classes=1,
                    )
                
                self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
                self.model.to(self.device)
                self.model.eval()
                self.use_ai = True
                print(f"Loaded {architecture} successfully from {self.model_path}")
            except Exception as e:
                print(f"Failed to load AI model for disease segmentation: {e}")
                self.use_ai = False
        else:
            print("Segmentation AI weights not provided. Running fallback heuristic pixel analysis.")

    def _post_process_mask(self, mask):
        """
        Apply morphological operations, remove small noise regions, smooth boundaries.
        Args: mask is a binary 2D np array (0 and 255)
        """
        # 1. Morphological Closing (Dialation followed by Erosion) to fill small holes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        closed_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # 2. connected components filtering (remove sub-noise patches)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed_mask, connectivity=8)
        min_area = 50 # Ignore regions smaller than 50 pixels
        
        filtered_mask = np.zeros_like(closed_mask)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                filtered_mask[labels == i] = 255
                
        # 3. Smoothing edges
        smoothed = cv2.GaussianBlur(filtered_mask, (5, 5), 0)
        _, final_mask = cv2.threshold(smoothed, 127, 255, cv2.THRESH_BINARY)
        
        return final_mask

    def _fallback_segmentation(self, image):
        """
        Basic thresholding fallback relying on prominent red/dark lesions
        in the YCrCb color space or HSV space.
        """
        # Convert to HSV 
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        # Threshold for red-ish / skin anomalies (very basic approximation)
        lower_red = np.array([0, 50, 50])
        upper_red = np.array([10, 255, 255])
        mask1 = cv2.inRange(hsv, lower_red, upper_red)
        
        lower_red2 = np.array([170, 50, 50])
        upper_red2 = np.array([180, 255, 255])
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        
        raw_mask = mask1 + mask2
        return self._post_process_mask(raw_mask)

    def segment(self, image):
        """
        Main segment function. Returns an optimized binary mask.
        """
        if self.use_ai:
            input_tensor = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            # Normalize to 0-1 and reshape
            input_tensor = input_tensor.astype(np.float32) / 255.0
            input_tensor = np.transpose(input_tensor, (2, 0, 1))
            input_tensor = torch.from_numpy(input_tensor).unsqueeze(0).to(self.device)

            with torch.no_grad():
                 logits = self.model(input_tensor)
                 prob = torch.sigmoid(logits)
                 mask = (prob > 0.5).float() * 255.0
                 
            mask = mask.squeeze().cpu().numpy().astype(np.uint8)
            return self._post_process_mask(mask)
        else:
            return self._fallback_segmentation(image)

    def overlay_mask(self, image, mask, color=(0, 0, 255), alpha=0.5):
        """Creates an overlay visualization of the mask on the image."""
        overlay = image.copy()
        overlay[mask == 255] = color
        return cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)
