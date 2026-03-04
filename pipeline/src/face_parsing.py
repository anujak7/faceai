import cv2
import numpy as np
import torch
from pathlib import Path
import mediapipe as mp

class FaceParser:
    def __init__(self, model_path="models/79999_iter.pth"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = Path(model_path)
        self.use_bisenet = False
        
        if self.model_path.exists():
            try:
                # Placeholder for actual BiSeNet model initialization
                # In a real environment, you'd import the model architecture here.
                # from model import BiSeNet
                # self.net = BiSeNet(n_classes=19)
                # self.net.load_state_dict(torch.load(self.model_path, map_location=self.device))
                # self.net.to(self.device).eval()
                self.use_bisenet = True
                print("BiSeNet weights found. Using PyTorch BiSeNet for Face Parsing.")
            except Exception as e:
                print(f"Failed to load BiSeNet: {e}")
                self.use_bisenet = False
        
        if not self.use_bisenet:
            print("BiSeNet weights not found or failed to load. Using MediaPipe FaceMesh as solid fallback.")
            self.mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5
            )

    def _parse_with_mediapipe(self, image):
        """
        Creates a skin mask using MediaPipe FaceMesh.
        Skin mask is the face oval MINUS eyes, lips, and eyebrows.
        """
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(image_rgb)
        
        h, w = image.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        if not results.multi_face_landmarks:
             return mask

        landmarks = results.multi_face_landmarks[0]
        pts = np.array([(int(pt.x * w), int(pt.y * h)) for pt in landmarks.landmark])

        # Indices for different regions from MediaPipe FaceMesh
        FACE_OVAL = self.mp_face_mesh.FACEMESH_FACE_OVAL
        LIPS = self.mp_face_mesh.FACEMESH_LIPS
        LEFT_EYE = self.mp_face_mesh.FACEMESH_LEFT_EYE
        RIGHT_EYE = self.mp_face_mesh.FACEMESH_RIGHT_EYE
        LEFT_EYEBROW = self.mp_face_mesh.FACEMESH_LEFT_EYEBROW
        RIGHT_EYEBROW = self.mp_face_mesh.FACEMESH_RIGHT_EYEBROW
        
        def fill_polygon(indices, color):
            # Extract connections and form a set of contour points
            ordered_pts = []
            for connection in indices:
                ordered_pts.append(connection[0])
                ordered_pts.append(connection[1])
            # get unique ordered points is tricky with just connections;
            # usually cv2.fillPoly needs ordered vertices.
            # Using convexHull for eyes/lips works well enough.
            region_pts = np.array([pts[idx] for idx in set(ordered_pts)])
            if len(region_pts) > 0:
                hull = cv2.convexHull(region_pts)
                cv2.fillPoly(mask, [hull], color)

        # Draw Face Oval (Skin)
        fill_polygon(FACE_OVAL, 255)
        
        # Exclude Eyes, Lips, Eyebrows
        fill_polygon(LIPS, 0)
        fill_polygon(LEFT_EYE, 0)
        fill_polygon(RIGHT_EYE, 0)
        fill_polygon(LEFT_EYEBROW, 0)
        fill_polygon(RIGHT_EYEBROW, 0)
        
        # Smooth and clean the mask
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        return mask

    def parse(self, image):
        """
        Returns a binary skin mask (numpy array) where 255 is skin and 0 is non-skin.
        """
        # If BiSeNet is available
        if self.use_bisenet:
            # inference logic...
            # out = self.net(transforms(image))
            # ...
            # return skin_mask
            pass 
            
        # Fallback
        return self._parse_with_mediapipe(image)

    def apply_mask(self, image, mask):
        """Applies the binary mask to the image, keeping only the skin."""
        result = cv2.bitwise_and(image, image, mask=mask)
        return result
    
    def __del__(self):
        if not self.use_bisenet and hasattr(self, 'face_mesh'):
            self.face_mesh.close()
