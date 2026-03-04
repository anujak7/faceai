import cv2
import numpy as np
try:
    from retinaface import RetinaFace
except ImportError:
    RetinaFace = None
import mediapipe as mp

class FaceDetector:
    def __init__(self, min_resolution=(224, 224), margin_w=0.1, margin_h=0.2):
        self.min_resolution = min_resolution
        self.margin_w = margin_w  # Expand width slightly for cheek coverage
        self.margin_h = margin_h  # Expand height for forehead to chin coverage
        
        # Initialize MediaPipe Fallback
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_detector = self.mp_face_detection.FaceDetection(
            model_selection=1, # 1 for full range
            min_detection_confidence=0.5
        )

    def _get_expanded_bbox(self, image_shape, bbox):
        """Tight expansion for forehead to chin, left cheek to right cheek."""
        h, w = image_shape[:2]
        x1, y1, x2, y2 = bbox
        
        width = x2 - x1
        height = y2 - y1
        
        expand_w = int(width * self.margin_w)
        expand_h = int(height * self.margin_h)
        
        # Expand tighter horizontally (cheeks), more vertically (forehead and chin)
        new_x1 = max(0, x1 - expand_w)
        new_y1 = max(0, y1 - int(expand_h * 1.5)) # more room up top for forehead
        new_x2 = min(w, x2 + expand_w)
        new_y2 = min(h, y2 + expand_h) # room down for chin
        
        return [new_x1, new_y1, new_x2, new_y2]

    def _mediapipe_fallback(self, image):
        """Fallback face detection using MediaPipe."""
        results = self.mp_detector.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if not results.detections:
            return []
            
        faces = []
        h, w = image.shape[:2]
        for detection in results.detections:
            bboxC = detection.location_data.relative_bounding_box
            x1 = int(bboxC.xmin * w)
            y1 = int(bboxC.ymin * h)
            x2 = x1 + int(bboxC.width * w)
            y2 = y1 + int(bboxC.height * h)
            faces.append([x1, y1, x2, y2])
            
        return faces

    def process(self, image_path):
        """Detects faces from a file path."""
        img = cv2.imread(image_path)
        if img is None:
            return False, "Failed to load image", None
        return self.process_image(img)

    def process_image(self, img):
        """
        Detects faces in an image (numpy array). Rejects if multiple faces, no faces, or low res.
        Returns: Success True/False, Cropped Image / Error Message, Initial Image stats
        """
        h, w = img.shape[:2]
        if w < self.min_resolution[0] or h < self.min_resolution[1]:
            return False, f"Image resolution too low: {w}x{h}", None
            
        # Try RetinaFace first
        bboxes = []
        if RetinaFace:
            try:
                resp = RetinaFace.detect_faces(img)
                if isinstance(resp, dict) and resp:
                    for key in resp:
                        bboxes.append(resp[key]["facial_area"])
            except Exception:
                pass

        if not bboxes:
            # Fallback to MediaPipe
            bboxes = self._mediapipe_fallback(img)
            
        if len(bboxes) == 0:
            return False, "No face detected", None
        elif len(bboxes) > 1:
            return False, "Multiple faces detected", None

        # Process the single valid face
        bbox = bboxes[0]
        expanded_bbox = self._get_expanded_bbox(img.shape, bbox)
        x1, y1, x2, y2 = expanded_bbox
        
        cropped_face = img[y1:y2, x1:x2]
        
        # Verify resolution again after crop
        if cropped_face.shape[0] < self.min_resolution[1] or cropped_face.shape[1] < self.min_resolution[0]:
             return False, "Cropped Face ROI resolution too low", None

        return True, cropped_face, {"bbox": expanded_bbox, "original_size": (w, h)}

    def __del__(self):
         if hasattr(self, 'mp_detector'):
              self.mp_detector.close()
