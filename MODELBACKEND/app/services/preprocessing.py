import cv2
import numpy as np
import torch

def preprocess_image(image_bytes: bytes, target_size=(512, 512)):
    # 1. Convert bytes to numpy array
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        raise ValueError("Invalid image data.")

    # 2. Professional Face Detection & Auto-Crop
    # Using Hauser-Cascade for zero-latency detection in production
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    if len(faces) > 0:
        # Sort by area and take the largest face (closest to camera)
        (x, y, w, h) = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
        # Add slight padding for medical context (10%)
        pad = int(w * 0.1)
        y1, y2 = max(0, y-pad), min(image.shape[0], y+h+pad)
        x1, x2 = max(0, x-pad), min(image.shape[1], x+w+pad)
        image = image[y1:y2, x1:x2]

    # 3. Resize and Prepare Tensor
    image_resized = cv2.resize(image, target_size)
    image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
    
    # 4. Normalize (ImageNet)
    image_norm = image_rgb.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image_norm = (image_norm - mean) / std
    
    # 5. HWC -> CHW and add batch dimension
    image_tensor = torch.from_numpy(image_norm.transpose(2, 0, 1)).float().unsqueeze(0)
    return image_tensor
