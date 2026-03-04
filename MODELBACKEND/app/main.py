from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import uvicorn
import os

# Internal imports
from .models.model_loader import ModelLoader
from .services.inference import run_inference
from .schemas.response_schema import PredictionResponse
from .utils.logger import logger

app = FastAPI(title="LumeaAI - Dermatology Prediction API")

# Enable CORS for Frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model state
MODEL_PATH = "saved_models/SOTA_multitask_face_A100.pth"
if not os.path.exists(MODEL_PATH):
    # Fallback to absolute path if needed
    MODEL_PATH = "c:/Users/USER/Desktop/DATAfoSEG/MODELBACKEND/saved_models/SOTA_multitask_face_A100.pth"

loader = ModelLoader(MODEL_PATH)
model, device = loader.get_model()

@app.get("/")
def read_root():
    # Absolute path to frontend for stability
    frontend_path = "c:/Users/USER/Desktop/DATAfoSEG/FRONTEND/index.html"
    if os.path.exists(frontend_path):
        return FileResponse(frontend_path)
    return {"status": "Online", "service": "LumeaAI Dermatology API", "UI_Path_Error": "Frontend index.html not found"}

@app.get("/status")
def status_check():
    return {"status": "Healthy", "device": str(device)}

@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    # 1. Validation
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")
    
    contents = await file.read()
    if len(contents) > 5 * 1024 * 1024: # 5MB limit
        raise HTTPException(status_code=400, detail="Image size too large (>5MB).")

    try:
        # 2. Run Inference
        result = await run_inference(contents, model, device)
        logger.info(f"Prediction successful for {file.filename}: {result['disease']}")
        return result
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
