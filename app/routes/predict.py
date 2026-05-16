from fastapi import APIRouter, UploadFile, File, HTTPException
from app.utils.preprocessing import preprocess_image
from app.services.inference import model
import logging

router = APIRouter()
logger = logging.getLogger(__name__)

@router.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File provided is not an image.")
        
    try:
        # Read file
        contents = await file.read()
        
        # Preprocess
        input_tensor = preprocess_image(contents)
        
        # Run inference
        result = model.predict(input_tensor)
        
        return {
            "success": True,
            **result
        }
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")
