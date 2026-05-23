import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "AI Histopathology API"
    API_V1_STR: str = "/api/v1"
    
    # Model configuration
    MODEL_PATH: str = os.path.join(os.path.dirname(__file__), "..", "models", "lung_colon_resnet18.onnx")
    INPUT_SIZE: tuple = (224, 224)
    
    # Classes for prediction
    CLASSES: list = [
        "Colon Adenocarcinoma", 
        "Benign Colon Tissue", 
        "Lung Adenocarcinoma", 
        "Benign Lung Tissue", 
        "Lung Squamous Cell Carcinoma"
    ]
    
    # CORS Allowed Origins (Production-safe)
    BACKEND_CORS_ORIGINS: list[str] = [
        "http://localhost:3000",
        "https://lung-cancer-frontened.vercel.app"
    ]

settings = Settings()