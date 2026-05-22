import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "AI Histopathology API"
    API_V1_STR: str = "/api/v1"
    
    # Model configuration
    MODEL_PATH: str = os.path.join(os.path.dirname(__file__), "..", "models", "lung_colon_resnet18.onnx")
    INPUT_SIZE: tuple = (224, 224)
    
    # Classes based on the requirements
    CLASSES: list = [
        "Colon Adenocarcinoma", 
        "Benign Colon Tissue", 
        "Lung Adenocarcinoma", 
        "Benign Lung Tissue", 
        "Lung Squamous Cell Carcinoma"
    ]
    
    # CORS
    BACKEND_CORS_ORIGINS: list = [
    "http://localhost:3000",
    "https://lung-cancer-fronte-git-8fac9f-shoaibsultan221166-9222s-projects.vercel.app"
]# Allow all for demo purposes, restrict in actual prod

settings = Settings()
