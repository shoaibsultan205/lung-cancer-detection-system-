import numpy as np
from PIL import Image
import io
from app.config.settings import settings

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Preprocess the uploaded image for ONNX ResNet18 model.
    1. Read image from bytes
    2. Convert to RGB
    3. Resize to 224x224
    4. Normalize using ImageNet mean and std
    5. Convert to NCHW format
    """
    # 1. Read and 2. convert to RGB
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    
    # 3. Resize
    image = image.resize(settings.INPUT_SIZE, Image.Resampling.BILINEAR)
    
    # Convert to numpy array
    img_array = np.array(image).astype(np.float32) / 255.0
    
    # 4. Normalize
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_array = (img_array - mean) / std
    
    # 5. Convert to NCHW (batch_size, channels, height, width)
    # img_array shape is currently (224, 224, 3) (HWC)
    img_array = np.transpose(img_array, (2, 0, 1)) # to CHW
    img_array = np.expand_dims(img_array, axis=0)  # to NCHW
    
    return img_array
