import onnxruntime as ort
import numpy as np
import time
from app.config.settings import settings
import logging

logger = logging.getLogger(__name__)

class ONNXModelWrapper:
    def __init__(self):
        self.session = None
        self.input_name = None
        
    def load_model(self):
        try:
            logger.info(f"Loading ONNX model from {settings.MODEL_PATH}")
            self.session = ort.InferenceSession(
                settings.MODEL_PATH, 
                providers=["CPUExecutionProvider"]
            )
            self.input_name = self.session.get_inputs()[0].name
            logger.info("Model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load ONNX model: {e}")
            raise e

    def predict(self, input_tensor: np.ndarray):
        if self.session is None:
            raise RuntimeError("Model is not loaded.")
            
        start_time = time.time()
        
        # Run inference
        outputs = self.session.run(None, {self.input_name: input_tensor})
        logits = outputs[0][0] # Assuming batch size 1
        
        # Calculate softmax
        exp_logits = np.exp(logits - np.max(logits)) # stability
        probabilities = exp_logits / exp_logits.sum()
        
        # Get class and confidence
        class_idx = np.argmax(probabilities)
        confidence = float(probabilities[class_idx]) * 100.0
        predicted_class = settings.CLASSES[class_idx]
        
        inference_time = time.time() - start_time
        
        return {
            "prediction": predicted_class,
            "confidence": round(confidence, 2),
            "inference_time": f"{round(inference_time, 2)} sec"
        }

# Global instance
model = ONNXModelWrapper()
