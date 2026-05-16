# AI Histopathology - Backend

This is the FastAPI backend for the AI Histopathology web application. It serves an ONNX Runtime model (ResNet18) for classifying lung and colon tissue images.

## Setup Instructions

### Local Setup (Virtual Environment)
1. Ensure Python 3.10+ is installed.
2. In this folder (`backend/`), run the following commands to create and activate a virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\Activate.ps1
   # On Mac/Linux:
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Place the `lung_colon_resnet18.onnx` file inside `app/models/` and name it `cancer_classifier.onnx`.

### Running the API
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
The API will be available at `http://localhost:8000`. 
Swagger UI docs available at `http://localhost:8000/docs`.

## API Endpoints
- `GET /health` : Returns API health status.
- `POST /api/predict` : Accepts a `multipart/form-data` image file and returns predictions.
