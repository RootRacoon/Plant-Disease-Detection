"""FastAPI application for Plant Disease Diagnosis."""

import io
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from PIL import Image
from starlette.requests import Request

from app.config import MODEL_PATH
from app.model import load_model, predict

logger = logging.getLogger(__name__)

# Global model state
model = None
device = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on application startup."""
    global model, device
    if MODEL_PATH.exists():
        try:
            model, device = load_model()
            logger.info("Model loaded successfully.")
        except Exception as e:
            logger.warning(f"Could not load model: {e}. Prediction endpoint will be unavailable.")
    else:
        logger.warning(
            f"Model file not found at {MODEL_PATH}. "
            "Train a model first or place weights at the expected path."
        )
    yield


app = FastAPI(
    title="Plant Disease Diagnosis API",
    description="Upload a plant leaf image to detect diseases using deep learning.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

templates = Jinja2Templates(directory="app/templates")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Serve the upload UI."""
    return templates.TemplateResponse(request, "index.html")


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
    }


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    """Predict plant disease from an uploaded image.

    Accepts JPEG/PNG images. Returns top-5 predictions with confidence scores.
    """
    # Validate file type first
    if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload a JPEG or PNG image.",
        )

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train a model and place weights at the expected path.",
        )

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the uploaded image.")

    results = predict(image, model, device, top_k=5)

    return {
        "filename": file.filename,
        "predictions": results,
    }
