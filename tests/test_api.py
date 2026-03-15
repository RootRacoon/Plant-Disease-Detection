"""Tests for the FastAPI application."""

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

client = TestClient(app)


def test_health_endpoint():
    """Test the health check endpoint returns 200."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "model_loaded" in data


def test_home_page():
    """Test that the home page returns HTML."""
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Plant Disease Diagnosis" in response.text


def test_predict_no_file():
    """Test prediction endpoint without a file returns 422."""
    response = client.post("/predict")
    assert response.status_code == 422


def test_predict_invalid_file_type():
    """Test prediction endpoint rejects non-image files."""
    response = client.post(
        "/predict",
        files={"file": ("test.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 400


def test_predict_with_image_no_model():
    """Test prediction with a valid image but no model loaded returns 503."""
    # Create a small dummy image
    img = Image.new("RGB", (224, 224), color=(0, 128, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)

    response = client.post(
        "/predict",
        files={"file": ("test_leaf.jpg", buf, "image/jpeg")},
    )
    # Without a model loaded, should return 503
    assert response.status_code == 503


def test_openapi_docs():
    """Test that OpenAPI docs are accessible."""
    response = client.get("/docs")
    assert response.status_code == 200
