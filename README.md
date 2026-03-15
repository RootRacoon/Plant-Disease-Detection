# Plant Disease Diagnosis

A deep learning application that identifies plant diseases from leaf images. Uses a lightweight ResNet9 model trained on the PlantVillage dataset (38 classes across 14 crops), served via a FastAPI backend with an interactive web UI.

## Features

- **38 Disease Classes**: Covers 14 crop species including tomato, potato, apple, grape, and more
- **ResNet9 Architecture**: Lightweight CNN with ~98% accuracy on PlantVillage
- **Web Interface**: Drag-and-drop image upload with real-time predictions
- **REST API**: JSON endpoint for programmatic access
- **Docker Support**: One-command deployment

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the application

```bash
uvicorn app.main:app --reload
```

Visit [http://localhost:8000](http://localhost:8000) to use the web interface.

> **Note**: The app will start without a trained model. Upload functionality will return a 503 until model weights are placed at `models/plant_disease_model.pth`.

## Training

### Dataset Setup

1. Download the PlantVillage dataset from [Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease)
2. Extract to `data/PlantVillage/` in the project root

### Train the Model

```bash
python -m training.train --data-dir data/PlantVillage --epochs 30 --batch-size 32 --lr 0.001
```

**CLI Arguments:**

| Argument | Default | Description |
|---|---|---|
| `--data-dir` | (required) | Path to dataset directory |
| `--epochs` | 30 | Training epochs |
| `--batch-size` | 32 | Batch size |
| `--lr` | 0.001 | Max learning rate (OneCycleLR) |
| `--weight-decay` | 1e-4 | Weight decay |
| `--patience` | 5 | Early stopping patience (0 to disable) |

### Evaluate

```bash
python -m training.evaluate --data-dir data/PlantVillage
```

Generates a classification report and confusion matrix.

## API Documentation

### Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Web interface |
| `GET` | `/health` | Health check |
| `POST` | `/predict` | Upload image for prediction |
| `GET` | `/docs` | Interactive API docs (Swagger) |

### Example API Call

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@path/to/leaf.jpg"
```

**Response:**

```json
{
  "filename": "leaf.jpg",
  "predictions": [
    {
      "class_name": "Tomato___Late_blight",
      "display_name": "Tomato - Late blight",
      "confidence": 95.42,
      "disease_info": "Caused by Phytophthora infestans..."
    }
  ]
}
```

## Docker

```bash
docker compose up --build
```

## Project Structure

```
plant_disease_diagnosis/
├── app/
│   ├── main.py              # FastAPI application
│   ├── model.py             # ResNet9 architecture & inference
│   ├── config.py            # Class names & configuration
│   └── templates/
│       └── index.html       # Web UI
├── training/
│   ├── train.py             # Training pipeline
│   ├── dataset.py           # Dataset loading & transforms
│   └── evaluate.py          # Evaluation & metrics
├── models/                  # Saved model weights
├── tests/
│   └── test_api.py          # API tests
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Running Tests

```bash
python -m pytest tests/ -v
```

## License

MIT
