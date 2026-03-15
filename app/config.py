import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "plant_disease_model.pth"

# Image configuration
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Number of classes
NUM_CLASSES = 38

# PlantVillage 38-class names (alphabetical order matching torchvision.datasets.ImageFolder)
CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

# Human-readable display names
CLASS_DISPLAY_NAMES = {name: name.replace("___", " - ").replace("_", " ") for name in CLASS_NAMES}

# Disease information for display
DISEASE_INFO = {
    "healthy": "The plant appears healthy with no visible signs of disease.",
    "Apple_scab": "Caused by the fungus Venturia inaequalis. Treat with fungicides and remove infected leaves.",
    "Black_rot": "Caused by the fungus Botryosphaeria obtusa. Remove infected fruit and prune dead wood.",
    "Cedar_apple_rust": "Caused by Gymnosporangium juniperi-virginianae. Remove nearby cedar trees or apply fungicide.",
    "Powdery_mildew": "A fungal disease appearing as white powdery spots. Improve air circulation and apply fungicides.",
    "Cercospora_leaf_spot Gray_leaf_spot": "Fungal disease in corn. Use resistant hybrids and crop rotation.",
    "Common_rust_": "Caused by Puccinia sorghi. Plant resistant varieties and apply fungicides if severe.",
    "Northern_Leaf_Blight": "Caused by Exserohilum turcicum. Use resistant hybrids and tillage to reduce inoculum.",
    "Esca_(Black_Measles)": "A complex fungal disease of grapevines. Prune infected wood and protect wounds.",
    "Leaf_blight_(Isariopsis_Leaf_Spot)": "Fungal disease of grapes. Apply appropriate fungicides and improve canopy management.",
    "Haunglongbing_(Citrus_greening)": "Caused by bacteria spread by psyllids. No cure; remove infected trees and control psyllids.",
    "Bacterial_spot": "Caused by Xanthomonas bacteria. Use copper-based sprays and disease-free seeds.",
    "Early_blight": "Caused by Alternaria solani. Use crop rotation, mulching, and fungicides.",
    "Late_blight": "Caused by Phytophthora infestans. Apply fungicides preventively and destroy infected plants.",
    "Leaf_Mold": "Caused by Passalora fulva. Improve ventilation and apply fungicides.",
    "Septoria_leaf_spot": "Caused by Septoria lycopersici. Remove infected leaves and apply fungicides.",
    "Spider_mites Two-spotted_spider_mite": "Tiny arachnids that feed on plant cells. Use miticides or introduce predatory mites.",
    "Target_Spot": "Caused by Corynespora cassiicola. Apply fungicides and practice crop rotation.",
    "Tomato_Yellow_Leaf_Curl_Virus": "Spread by whiteflies. Use resistant varieties and control whitefly populations.",
    "Tomato_mosaic_virus": "Highly contagious virus. Remove infected plants and sanitize tools.",
    "Leaf_scorch": "Caused by Diplocarpon earlianum. Remove infected leaves and apply fungicides.",
}


def get_disease_info(class_name: str) -> str:
    """Get disease information for a predicted class."""
    if "healthy" in class_name.lower():
        return DISEASE_INFO["healthy"]
    for key, info in DISEASE_INFO.items():
        if key in class_name:
            return info
    return "Consult a local agricultural extension service for specific treatment recommendations."
