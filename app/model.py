import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from app.config import (
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODEL_PATH,
    NUM_CLASSES,
    get_disease_info,
)


def conv_block(in_channels: int, out_channels: int, pool: bool = False) -> nn.Sequential:
    """Create a convolutional block with BatchNorm and ReLU."""
    layers = [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class ResNet9(nn.Module):
    """Lightweight ResNet9 architecture for plant disease classification."""

    def __init__(self, in_channels: int = 3, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.conv1 = conv_block(in_channels, 64)
        self.conv2 = conv_block(64, 128, pool=True)
        self.res1 = nn.Sequential(conv_block(128, 128), conv_block(128, 128))

        self.conv3 = conv_block(128, 256, pool=True)
        self.conv4 = conv_block(256, 512, pool=True)
        self.res2 = nn.Sequential(conv_block(512, 512), conv_block(512, 512))

        self.classifier = nn.Sequential(
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.res1(out) + out

        out = self.conv3(out)
        out = self.conv4(out)
        out = self.res2(out) + out

        return self.classifier(out)


# Inference transform (no augmentation)
inference_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def load_model(model_path: str = None, device: str = None) -> tuple[ResNet9, torch.device]:
    """Load the trained ResNet9 model from disk.

    Args:
        model_path: Path to the .pth file. Defaults to MODEL_PATH from config.
        device: Device to load model on. Auto-detected if None.

    Returns:
        Tuple of (model, device).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    model = ResNet9(num_classes=NUM_CLASSES)

    path = model_path or str(MODEL_PATH)
    state_dict = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()
    return model, device


def predict(
    image: Image.Image,
    model: ResNet9,
    device: torch.device,
    top_k: int = 5,
) -> list[dict]:
    """Run inference on a PIL image.

    Args:
        image: PIL Image (RGB).
        model: Loaded ResNet9 model.
        device: Torch device.
        top_k: Number of top predictions to return.

    Returns:
        List of dicts with keys: class_name, display_name, confidence, disease_info.
    """
    image = image.convert("RGB")
    tensor = inference_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probabilities = F.softmax(outputs, dim=1)

    top_probs, top_indices = torch.topk(probabilities, top_k, dim=1)
    top_probs = top_probs.squeeze().cpu().tolist()
    top_indices = top_indices.squeeze().cpu().tolist()

    # Handle single prediction case
    if not isinstance(top_probs, list):
        top_probs = [top_probs]
        top_indices = [top_indices]

    results = []
    for prob, idx in zip(top_probs, top_indices):
        class_name = CLASS_NAMES[idx]
        results.append({
            "class_name": class_name,
            "display_name": CLASS_DISPLAY_NAMES[class_name],
            "confidence": round(prob * 100, 2),
            "disease_info": get_disease_info(class_name),
        })

    return results
