"""
PlantVillage Dataset utilities.

Dataset Download Instructions:
1. Download from Kaggle: https://www.kaggle.com/datasets/emmarex/plantdisease
2. Extract to a `data/` directory in the project root
3. Expected structure:
   data/
   └── PlantVillage/
       ├── Apple___Apple_scab/
       │   ├── image1.jpg
       │   └── ...
       ├── Apple___Black_rot/
       └── ...  (38 class folders)
"""

import os
from pathlib import Path

from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from app.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

# Training transforms with data augmentation
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# Validation/test transforms (no augmentation)
val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def get_datasets(
    data_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple:
    """Load PlantVillage dataset and split into train/val/test sets.

    Args:
        data_dir: Path to the dataset root (containing class folders).
        train_ratio: Fraction of data for training.
        val_ratio: Fraction of data for validation.
        seed: Random seed for reproducible splits.

    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset, class_names).
    """
    full_dataset = datasets.ImageFolder(data_dir, transform=val_transform)
    class_names = full_dataset.classes

    total = len(full_dataset)
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)
    test_size = total - train_size - val_size

    generator = __import__("torch").Generator().manual_seed(seed)
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size], generator=generator
    )

    # Apply augmentation transforms to training set
    train_dataset.dataset = datasets.ImageFolder(data_dir, transform=train_transform)

    return train_dataset, val_dataset, test_dataset, class_names


def get_data_loaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple:
    """Create DataLoaders for train/val/test sets.

    Args:
        data_dir: Path to the dataset root.
        batch_size: Batch size for DataLoaders.
        num_workers: Number of worker processes for data loading.
        train_ratio: Fraction of data for training.
        val_ratio: Fraction of data for validation.
        seed: Random seed.

    Returns:
        Tuple of (train_loader, val_loader, test_loader, class_names).
    """
    train_ds, val_ds, test_ds, class_names = get_datasets(
        data_dir, train_ratio, val_ratio, seed
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    return train_loader, val_loader, test_loader, class_names
