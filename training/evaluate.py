"""Model evaluation with confusion matrix and classification report."""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import NUM_CLASSES
from app.model import ResNet9, load_model
from training.dataset import get_data_loaders


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader, device: torch.device) -> tuple:
    """Run model on a DataLoader and collect all predictions/labels."""
    model.eval()
    all_preds = []
    all_labels = []

    for images, labels in tqdm(loader, desc="Evaluating"):
        images = images.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())

    return np.array(all_preds), np.array(all_labels)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    output_path: str = "confusion_matrix.png",
) -> None:
    """Save a confusion matrix plot."""
    fig, ax = plt.subplots(figsize=(20, 20))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title("Confusion Matrix", fontsize=16)
    fig.colorbar(im, ax=ax)

    tick_marks = np.arange(len(class_names))
    short_names = [n.split("___")[-1][:20] for n in class_names]
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(short_names, rotation=90, fontsize=6)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(short_names, fontsize=6)

    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Confusion matrix saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Plant Disease model")
    parser.add_argument("--data-dir", type=str, required=True, help="Path to PlantVillage dataset directory")
    parser.add_argument("--model-path", type=str, default=None, help="Path to model weights")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-cm", type=str, default="confusion_matrix.png", help="Path to save confusion matrix")
    args = parser.parse_args()

    # Load model
    model, device = load_model(args.model_path)
    print(f"Model loaded on {device}")

    # Load test data
    _, _, test_loader, class_names = get_data_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    print(f"Test set: {len(test_loader.dataset)} images")

    # Evaluate
    preds, labels = evaluate(model, test_loader, device)

    # Overall accuracy
    accuracy = (preds == labels).mean()
    print(f"\nOverall Test Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    # Per-class report
    print("\nClassification Report:")
    print(classification_report(labels, preds, target_names=class_names, digits=4))

    # Confusion matrix
    cm = confusion_matrix(labels, preds)
    plot_confusion_matrix(cm, class_names, args.save_cm)

    # Per-class accuracy
    print("\nPer-Class Accuracy:")
    for i, name in enumerate(class_names):
        class_mask = labels == i
        if class_mask.sum() > 0:
            class_acc = (preds[class_mask] == i).mean()
            print(f"  {name}: {class_acc:.4f} ({class_mask.sum()} samples)")


if __name__ == "__main__":
    main()
