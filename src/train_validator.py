import os
import sys
import argparse
import time
import torch
from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader, random_split
from torch import nn, optim

sys.path.insert(0, os.path.dirname(__file__))
from config import models_dir, IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD
from utils import ensure_dir


def get_transforms():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_model(pretrained=True):
    model = models.mobilenet_v2(pretrained=pretrained)
    # Replace classifier for binary output
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 2)
    return model


def train(data_dir, epochs, batch_size, lr, output_path, device):
    ensure_dir(output_path)
    transform = get_transforms()

    dataset = datasets.ImageFolder(data_dir, transform=transform)
    if len(dataset.classes) < 2:
        raise RuntimeError(f"Dataset at {data_dir} must contain at least two classes: 'dermoscope' and 'non_dermoscope'")

    val_size = int(0.2 * len(dataset))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4)

    model = build_model(pretrained=True)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float('inf')
    best_path = os.path.join(output_path, 'dermoscope_detector.pt')

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        start = time.time()
        for imgs, labels in train_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)

        train_loss = running_loss / train_size

        # Validation
        model.eval()
        val_loss = 0.0
        correct = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                labels = labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * imgs.size(0)
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()

        val_loss = val_loss / val_size if val_size > 0 else 0.0
        val_acc = 100.0 * correct / val_size if val_size > 0 else 0.0

        elapsed = time.time() - start
        print(f"Epoch {epoch}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.2f}%  ({elapsed:.1f}s)")

        # Save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_path)
            print(f"Saved best model to {best_path}")

    print("Training complete.")


def main():
    parser = argparse.ArgumentParser(description='Train dermoscope validator model')
    parser.add_argument('--data-dir', type=str, default='data/validator', help='Path to ImageFolder dataset (classes: dermoscope, non_dermoscope)')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models'))
    train(args.data_dir, args.epochs, args.batch_size, args.lr, out_dir, args.device)


if __name__ == '__main__':
    main()
