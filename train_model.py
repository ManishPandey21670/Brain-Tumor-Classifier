"""
Brain Tumor Classification - MobileNetV2 Training Script
=========================================================
Retrains MobileNetV2 on ~6,000 Brain Cancer MRI images (3 classes).
Classes: brain_glioma, brain_menin, brain_tumor

Usage:
    python train_model.py

The script will:
1. Load and clean the dataset (skip duplicate "Copy" files)
2. Split into train/val/test (80/10/10)
3. Apply data augmentation on training set
4. Fine-tune MobileNetV2 with a custom 3-class head
5. Save the best model as brain_tumor_mobilenet_classifier.pt
6. Print evaluation metrics (accuracy, classification report, confusion matrix)
"""

import os
import sys
import copy
import time
import warnings
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms, models
from PIL import Image
import numpy as np

warnings.filterwarnings('ignore')

# ============================================================
# Configuration
# ============================================================
DATA_DIR = r"d:\dataset\archive\Brain_Cancer raw MRI data\Brain_Cancer"
OUTPUT_MODEL = r"d:\dataset\Brain-Tumor-Image-Classification\brain_tumor_mobilenet_classifier.pt"

IMG_SIZE = 224          # MobileNetV2 native resolution
BATCH_SIZE = 32
NUM_EPOCHS = 25
LEARNING_RATE = 0.001
PATIENCE = 5            # Early stopping patience
NUM_WORKERS = 0         # Set to 0 for Windows compatibility
SEED = 42

# Class mapping
CLASS_NAMES = ['brain_glioma', 'brain_menin', 'brain_tumor']
NUM_CLASSES = len(CLASS_NAMES)

# ============================================================
# Custom Dataset (filters out duplicate "Copy" files)
# ============================================================
class BrainTumorDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.transform = transform
        self.samples = []   # list of (path, label_idx)
        self.class_to_idx = {name: idx for idx, name in enumerate(CLASS_NAMES)}

        for class_name in CLASS_NAMES:
            class_dir = os.path.join(data_dir, class_name)
            if not os.path.isdir(class_dir):
                print(f"WARNING: Directory not found: {class_dir}")
                continue

            label_idx = self.class_to_idx[class_name]
            for fname in sorted(os.listdir(class_dir)):
                # Skip duplicate files (contain "Copy" in name)
                if "Copy" in fname:
                    continue
                if not fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    continue
                fpath = os.path.join(class_dir, fname)
                self.samples.append((fpath, label_idx))

        print(f"Loaded {len(self.samples)} images (duplicates filtered out)")
        # Print per-class counts
        label_counts = Counter(label for _, label in self.samples)
        for name, idx in self.class_to_idx.items():
            print(f"  {name}: {label_counts.get(idx, 0)} images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label

# ============================================================
# Transforms
# ============================================================
train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ============================================================
# Model Builder
# ============================================================
def build_model(num_classes, device):
    """Build MobileNetV2 with custom classifier head."""
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

    # Freeze early layers (first 14 out of 19 inverted residual blocks)
    for i, (name, param) in enumerate(model.features.named_parameters()):
        layer_num = int(name.split('.')[0]) if name.split('.')[0].isdigit() else 0
        if layer_num < 14:
            param.requires_grad = False

    # Replace classifier
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, num_classes)
    )

    return model.to(device)

# ============================================================
# Training Loop
# ============================================================
def train_model(model, dataloaders, criterion, optimizer, scheduler, device, num_epochs, patience):
    """Train with early stopping, save best model."""
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    epochs_no_improve = 0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    # Mixed precision scaler
    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda') if use_amp else None

    total_start = time.time()

    for epoch in range(num_epochs):
        epoch_start = time.time()
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        print("-" * 40)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0
            total_samples = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    if use_amp and phase == 'train':
                        with torch.amp.autocast('cuda'):
                            outputs = model(inputs)
                            loss = criterion(outputs, labels)
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
                        if phase == 'train':
                            loss.backward()
                            optimizer.step()

                    _, preds = torch.max(outputs, 1)

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data).item()
                total_samples += inputs.size(0)

            epoch_loss = running_loss / total_samples
            epoch_acc = running_corrects / total_samples

            history[f'{phase}_loss'].append(epoch_loss)
            history[f'{phase}_acc'].append(epoch_acc)

            print(f"  {phase:5s} - Loss: {epoch_loss:.4f}  Acc: {epoch_acc:.4f}")

            if phase == 'val':
                scheduler.step(epoch_loss)

                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                    epochs_no_improve = 0
                    print(f"  >> New best val accuracy: {best_acc:.4f}")
                    torch.save(model, OUTPUT_MODEL)
                    print(f"  [Model checkpoint saved]")
                else:
                    epochs_no_improve += 1

        epoch_time = time.time() - epoch_start
        print(f"  Time: {epoch_time:.1f}s")

        if epochs_no_improve >= patience:
            print(f"\nEarly stopping at epoch {epoch + 1} (no improvement for {patience} epochs)")
            break

    total_time = time.time() - total_start
    print(f"\nTraining complete in {total_time // 60:.0f}m {total_time % 60:.0f}s")
    print(f"Best val accuracy: {best_acc:.4f}")

    model.load_state_dict(best_model_wts)
    return model, history

# ============================================================
# Evaluation
# ============================================================
def evaluate_model(model, dataloader, device):
    """Compute accuracy and per-class metrics on test set."""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Overall accuracy
    accuracy = (all_preds == all_labels).sum() / len(all_labels)
    print(f"\n{'='*50}")
    print(f"TEST SET RESULTS")
    print(f"{'='*50}")
    print(f"Overall Accuracy: {accuracy:.4f} ({(all_preds == all_labels).sum()}/{len(all_labels)})")

    # Per-class metrics
    try:
        from sklearn.metrics import classification_report, confusion_matrix
        print(f"\nClassification Report:")
        print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES))
        print(f"Confusion Matrix:")
        cm = confusion_matrix(all_labels, all_preds)
        print(cm)
    except ImportError:
        print("\n(Install scikit-learn for detailed classification report)")
        # Manual per-class accuracy
        for idx, name in enumerate(CLASS_NAMES):
            mask = all_labels == idx
            if mask.sum() > 0:
                class_acc = (all_preds[mask] == idx).sum() / mask.sum()
                print(f"  {name}: {class_acc:.4f} ({(all_preds[mask] == idx).sum()}/{mask.sum()})")

    return accuracy

# ============================================================
# Save Training Plots
# ============================================================
def save_plots(history, save_dir):
    """Save training/validation loss and accuracy plots."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Loss plot
        ax1.plot(history['train_loss'], label='Train Loss', linewidth=2)
        ax1.plot(history['val_loss'], label='Val Loss', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training & Validation Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Accuracy plot
        ax2.plot(history['train_acc'], label='Train Acc', linewidth=2)
        ax2.plot(history['val_acc'], label='Val Acc', linewidth=2)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Training & Validation Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = os.path.join(save_dir, 'training_history.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\nTraining plots saved to: {plot_path}")
    except ImportError:
        print("\n(Install matplotlib to save training plots)")

# ============================================================
# Main
# ============================================================
def main():
    print("=" * 60)
    print("Brain Tumor Classification - MobileNetV2 Training")
    print("=" * 60)

    # Set seeds for reproducibility
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # Device selection
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Device: CUDA ({torch.cuda.get_device_name(0)})")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
        print("Device: MPS (Apple Silicon)")
    else:
        device = torch.device('cpu')
        print("Device: CPU")

    # ---- 1. Load dataset (no transforms yet — we'll apply them per-split) ----
    print(f"\nLoading dataset from: {DATA_DIR}")
    full_dataset = BrainTumorDataset(DATA_DIR, transform=None)

    if len(full_dataset) == 0:
        print("ERROR: No images found. Check DATA_DIR path.")
        sys.exit(1)

    # ---- 2. Split: 80% train, 10% val, 10% test ----
    total = len(full_dataset)
    val_size = int(0.10 * total)
    test_size = int(0.10 * total)
    train_size = total - val_size - test_size

    train_subset, val_subset, test_subset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(SEED)
    )

    print(f"\nSplit: train={train_size}, val={val_size}, test={test_size}")

    # ---- 3. Wrap subsets with transforms ----
    class TransformSubset(Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform
        def __len__(self):
            return len(self.subset)
        def __getitem__(self, idx):
            path, label = self.subset.dataset.samples[self.subset.indices[idx]]
            image = Image.open(path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, label

    train_ds = TransformSubset(train_subset, train_transforms)
    val_ds = TransformSubset(val_subset, val_transforms)
    test_ds = TransformSubset(test_subset, val_transforms)

    dataloaders = {
        'train': DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                           num_workers=NUM_WORKERS, pin_memory=True),
        'val': DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                         num_workers=NUM_WORKERS, pin_memory=True),
    }
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=True)

    # ---- 4. Build model ----
    print(f"\nBuilding MobileNetV2 ({NUM_CLASSES}-class)...")
    model = build_model(NUM_CLASSES, device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total_params:,} total, {trainable:,} trainable")

    # ---- 5. Loss, optimizer, scheduler ----
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                           lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                      factor=0.5, patience=2)

    # ---- 6. Train ----
    print(f"\nStarting training for up to {NUM_EPOCHS} epochs...")
    model, history = train_model(model, dataloaders, criterion, optimizer,
                                  scheduler, device, NUM_EPOCHS, PATIENCE)

    # ---- 7. Evaluate on test set ----
    test_acc = evaluate_model(model, test_loader, device)

    # ---- 8. Save model ----
    torch.save(model, OUTPUT_MODEL)
    model_size_mb = os.path.getsize(OUTPUT_MODEL) / (1024 * 1024)
    print(f"\nModel saved to: {OUTPUT_MODEL}")
    print(f"Model size: {model_size_mb:.1f} MB")

    # ---- 9. Save plots ----
    save_dir = os.path.dirname(OUTPUT_MODEL)
    save_plots(history, save_dir)

    print(f"\n{'='*60}")
    print(f"DONE — Test accuracy: {test_acc:.4f}")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()
