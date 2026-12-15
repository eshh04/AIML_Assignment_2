import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from pathlib import Path

# Dataset configuration

TRAIN_DIR = Path("data/train")
TEST_DIR = Path("data/test")

IMAGE_SIZE = 48
NUM_CLASSES = 7
SEED = 42
BATCH_SIZE = 64
VAL_RATIO = 0.2

# Image preprocessing
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Dataset loading

train_data = datasets.ImageFolder(root=TRAIN_DIR, transform=transform)
test_data = datasets.ImageFolder(root=TEST_DIR, transform=transform)

print("Training images:", len(train_data))
print("Testing images:", len(test_data))
print("Classes:", train_data.classes)

train_indices, val_indices = train_test_split(
    range(len(train_data)),
    test_size=VAL_RATIO,
    random_state=SEED,
    stratify=train_data.targets
)

print("Training split:", len(train_indices))
print("Validation split:", len(val_indices))

train_dataset = Subset(train_data, train_indices)
val_dataset = Subset(train_data, val_indices)

print("Final training dataset:", len(train_dataset))
print("Final validation dataset:", len(val_dataset))
print("Final testing dataset:", len(test_data))

# Creating DataLoaders

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False
)

test_loader = DataLoader(
    test_data, batch_size=BATCH_SIZE, shuffle=False
)

print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Testing batches:", len(test_loader))

if __name__ == "__main__":

    # Testing the data pipeline

    images, labels = next(iter(train_loader))

    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Image data type:", images.dtype)
    print("Label data type:", labels.dtype)
    print("Minimum pixel value:", images.min().item())
    print("Maximum pixel value:", images.max().item())

    # Verify validation and testing batches

    val_images, val_labels = next(iter(val_loader))
    test_images, test_labels = next(iter(test_loader))

    print("Validation image shape:", val_images.shape)
    print("Validation label shape:", val_labels.shape)

    print("Testing image shape:", test_images.shape)
    print("Testing label shape:", test_labels.shape)

    print("Overlapping indices:", len(set(train_indices) & set(val_indices)))

    # Class distribution graph

    classes = train_data.classes

    train_counts = [
        train_data.targets.count(i)
        for i in range(NUM_CLASSES)
    ]

    test_counts = [
        test_data.targets.count(i)
        for i in range(NUM_CLASSES)
    ]

    plt.figure(figsize=(12, 6))

    x = range(NUM_CLASSES)

    plt.bar(
        [i - 0.2 for i in x],
        train_counts,
        width=0.4,
        label="Original Training"
    )

    plt.bar(
        [i + 0.2 for i in x],
        test_counts,
        width=0.4,
        label="Testing"
    )

    plt.xticks(list(x), classes)
    plt.xlabel("Emotion Classes")
    plt.ylabel("Number of Images")
    plt.title("FER2013 Class Distribution")
    plt.legend()
    plt.tight_layout()

    plt.savefig("results/class_distribution.png", dpi=300)
    plt.close()

    print("Class distribution graph saved successfully.")