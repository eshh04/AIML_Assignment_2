"""Task 2 - Model improvement and ablation study (FER2013).

Each strategy changes ONE thing in the baseline CNN and keeps everything else the same
(data split, seed, epochs, optimiser, learning rate, loss, batch size), so any change in
validation performance can be attributed to that strategy.

    Baseline          - the baseline CNN with the common training configuration
    A_Dropout         - dropout (p = 0.5) before both fully connected layers
    B_BatchNorm       - batch normalisation after every convolution
    C_Augmentation    - random flip, rotation and shift on the training images only
    D_ClassWeights    - cross-entropy weighted by inverse class frequency (class imbalance)
    E_CosineLR        - cosine annealing of the learning rate over the epochs
    F_Combined        - every strategy that beat the baseline on validation accuracy

All models are compared on the same validation set. The best one is chosen on validation
accuracy only, then evaluated ONCE on the test set and saved for the webcam application.

Usage (from the project root, with the virtual environment active):
    python ablation_study.py                    # full study, 20 epochs per model
    python ablation_study.py --epochs 1 --limit 2000   # quick check that everything runs
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                                   # save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# The shared data pipeline (split, loaders, configuration) comes from dataset.py
try:
    from dataset import (BATCH_SIZE, IMAGE_SIZE, NUM_CLASSES, SEED, TRAIN_DIR, test_data,
                         test_loader, train_data, train_indices, val_indices, val_loader)
except FileNotFoundError as err:
    sys.exit(f"Dataset not found ({err}).\n"
             "Put the class folders directly inside data/train and data/test, e.g. data/train/angry/.\n"
             "If you see data/train/train/angry, move the inner folders up one level.")

# ---------------------------------------------------------------------------
# Common training configuration (agreed by the group, see README.md)
# ---------------------------------------------------------------------------
EPOCHS = 20
LEARNING_RATE = 0.001
NORM_MEAN, NORM_STD = 0.5, 0.5                          # same normalisation as dataset.py
RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")
CLASSES = train_data.classes
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=SEED):
    """Make Python, NumPy and PyTorch random numbers repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
# NOTE: keep this architecture identical to the baseline in baseline_cnn.py.
# With dropout=0 and batchnorm=False it is exactly the baseline.
class FERCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout=0.0, batchnorm=False):
        super().__init__()

        def block(c_in, c_out):
            layers = [nn.Conv2d(c_in, c_out, kernel_size=3, padding=1)]
            if batchnorm:
                layers.append(nn.BatchNorm2d(c_out))     # strategy B
            layers += [nn.ReLU(), nn.MaxPool2d(2)]
            return layers

        # 48 -> 24 -> 12 -> 6 after three conv blocks
        self.features = nn.Sequential(*block(1, 32), *block(32, 64), *block(64, 128))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),                          # strategy A (does nothing when dropout = 0)
            nn.Linear(128 * (IMAGE_SIZE // 8) ** 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
# Data for the strategies
# ---------------------------------------------------------------------------
def build_training_data(limit=None):
    """Plain and augmented training sets on the SAME indices as dataset.py, plus class weights."""
    indices = list(train_indices)
    if limit:                                           # quick check only, never for real results
        indices = indices[:limit]

    # Strategy C: augmentation on the training images only (validation and test stay untouched)
    augment = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),         # faces are roughly symmetric
        transforms.RandomRotation(10),                  # small head tilts
        transforms.RandomCrop(IMAGE_SIZE, padding=4),   # small shifts of up to 4 pixels
        transforms.ToTensor(),
        transforms.Normalize((NORM_MEAN,), (NORM_STD,)),
    ])
    plain_set = Subset(train_data, indices)
    augmented_set = Subset(datasets.ImageFolder(root=TRAIN_DIR, transform=augment), indices)

    # Strategy D: inverse-frequency weights, so rare classes such as Disgust count more in the loss
    targets = np.array(train_data.targets)[indices]
    counts = np.bincount(targets, minlength=NUM_CLASSES)
    weights = torch.tensor(len(targets) / (NUM_CLASSES * np.maximum(counts, 1)), dtype=torch.float32)
    return plain_set, augmented_set, counts, weights


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------
def evaluate(model, loader):
    """Mean (unweighted) loss, accuracy in %, predictions and labels."""
    loss_fn = nn.CrossEntropyLoss()
    model.eval()
    total_loss, correct, total, preds, labels = 0.0, 0, 0, [], []
    with torch.no_grad():
        for images, y in loader:
            images, y = images.to(DEVICE), y.to(DEVICE)
            out = model(images)
            total_loss += loss_fn(out, y).item() * y.size(0)
            p = out.argmax(dim=1)
            correct += (p == y).sum().item()
            total += y.size(0)
            preds.append(p.cpu())
            labels.append(y.cpu())
    return total_loss / total, 100 * correct / total, torch.cat(preds).numpy(), torch.cat(labels).numpy()


def run_experiment(name, data, epochs, dropout=0.0, batchnorm=False, augmentation=False,
                   weighted_loss=False, cosine_lr=False):
    """Train one configuration, keep its best-validation checkpoint and return its results."""
    plain_set, augmented_set, _, class_weights = data
    set_seed()                                          # same initial weights and data order every run
    model = FERCNN(dropout=dropout, batchnorm=batchnorm).to(DEVICE)
    loader = DataLoader(augmented_set if augmentation else plain_set, batch_size=BATCH_SIZE,
                        shuffle=True, generator=torch.Generator().manual_seed(SEED))
    loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE) if weighted_loss else None)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if cosine_lr else None

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, best_epoch = -1.0, 0
    checkpoint = MODELS_DIR / f"ablation_{name}.pt"
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        run_loss, correct, total = 0.0, 0, 0
        for images, y in loader:
            images, y = images.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(images)
            loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * y.size(0)
            correct += (out.argmax(dim=1) == y).sum().item()
            total += y.size(0)
        if scheduler:
            scheduler.step()

        val_loss, val_acc, _, _ = evaluate(model, val_loader)
        history["train_loss"].append(run_loss / total)
        history["train_acc"].append(100 * correct / total)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        if val_acc > best_acc:                          # keep the epoch with the best validation accuracy
            best_acc, best_epoch = val_acc, epoch
            torch.save(model.state_dict(), checkpoint)
        print(f"[{name}] epoch {epoch:02d}/{epochs} | train acc {history['train_acc'][-1]:.2f}% "
              f"| val loss {val_loss:.4f} | val acc {val_acc:.2f}%")

    # Validation metrics of the best checkpoint
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE))
    _, _, preds, labels = evaluate(model, val_loader)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    recall = precision_recall_fscore_support(labels, preds, average=None, zero_division=0,
                                             labels=range(NUM_CLASSES))[1]
    print(f"--> {name}: best val acc {best_acc:.2f}% (epoch {best_epoch}) | macro F1 {f1:.4f} "
          f"| {time.time() - start:.0f} s\n")
    return {
        "Model": name, "Best epoch": best_epoch, "Best val acc (%)": round(best_acc, 2),
        "Val macro precision": round(p, 4), "Val macro recall": round(r, 4), "Val macro F1": round(f1, 4),
        "Train acc at best epoch (%)": round(history["train_acc"][best_epoch - 1], 2),
        "Min val loss": round(min(history["val_loss"]), 4),
        "Final val loss": round(history["val_loss"][-1], 4),
        "Train time (s)": round(time.time() - start, 1),
        "config": dict(dropout=dropout, batchnorm=batchnorm, augmentation=augmentation,
                       weighted_loss=weighted_loss, cosine_lr=cosine_lr),
        "history": history, "recall": recall,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def save_comparison(results, epochs):
    """Comparison table, per-class recall, bar chart and validation curves."""
    base = results[0]
    table = pd.DataFrame([{k: v for k, v in r.items() if k not in ("config", "history", "recall")}
                          for r in results])
    table["Gap train - val (pp)"] = (table["Train acc at best epoch (%)"] - table["Best val acc (%)"]).round(2)
    table["Change vs baseline (pp)"] = (table["Best val acc (%)"] - base["Best val acc (%)"]).round(2)
    table.to_csv(RESULTS_DIR / "ablation_comparison.csv", index=False)
    print(table.drop(columns=["Val macro precision", "Val macro recall", "Min val loss"]).to_string(index=False))

    recall = pd.DataFrame({r["Model"]: np.round(r["recall"], 4) for r in results}, index=CLASSES)
    recall.to_csv(RESULTS_DIR / "ablation_recall_per_class.csv")
    print("\nValidation recall per class:\n" + recall.to_string())

    history = pd.concat([pd.DataFrame(r["history"]).assign(model=r["Model"], epoch=range(1, epochs + 1))
                         for r in results])
    history.to_csv(RESULTS_DIR / "ablation_history.csv", index=False)

    names = [r["Model"] for r in results]
    colors = ["grey"] + [plt.cm.tab10(i) for i in range(len(results) - 1)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for ax, col, title in [(axes[0], "Best val acc (%)", "Best validation accuracy (%)"),
                           (axes[1], "Val macro F1", "Validation macro F1")]:
        ax.bar(names, table[col], color=colors)
        ax.axhline(base[col], color="black", linestyle="--", linewidth=1, label="Baseline")
        ax.set_title(title)
        ax.set_ylim(table[col].min() * 0.9, table[col].max() * 1.03)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "ablation_bar_comparison.png", dpi=300)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for r, c in zip(results, colors):
        ep = range(1, epochs + 1)
        axes[0].plot(ep, r["history"]["val_acc"], color=c, label=r["Model"])
        axes[1].plot(ep, r["history"]["val_loss"], color=c, label=r["Model"])
    for ax, title, ylabel in [(axes[0], "Validation accuracy by epoch", "Accuracy (%)"),
                              (axes[1], "Validation loss by epoch", "Cross-entropy loss")]:
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "ablation_validation_curves.png", dpi=300)
    plt.close()


def test_best_model(results):
    """Pick the best model on validation accuracy, test it ONCE and save it for the webcam app."""
    best = max(results, key=lambda r: r["Best val acc (%)"])
    print(f"\nBest configuration on validation: {best['Model']} {best['config']}")
    model = FERCNN(dropout=best["config"]["dropout"], batchnorm=best["config"]["batchnorm"]).to(DEVICE)
    model.load_state_dict(torch.load(MODELS_DIR / f"ablation_{best['Model']}.pt", map_location=DEVICE))

    test_loss, test_acc, preds, labels = evaluate(model, test_loader)
    print(f"Test accuracy: {test_acc:.2f}% | test loss: {test_loss:.4f}")
    report = classification_report(labels, preds, target_names=CLASSES, digits=4,
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).T.round(4).to_csv(RESULTS_DIR / "ablation_best_test_report.csv")
    print(pd.DataFrame(report).T.round(4).to_string())

    # Everything the webcam app needs to rebuild the model and preprocess faces the same way
    torch.save(model.state_dict(), MODELS_DIR / "best_model.pt")
    with open(MODELS_DIR / "best_model_config.json", "w") as f:
        json.dump({"name": best["Model"], **best["config"], "classes": CLASSES,
                   "image_size": IMAGE_SIZE, "mean": NORM_MEAN, "std": NORM_STD,
                   "test_acc": round(test_acc, 2), "test_loss": round(test_loss, 4)}, f, indent=2)

    cm = confusion_matrix(labels, preds, labels=range(NUM_CLASSES))
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(cm_norm, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(NUM_CLASSES), CLASSES)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if cm_norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Test confusion matrix, {best['Model']} (row-normalised)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "ablation_best_confusion_matrix.png", dpi=300)
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Ablation study of improvement strategies (FER2013)")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="epochs per model (default 20)")
    parser.add_argument("--limit", type=int, default=None,
                        help="use only this many training images (quick check, not for real results)")
    args = parser.parse_args()
    if args.limit:
        print(f"QUICK CHECK MODE: {args.limit} training images, {args.epochs} epoch(s). "
              "Do not use these numbers in the report.\n")

    RESULTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    print(f"Device: {DEVICE} | epochs {args.epochs} | lr {LEARNING_RATE} | batch {BATCH_SIZE} | seed {SEED}")
    data = build_training_data(args.limit)
    print("Training images per class:", dict(zip(CLASSES, data[2].tolist())))
    print("Class weights (strategy D):", dict(zip(CLASSES, data[3].numpy().round(3).tolist())), "\n")

    # Baseline and the five single-change strategies
    results = [
        run_experiment("Baseline", data, args.epochs),
        run_experiment("A_Dropout", data, args.epochs, dropout=0.5),
        run_experiment("B_BatchNorm", data, args.epochs, batchnorm=True),
        run_experiment("C_Augmentation", data, args.epochs, augmentation=True),
        run_experiment("D_ClassWeights", data, args.epochs, weighted_loss=True),
        run_experiment("E_CosineLR", data, args.epochs, cosine_lr=True),
    ]

    # Combined model: every strategy that beat the baseline on validation accuracy
    flags = {"A_Dropout": "dropout", "B_BatchNorm": "batchnorm", "C_Augmentation": "augmentation",
             "D_ClassWeights": "weighted_loss", "E_CosineLR": "cosine_lr"}
    helpful = [r["Model"] for r in results[1:] if r["Best val acc (%)"] > results[0]["Best val acc (%)"]]
    print("Strategies that improved the baseline:", helpful or "none")
    if len(helpful) >= 2:                               # combining fewer than two adds nothing new
        combo = {flags[n]: (0.5 if flags[n] == "dropout" else True) for n in helpful}
        results.append(run_experiment("F_Combined", data, args.epochs, **combo))
    else:
        print("Fewer than two strategies helped, so no combined model was trained.\n")

    save_comparison(results, args.epochs)
    test_best_model(results)
    print(f"\nSaved tables and figures to {RESULTS_DIR}/ and the best model to {MODELS_DIR}/best_model.pt")


if __name__ == "__main__":
    main()
