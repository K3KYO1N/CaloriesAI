# backend/classifiers/train_resnet_food101.py
"""
Train ResNet18 FROM SCRATCH on Food-101 with metric logging and a final plot.

Outputs:
- Best checkpoint: backend/classifiers/weights/resnet18_food101_from_scratch.pth
- CSV log:        backend/classifiers/weights/train_log.csv
- Plot image:     backend/classifiers/weights/train_curves.png

Usage (Git Bash):
  source /c/Users/eric2/Desktop/CaloriesAI/.venv/Scripts/activate
  python backend/classifiers/train_resnet_food101.py

Optional flags:
  python backend/classifiers/train_resnet_food101.py \
    --food101-root "C:/Users/eric2/Desktop/CaloriesAI/data/food-101/food-101" \
    --epochs 30 --batch-size 64 --img-size 224 --num-workers 0

Quick smoke test (limit dataset size via env var):
  FOOD101_LIMIT=200 python backend/classifiers/train_resnet_food101.py
"""

import os
import csv
import time
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader
from tqdm import tqdm

# Headless plotting
import matplotlib
matplotlib.use("Agg")  # no GUI needed
import matplotlib.pyplot as plt

# Local dataset class
from food101_dataset import Food101Split


# ----------------------------
# Utilities
# ----------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def readable_size(n_params: int) -> str:
    if n_params >= 1e6:
        return f"{n_params/1e6:.2f}M"
    if n_params >= 1e3:
        return f"{n_params/1e3:.2f}K"
    return str(n_params)


def save_csv_log(csv_path: Path, rows):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "test_acc"])
        w.writerows(rows)


def plot_curves(fig_path: Path, train_losses, test_accs):
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(8, 5))
    ax1 = plt.gca()
    ax1.plot(epochs, train_losses, label="Train Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2 = ax1.twinx()
    ax2.plot(epochs, test_accs, label="Test Acc", linestyle="--")
    ax2.set_ylabel("Accuracy")

    # Build a single legend
    lines, labels = [], []
    for ax in [ax1, ax2]:
        l, lab = ax.get_legend_handles_labels()
        lines += l; labels += lab
    plt.legend(lines, labels, loc="best")

    plt.title("Training Curves (Food-101, ResNet18 from scratch)")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()


# ----------------------------
# Training / Eval
# ----------------------------
def train_one_epoch(model, loader, optimizer, criterion, device, use_amp=False):
    model.train()
    running = 0.0
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    pbar = tqdm(loader, desc="train", leave=False)
    for xb, yb in pbar:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.cuda.amp.autocast():
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        running += loss.item() * xb.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return running / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    pbar = tqdm(loader, desc="eval ", leave=False)
    for xb, yb in pbar:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        pred = logits.argmax(dim=1)
        correct += (pred == yb).sum().item()
    acc = correct / len(loader.dataset)
    return acc


# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--food101-root",
        default=r"C:\Users\eric2\Desktop\CaloriesAI\data\food-101\food-101",
        help="Path to Food-101 root containing images/ and meta/"
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=None, help="Defaults: 128 (CUDA) or 32 (CPU)")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0, help="Windows-friendly: 0 or 2")
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience (epochs)")
    parser.add_argument("--out",
        default=r"C:\Users\eric2\Desktop\CaloriesAI\backend\classifiers\weights\resnet18_food101_from_scratch.pth",
        help="Where to save best checkpoint")
    parser.add_argument("--log-csv",
        default=r"C:\Users\eric2\Desktop\CaloriesAI\backend\classifiers\weights\train_log.csv",
        help="CSV file to write training metrics")
    parser.add_argument("--plot-path",
        default=r"C:\Users\eric2\Desktop\CaloriesAI\backend\classifiers\weights\train_curves.png",
        help="Where to save the loss/accuracy plot")
    args = parser.parse_args()

    set_seed(42)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = (device == "cuda")
    if args.batch_size is None:
        bs = 128 if device == "cuda" else 32
    else:
        bs = args.batch_size

    # Pin memory only helps if we have CUDA
    pin_mem = (device == "cuda")

    # Dataset & loaders
    train_ds = Food101Split(args.food101_root, split="train", img_size=args.img_size)
    test_ds  = Food101Split(args.food101_root, split="test",  img_size=args.img_size)

    # Optional limit via env var for quick tests
    limit = int(os.getenv("FOOD101_LIMIT", "0"))
    if limit > 0:
        train_ds.rels = train_ds.rels[:limit]
        test_ds.rels  = test_ds.rels[:max(1, limit // 4)]

    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin_mem
    )
    test_loader = DataLoader(
        test_ds, batch_size=bs, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin_mem
    )

    n_classes = len(train_ds.classes)
    print("============================================")
    print(f"Device         : {device} (AMP={use_amp})")
    print(f"Train samples  : {len(train_ds)}")
    print(f"Test samples   : {len(test_ds)}")
    print(f"Classes        : {n_classes}")
    print(f"Batch size     : {bs}")
    print(f"Num workers    : {args.num_workers}")
    print(f"Pin memory     : {pin_mem}")
    print(f"Image size     : {args.img_size}")
    print(f"Checkpoint out : {args.out}")
    print(f"CSV log        : {args.log_csv}")
    print(f"Plot path      : {args.plot_path}")
    print("============================================")

    # Model FROM SCRATCH (no pretrained)
    model = torchvision.models.resnet18(weights=None, num_classes=n_classes)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model          : ResNet18 (params={readable_size(n_params)})")

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    best_path = Path(args.out)
    best_path.parent.mkdir(parents=True, exist_ok=True)
    epochs_no_improve = 0
    t0 = time.time()

    # For logging & plotting
    train_losses, test_accs = [], []
    csv_rows = []

    for ep in range(1, args.epochs + 1):
        print(f"\nEpoch {ep}/{args.epochs}")
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, use_amp=use_amp)
        acc = evaluate(model, test_loader, device)
        scheduler.step()

        train_losses.append(train_loss)
        test_accs.append(acc)
        csv_rows.append([ep, f"{train_loss:.6f}", f"{acc:.6f}"])

        print(f"  train_loss={train_loss:.4f} | test_acc={acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            epochs_no_improve = 0
            torch.save(
                {"model": model.state_dict(), "acc": best_acc, "epoch": ep},
                best_path
            )
            print(f"  ✅ New best acc={best_acc:.4f} → saved to: {best_path}")
        else:
            epochs_no_improve += 1
            print(f"  No improvement ({epochs_no_improve}/{args.patience})")

        if epochs_no_improve >= args.patience:
            print("  Early stopping triggered.")
            break

    dt = time.time() - t0

    # Save CSV log and plot
    save_csv_log(Path(args.log_csv), csv_rows)
    plot_curves(Path(args.plot_path), train_losses, test_accs)

    print("\nTraining done.")
    print(f"Best accuracy : {best_acc:.4f}")
    print(f"Elapsed time  : {dt/60:.1f} min")
    print(f"Best checkpoint: {best_path}")
    print(f"CSV log       : {args.log_csv}")
    print(f"Plot saved    : {args.plot_path}")


if __name__ == "__main__":
    main()
