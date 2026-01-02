import os, time
import torch, torchvision
import torch.nn as nn
from torch.utils.data import DataLoader
from food101_dataset import Food101Split

FOOD101_ROOT = r"C:\Users\eric2\Desktop\CaloriesAI\data\food-101\food-101"
CKPT_OUT = r"C:\Users\eric2\Desktop\CaloriesAI\backend\classifiers\weights\resnet18_food101_from_scratch.pth"

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bs = 128 if device=="cuda" else 32
    epochs = 30
    lr = 0.001

    train_ds = Food101Split(FOOD101_ROOT, "train", img_size=224)
    test_ds  = Food101Split(FOOD101_ROOT, "test",  img_size=224)

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)

    # ResNet18 from SCRATCH (no pretrained)
    model = torchvision.models.resnet18(weights=None, num_classes=len(train_ds.classes))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    for ep in range(1, epochs+1):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * xb.size(0)

        train_loss = running / len(train_loader.dataset)

        # eval
        model.eval()
        correct = 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb).argmax(dim=1)
                correct += (pred == yb).sum().item()
        acc = correct / len(test_loader.dataset)

        scheduler.step()

        print(f"[{ep:02d}/{epochs}] train_loss={train_loss:.4f} test_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            torch.save({"model":model.state_dict(),"acc":acc,"epoch":ep}, CKPT_OUT)
            print(f"  saved best → {CKPT_OUT}")

    print(f"done. best_acc={best_acc:.4f}")

if __name__ == "__main__":
    main()
