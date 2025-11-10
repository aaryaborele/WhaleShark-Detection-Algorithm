import os, json, argparse, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import matplotlib.pyplot as plt

os.makedirs("artifacts", exist_ok=True)

def get_loaders(data_root="data", img=128, batch=16):
    tfm = transforms.Compose([
        transforms.Resize((img,img)),
        transforms.ToTensor(),
    ])
    train_ds = datasets.ImageFolder(os.path.join(data_root, "train"), tfm)
    val_ds   = datasets.ImageFolder(os.path.join(data_root, "val"), tfm)
    return (DataLoader(train_ds, batch_size=batch, shuffle=True),
            DataLoader(val_ds, batch_size=batch, shuffle=False))

def train(epochs=3, batch=16, img=128, data_root="data", lr=1e-3, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = get_loaders(data_root, img, batch)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()

    best_auc = 0.0
    train_losses, val_aucs = [], []
    for ep in range(epochs):
        model.train()
        epoch_loss = 0.0
        for x,y in train_loader:
            x,y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            epoch_loss += loss.item()*x.size(0)
        epoch_loss /= len(train_loader.dataset)
        train_losses.append(epoch_loss)

        # val
        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for x,y in val_loader:
                x = x.to(device)
                logits = model(x)
                prob = torch.softmax(logits, dim=1)[:,1].cpu().numpy()
                ys.extend(y.numpy().tolist())
                ps.extend(prob.tolist())
        auc = roc_auc_score(ys, ps)
        val_aucs.append(auc)
        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), "artifacts/best_model.pt")
        print(f"Epoch {ep+1}/{epochs} - loss {epoch_loss:.4f} - val AUC {auc:.3f}")

    # final metrics
    preds = (np.array(ps) > 0.5).astype(int)
    acc = accuracy_score(ys, preds)
    prec = precision_score(ys, preds)
    rec = recall_score(ys, preds)
    metrics = {"val_auc": float(best_auc), "acc": float(acc), "precision": float(prec), "recall": float(rec)}
    with open("artifacts/metrics.json","w") as f:
        json.dump(metrics, f, indent=2)

    # learning curve
    plt.figure(figsize=(6,4))
    plt.plot(train_losses, label="train loss")
    plt.plot(val_aucs, label="val AUC")
    plt.legend(); plt.tight_layout()
    plt.savefig("artifacts/learning_curve.png", dpi=160)
    print("Saved artifacts to artifacts/.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--img", type=int, default=128)
    ap.add_argument("--data_root", type=str, default="data")
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    train(args.epochs, args.batch, args.img, args.data_root, args.lr)
