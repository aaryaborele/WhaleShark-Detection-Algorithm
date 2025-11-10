import os, argparse, json, time
import torch
import torch.nn as nn
from torchvision import transforms, datasets, models
from PIL import Image
import matplotlib.pyplot as plt

def load_model(path="artifacts/best_model.pt", device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(path, map_location=device))
    model = model.to(device).eval()
    return model, device

def infer_dir(images_dir="data/val", img=128, out_path="artifacts/example_inference.png"):
    tfm = transforms.Compose([transforms.Resize((img,img)), transforms.ToTensor()])
    files = []
    for root,_,fnames in os.walk(images_dir):
        for f in fnames:
            if f.lower().endswith((".png",".jpg",".jpeg")):
                files.append(os.path.join(root,f))
    files = sorted(files)[:16]
    model, device = load_model()
    probs = []
    for fp in files:
        im = Image.open(fp).convert("RGB")
        x = tfm(im).unsqueeze(0).to(device)
        with torch.no_grad():
            p = torch.softmax(model(x), dim=1)[0,1].item()
        probs.append(p)
    # plot
    n = len(files)
    cols = 4
    rows = (n+cols-1)//cols
    plt.figure(figsize=(12, 3*rows))
    for i,fp in enumerate(files):
        im = Image.open(fp).convert("RGB")
        plt.subplot(rows, cols, i+1)
        plt.imshow(im); plt.axis("off")
        plt.title(f"p(shark)={probs[i]:.2f}")
    plt.tight_layout()
    os.makedirs("artifacts", exist_ok=True)
    plt.savefig(out_path, dpi=140)
    print("Saved", out_path)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=str, default="data/val")
    ap.add_argument("--img", type=int, default=128)
    args = ap.parse_args()
    infer_dir(args.images, args.img)
