import os, argparse, random
import numpy as np
import cv2

def draw_spots(img, n_spots):
    h,w = img.shape[:2]
    for _ in range(n_spots):
        x = random.randint(0,w-1); y = random.randint(0,h-1)
        r = random.randint(1, max(2, h//30))
        cv2.circle(img, (x,y), r, (255,255,255), -1)
    return img

def make_dataset(root="data", n=400, img=128, seed=0):
    random.seed(seed); np.random.seed(seed)
    for split in ["train","val"]:
        for cls in ["shark","other"]:
            os.makedirs(os.path.join(root, split, cls), exist_ok=True)
    # 70/30 split
    n_train = int(n*0.7); n_val = n - n_train
    for i in range(n_train):
        img_arr = np.zeros((img,img,3), dtype=np.uint8)
        if i % 2 == 0:
            img_arr = draw_spots(img_arr, n_spots=random.randint(40,90))
            cls = "shark"
        else:
            cls = "other"
        cv2.imwrite(os.path.join(root, "train", cls, f"{i:04d}.png"), img_arr)
    for i in range(n_val):
        img_arr = np.zeros((img,img,3), dtype=np.uint8)
        if i % 2 == 0:
            img_arr = draw_spots(img_arr, n_spots=random.randint(30,80))
            cls = "shark"
        else:
            cls = "other"
        cv2.imwrite(os.path.join(root, "val", cls, f"{i:04d}.png"), img_arr)
    print("Dataset created at", root)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--img", type=int, default=128)
    ap.add_argument("--root", type=str, default="data")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    make_dataset(args.root, args.n, args.img, args.seed)
