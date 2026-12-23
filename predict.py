import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

import config
from data import find_pair_folders, list_pairs, load_image, load_mask_info, make_lookup
from unet import UNet

device = "cuda" if torch.cuda.is_available() else "cpu"
MIN_PIXELS = 20   # fewer tumor pixels than this = probably noise, treat as no tumor


def load_model():
    info = load_mask_info()
    model = UNet(1, info["num_classes"], config.BASE_CHANNELS).to(device)
    model.load_state_dict(torch.load(config.MODEL_FILE, map_location=device))
    model.eval()                       # switch off training behavior (BatchNorm)
    return model, info


def predict_mask(model, img_path):
    x = load_image(img_path).unsqueeze(0).to(device)    # add batch dim → (1, 1, H, W)
    with torch.no_grad():
        pred = model(x).argmax(1)[0]                    # pick the higher score per pixel
    return pred.cpu().numpy()                           # 0 = background, 1 = tumor


def liver_mask(img_path):
    """Liver = every pixel that isn't black (the dataset blacks out everything else)."""
    img = np.array(Image.open(img_path).convert("L").resize((config.IMG_SIZE, config.IMG_SIZE)))
    return img > 0


def tumor_percent(mask, liver):
    """What % of the liver is tumor."""
    liver_pixels = liver.sum()
    if liver_pixels == 0:
        return 0.0
    return (mask == 1).sum() / liver_pixels * 100


def level_from_percent(pct, tumor_pixels):
    if tumor_pixels < MIN_PIXELS:
        return "No tumor"
    if pct < 5:
        return "Low"
    if pct < 20:
        return "Medium"
    return "High"


def show_one(model, img_path):
    mask = predict_mask(model, img_path)
    img = np.array(Image.open(img_path).convert("L").resize((config.IMG_SIZE, config.IMG_SIZE)))
    pct = tumor_percent(mask, img > 0)
    title = f"Tumor: {pct:.1f}% of liver  →  {level_from_percent(pct, mask.sum())}"

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1); plt.imshow(img, cmap="gray"); plt.title("CT scan"); plt.axis("off")
    plt.subplot(1, 2, 2); plt.imshow(img, cmap="gray")
    plt.imshow(np.ma.masked_where(mask == 0, mask), cmap="autumn", alpha=0.6)  # tumor in red/yellow
    plt.title(title); plt.axis("off")

    config.OUTPUT_DIR.mkdir(exist_ok=True)
    out = config.OUTPUT_DIR / f"pred_{Path(img_path).stem}.png"
    plt.savefig(out, bbox_inches="tight")
    print(title, "| saved to", out)
    plt.show()


def evaluate_test(model, info):
    lookup = make_lookup(info["values"])
    all_inter = all_pred = all_true = 0
    print(f"{'Patient':<10}{'Slices':>8}{'Dice':>8}{'Tumor % of liver':>18}  Level")

    for folder, (img_dir, mask_dir) in find_pair_folders(config.TEST_DIR).items():
        inter = p_sum = t_sum = liver_sum = 0
        pairs = list_pairs(img_dir, mask_dir)
        for img_path, mask_path in pairs:
            pred = predict_mask(model, img_path)
            true = Image.open(mask_path).convert("L").resize((config.IMG_SIZE, config.IMG_SIZE), Image.NEAREST)
            true = lookup[np.array(true)]
            inter += ((pred == 1) & (true == 1)).sum()
            p_sum += (pred == 1).sum()
            t_sum += (true == 1).sum()
            liver_sum += liver_mask(img_path).sum()

        dice = (2 * inter + 1) / (p_sum + t_sum + 1)
        pct = p_sum / max(liver_sum, 1) * 100
        print(f"{folder.name:<10}{len(pairs):>8}{dice:>8.3f}{pct:>18.2f}  {level_from_percent(pct, p_sum)}")
        all_inter, all_pred, all_true = all_inter + inter, all_pred + p_sum, all_true + t_sum
        
    print(f"\nOverall test tumor Dice: {(2 * all_inter + 1) / (all_pred + all_true + 1):.4f}")

if __name__ == "__main__":
    model, info = load_model()
    if len(sys.argv) > 1:
        show_one(model, sys.argv[1])     # python predict.py path/to/image.png
    else:
        evaluate_test(model, info)       # python predict.py