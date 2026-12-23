"""Finding image/mask pairs on disk and loading them for PyTorch."""

import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

import config

IMAGE_DIR_NAMES = {"image", "images", "img", "imgs"}
MASK_DIR_NAMES = {"mask", "masks"}
EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MASK_INFO_FILE = config.CHECKPOINT_DIR / "mask_info.json"


def find_pair_folders(root):
    """Return {folder: (image_dir, mask_dir)} for every folder that holds an Image/ and a Mask/ subfolder."""
    found = {}
    for d in sorted(Path(root).rglob("*")):
        if not d.is_dir():
            continue
        subs = {s.name.lower(): s for s in d.iterdir() if s.is_dir()}
        img = next((subs[n] for n in subs if n in IMAGE_DIR_NAMES), None)
        msk = next((subs[n] for n in subs if n in MASK_DIR_NAMES), None)
        if img and msk:
            found[d] = (img, msk)
    return found


def list_pairs(image_dir, mask_dir):
    """Match images to masks by file name (e.g. Image/12.png <-> Mask/12.png)."""
    masks = {p.stem: p for p in Path(mask_dir).iterdir() if p.suffix.lower() in EXTS}
    pairs = []
    for p in Path(image_dir).iterdir():
        if p.suffix.lower() in EXTS and p.stem in masks:
            pairs.append((p, masks[p.stem]))
    return sorted(pairs, key=lambda x: (len(x[0].stem), x[0].stem))


def train_val_pairs(root=config.TRAIN_DIR):
    """Folders with 'val' in the name go to validation, everything else to training."""
    folders = find_pair_folders(root)
    if not folders:
        raise FileNotFoundError(f"No Image/ + Mask/ folders found under {root}. See README.md.")
    train, val = [], []
    for folder, (img, msk) in folders.items():
        (val if "val" in folder.name.lower() else train).extend(list_pairs(img, msk))
    if not val:  # no Val folder: hold out 15% of training
        random.Random(config.SEED).shuffle(train)
        cut = int(len(train) * 0.85)
        train, val = train[:cut], train[cut:]
    return train, val


def detect_mask_values(pairs, sample=3000):
    """Look at many masks and return the distinct pixel values (e.g. [0, 1, 2] or [0, 255])."""
    rng = random.Random(config.SEED)
    chosen = pairs if len(pairs) <= sample else rng.sample(pairs, sample)
    values = set()
    for _, m in chosen:
        values.update(np.unique(np.array(Image.open(m).convert("L"))).tolist())
    return sorted(values)


def save_mask_info(values):
    """Classes: 0 = background, 1..N = the other mask values in order (the highest = tumor)."""
    config.CHECKPOINT_DIR.mkdir(exist_ok=True)
    info = {"values": values, "num_classes": len(values),
            "has_liver": len(values) >= 3}
    MASK_INFO_FILE.write_text(json.dumps(info, indent=2))
    return info


def load_mask_info():
    return json.loads(MASK_INFO_FILE.read_text())


def make_lookup(values):
    """256-entry table that turns any pixel value into the index of the nearest known value."""
    values = np.array(values)
    return np.array([np.abs(values - v).argmin() for v in range(256)], dtype=np.int64)


def load_image(path, size=config.IMG_SIZE):
    img = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    return torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).unsqueeze(0)  # (1, H, W)


class LiverDataset(Dataset):
    def __init__(self, pairs, mask_values, augment=False, size=config.IMG_SIZE):
        self.pairs = pairs
        self.lookup = make_lookup(mask_values)
        self.augment = augment
        self.size = size

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        img_path, mask_path = self.pairs[i]
        image = load_image(img_path, self.size)
        mask = Image.open(mask_path).convert("L").resize((self.size, self.size), Image.NEAREST)
        mask = torch.from_numpy(self.lookup[np.array(mask)])  # (H, W) class indices

        if self.augment:
            if random.random() < 0.5:
                image, mask = image.flip(-1), mask.flip(-1)
            if random.random() < 0.3:
                k = random.choice([1, 3])
                image, mask = image.rot90(k, (-2, -1)), mask.rot90(k, (-2, -1))
            if random.random() < 0.3:  # small brightness/contrast change
                image = (image * random.uniform(0.9, 1.1) + random.uniform(-0.05, 0.05)).clamp(0, 1)
        return image.contiguous(), mask.contiguous()
